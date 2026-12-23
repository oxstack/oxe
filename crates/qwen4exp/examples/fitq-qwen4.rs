//! FITQ2 benchmark. QFloat prefill is experimental. `--preverified on` requires immutable, externally
//! verified shards. Build with `npu-device,fitq-adreno` for the device routes.
#[cfg(target_os = "linux")]
mod bench {
    use qwen4exp::{
        fitq_admission::{FitqAdmissionEstimate, FitqExpertResidency},
        fitq_draft::greedy,
        fitq_experts::{quiet_pool_with_spin, CpuTeam, Executor},
        fitq_model::FitqModel,
        fitq_tokenizer, FitqQwen4Engine,
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::{
        io::{Error, Result},
        path::PathBuf,
        time::Instant,
    };

    static TERMINATE: AtomicBool = AtomicBool::new(false);

    // Never tear down a FastRPC mapping from the signal handler. Observe
    // cancellation only between complete submissions and join before close.
    extern "C" fn request_stop(_: libc::c_int) {
        TERMINATE.store(true, Ordering::Relaxed);
    }

    fn usage() -> Error {
        Error::other("usage: fitq-qwen4 --model DIR [--diagnostics on|off --prompt-tokens N --gen-tokens M --threads K --spin-us N --npu on|off --qfloat-min-n N --routed-stripes N --adreno on|off --context-copy on|off --mtp on|off --draft-k 1..8 --hash-rows on|off --verify-split on|off --draft-margin FLOAT --draft-blocks 16|32 --draft-head PATH --draft-rerank on|off --streamed-hot-mib B --preverified on|off --warmup on|off --placement quiet|all --text TEXT --export-hidden FILE --export-logits FILE]")
    }
    fn rss() -> Result<f64> {
        let status = std::fs::read_to_string("/proc/self/status")?;
        let kib = status
            .lines()
            .find_map(|l| l.strip_prefix("VmRSS:"))
            .and_then(|s| s.split_whitespace().next()?.parse::<u64>().ok())
            .ok_or_else(|| Error::other("missing VmRSS"))?;
        Ok(kib as f64 / 1024.)
    }
    #[derive(Default)]
    struct Options {
        diagnostics: bool,
        model: PathBuf,
        prompt: usize,
        gen: usize,
        threads: usize,
        spin_us: usize,
        hot: u64,
        npu: bool,
        qfloat: Option<usize>,
        stripes: Option<usize>,
        adreno: bool,
        copy: bool,
        mtp: bool,
        draft_head: Option<PathBuf>,
        rerank: bool,
        hash_rows: bool,
        split: bool,
        blocks: Option<usize>,
        margin: Option<f32>,
        k: usize,
        warmup: bool,
        all: bool,
        text: Option<String>,
        export_hidden: Option<PathBuf>,
        export_logits: Option<PathBuf>,
        preverified: bool,
    }
    impl Options {
        fn parse() -> Result<Self> {
            let mut opts = Self {
                prompt: 16,
                k: 3,
                gen: 8,
                threads: 6,
                spin_us: 2000,
                ..Self::default()
            };
            let mut args = std::env::args().skip(1);
            while let Some(arg) = args.next() {
                let v = args.next().ok_or_else(usage)?;
                let toggle = || match v.as_str() {
                    "on" => Ok(true),
                    "off" => Ok(false),
                    _ => Err(usage()),
                };
                let num = || v.parse::<usize>().map_err(|_| usage());
                match arg.as_str() {
                    "--diagnostics" => opts.diagnostics = toggle()?,
                    "--warmup" => opts.warmup = toggle()?,
                    "--export-logits" => opts.export_logits = Some(v.into()),
                    "--export-hidden" => opts.export_hidden = Some(v.into()),
                    "--text" => opts.text = Some(v),
                    "--placement" => {
                        opts.all = match v.as_str() {
                            "all" => true,
                            "quiet" => false,
                            _ => return Err(usage()),
                        }
                    }
                    "--model" => opts.model = PathBuf::from(&v),
                    "--prompt-tokens" => opts.prompt = num()?,
                    "--gen-tokens" => opts.gen = num()?,
                    "--spin-us" => opts.spin_us = num()?,
                    "--threads" => opts.threads = num()?,
                    "--streamed-hot-mib" => {
                        opts.hot = (num()? as u64).checked_mul(1 << 20).ok_or_else(usage)?
                    }
                    "--routed-stripes" => opts.stripes = Some(num()?),
                    "--qfloat-min-n" => opts.qfloat = Some(num()?),
                    "--npu" => opts.npu = toggle()?,
                    "--adreno" => opts.adreno = toggle()?,
                    "--draft-rerank" => opts.rerank = toggle()?,
                    "--draft-head" => opts.draft_head = Some(v.into()),
                    "--hash-rows" => opts.hash_rows = toggle()?,
                    "--verify-split" => opts.split = toggle()?,
                    "--draft-blocks" => opts.blocks = Some(num()?),
                    "--draft-margin" => opts.margin = Some(v.parse().map_err(|_| usage())?),
                    "--draft-k" => opts.k = num()?,
                    "--context-copy" => opts.copy = toggle()?,
                    "--mtp" => opts.mtp = toggle()?,
                    "--preverified" => opts.preverified = toggle()?,
                    _ => return Err(usage()),
                }
            }
            if !opts.model.is_dir()
                || (opts.diagnostics
                    && (!opts.mtp
                        || !opts.npu
                        || !opts.adreno
                        || opts.gen < 128
                        || opts.prompt < 128))
                || !(1..=8).contains(&opts.k)
                || (opts.copy && opts.qfloat.is_some())
                || (opts.npu && opts.hot > 0)
                || opts
                    .stripes
                    .is_some_and(|n| !opts.npu || !(1..=256).contains(&n))
                || opts.qfloat.is_some_and(|n| !opts.npu || n > 8192)
                || (opts.draft_head.is_some() && !opts.mtp)
                || (opts.split && !opts.adreno)
                || (opts.margin.is_some() && (!opts.mtp || opts.k < 3))
                || (opts.rerank && opts.draft_head.is_none())
                || opts.prompt == 0
                || opts.gen == 0
                || opts.spin_us > 10000
                || opts.prompt.saturating_add(opts.gen) > 1 << 20
                || !(1..=64).contains(&opts.threads)
            {
                return Err(usage());
            }
            Ok(opts)
        }
    }
    fn minor_faults() -> Result<u64> {
        std::fs::read_to_string("/proc/self/stat")?
            .rsplit_once(')')
            .and_then(|(_, fields)| fields.split_whitespace().nth(7)?.parse().ok())
            .ok_or_else(|| Error::other("missing process minor fault counter"))
    }
    fn profile(tokens: usize) {
        let ms =
            qwen4exp::fitq_engine::take_profile().map(|n| n as f64 / 1e6 / tokens.max(1) as f64);
        println!("ms_per_token gdn qsa exact packed experts ple lm_head {ms:.3?}");
    }
    pub fn run() -> Result<()> {
        let mut o = Options::parse()?;
        let start = Instant::now();
        let tok = fitq_tokenizer::load(&o.model)?;
        let seed = tok.encode(
            o.text.as_deref().unwrap_or("Count from one to ten. "),
            false,
            false,
        );
        if o.text.is_some() {
            o.prompt = seed.len();
        }
        if o.export_hidden.is_some() && (o.warmup || o.prompt > 2048) {
            return Err(usage());
        }
        if seed.is_empty() || o.prompt + o.gen > 1 << 20 {
            return Err(usage());
        }
        if o.npu && !cfg!(feature = "npu-device") {
            return Err(Error::other("--npu on requires feature npu-device"));
        }
        if o.adreno && !cfg!(feature = "fitq-adreno") {
            return Err(Error::other("--adreno on requires feature fitq-adreno"));
        }
        let mode = if o.hot == 0 {
            FitqExpertResidency::Resident
        } else {
            FitqExpertResidency::Streamed { hot_bytes: o.hot }
        };
        let ctx = o.prompt + o.gen + if o.diagnostics { 6 } else { 0 };
        let model = if o.preverified {
            FitqModel::open_preverified(&o.model, !o.mtp)?
        } else {
            FitqModel::open(&o.model, !o.mtp)?
        };
        let extra = if o.adreno { 512 << 20 } else { 0 }
            + if o.mtp {
                896 * ctx.next_multiple_of(2048) as u64
            } else {
                0
            };
        let checkpoints = if o.mtp { o.k * (80 << 20) } else { 0 };
        let plan = FitqAdmissionEstimate::new(
            model.active_weights()?,
            mode,
            ctx.next_multiple_of(2048) as u64,
            (2 << 30)
                + checkpoints as u64
                + extra
                + if o.draft_head.is_some() { 176 << 20 } else { 0 },
            o.npu,
        )?;
        // CPU catch-up needs no BF16 banks. Admit the diagnostic bank only
        // when the ordered device projection will actually run.
        let banks = o.qfloat.is_some()
            || (o.diagnostics && std::env::var("OXE_FITQ_MTP_KEY_EXACT_NPU").as_deref() == Ok("1"));
        let three_way = std::env::var("OXE_FITQ_DECODE_3WAY").as_deref() == Ok("1");
        if three_way && (!o.npu || banks) {
            return Err(Error::other(
                "exact decode requires strict NPU mode without turbo banks",
            ));
        }
        let plan = if banks || three_way {
            plan.with_bf16(true, o.mtp)?
        } else {
            plan
        };
        plan.admit(
            qwen4exp::pf_plan::mem_available_bytes()
                .ok_or_else(|| Error::other("missing memory budget"))?,
        )?;
        let views = model.load()?;
        let prior = if o.hot > 0 {
            model.reply_prior()?
        } else {
            None
        };
        let mut engine = FitqQwen4Engine::new(&views, mode, prior.as_deref(), o.mtp)?;
        engine.set_context(ctx, plan.kv + extra)?;
        if o.mtp {
            engine.reserve_verify(o.k, checkpoints)?;
        }
        engine.set_context_copy(o.copy)?;
        if let Some(path) = &o.draft_head {
            engine.load_draft_head(path, o.rerank)?;
        }
        engine.configure_greedy_draft(o.blocks, o.margin)?;
        if let Some(n) = o.stripes {
            engine.set_routed_stripes(n)?;
        }
        if o.adreno {
            engine.enable_adreno_split(o.split)?;
        }
        let spin = std::time::Duration::from_micros(o.spin_us as u64);
        let pool = if o.all {
            let cpus = sched::online_allowed_cpus();
            sched::Pool::new(cpus.get(..o.threads).ok_or_else(usage)?, spin)?
        } else {
            quiet_pool_with_spin(o.threads, spin)?
        };
        let team = CpuTeam::new(&pool)?;

        let prompt: Vec<_> = seed.into_iter().cycle().take(o.prompt).collect();
        println!(
            "load_ms={:.3} rss_mib={:.3} spin_us={}",
            start.elapsed().as_secs_f64() * 1000.,
            rss()?,
            o.spin_us
        );
        if o.npu {
            // SAFETY: process-lifetime C handler, one lock-free atomic store.
            let previous = unsafe {
                libc::signal(
                    libc::SIGTERM,
                    request_stop as *const () as libc::sighandler_t,
                )
            };
            if previous == libc::SIG_ERR {
                return Err(Error::last_os_error());
            }
        }
        for pass in 0..=usize::from(o.warmup) {
            if TERMINATE.load(Ordering::Relaxed) {
                break;
            }
            println!(
                "pass={pass} threads={} draft_k={} warm={}",
                o.threads,
                if o.mtp { o.k } else { 0 },
                pass > 0
            );
            engine.reset();
            let generate = |engine: &mut FitqQwen4Engine<'_>,
                            exec: &mut Executor<'_, '_>|
             -> Result<()> {
                qwen4exp::fitq_engine::take_profile();
                #[cfg(feature = "npu-prefill")]
                qwen4exp::fitq_experts::take_fused_counts();
                let faults = minor_faults()?;
                let t = Instant::now();
                let mut logits = Vec::new();
                for chunk in prompt.chunks(2048) {
                    if TERMINATE.load(Ordering::Relaxed) {
                        return Ok(());
                    }
                    logits = engine.prefill(exec, chunk)?;
                    if TERMINATE.load(Ordering::Relaxed) {
                        return Ok(());
                    }
                }
                println!(
                    "prefill_tokens={} prefill_tok_s={:.4}",
                    prompt.len(),
                    prompt.len() as f64 / t.elapsed().as_secs_f64()
                );
                profile(prompt.len());
                if pass == usize::from(o.warmup) {
                    if let Some(path) = &o.export_logits {
                        use std::io::Write;
                        std::fs::File::create_new(path)?
                            .write_all(bytemuck::cast_slice(&logits))?;
                    }
                }
                if let Some(path) = &o.export_hidden {
                    use std::io::Write;
                    let rows = engine.calibration_rows(exec)?;
                    if engine.has_plus_head() {
                        let (blocks, misses) =
                            engine.audit_plus(&mut Executor::CpuTeam(&team), &rows)?;
                        println!(
                            "plus_blocks={blocks}/{} misses={misses}",
                            rows.len() / 2048 * 1940
                        );
                        assert_eq!(misses, 0);
                    }
                    std::fs::File::create_new(path)?.write_all(bytemuck::cast_slice(&rows))?;
                }
                // Include every FP32 bit, including signed zero, outside the timed interval.
                println!(
                    "prefill_logits_blake3={}",
                    blake3::hash(bytemuck::cast_slice(&logits))
                );
                println!(
                    "prefill_minor_faults={}",
                    minor_faults()?.saturating_sub(faults)
                );
                #[cfg(feature = "npu-prefill")]
                if o.npu {
                    let [calls, instances, rows] = qwen4exp::fitq_experts::take_fused_counts();
                    println!("fused_commands={calls} fused_experts={instances} fused_rows={rows}");
                }
                assert_eq!(fitq::counters::scalar_fallbacks(), 0);
                let first = greedy(&logits)?;
                if o.diagnostics {
                    for n in [6, 8, 16, 32, 64, 128] {
                        let input = &prompt[..n];
                        let (serial, reference) = engine.profile_verify(exec, input, true)?;
                        let (overlap, digest) = engine.profile_verify(exec, input, false)?;
                        assert_eq!(reference, digest);
                        println!(
                            "verify_rows={n} serial_ns={serial} overlap_ns={overlap} saved_ns={}",
                            serial as i64 - overlap as i64
                        );
                    }
                    let start = engine.position();
                    let timer = Instant::now();
                    let reference = engine.sampled_step(first as u32, 0.7, [0.5, 0.25, 0.75])?;
                    let single = timer.elapsed().as_micros();
                    engine.rewind_to(exec, start, &[])?;
                    let timer = Instant::now();
                    let token = engine.sampled_step_with(
                        &mut Executor::CpuTeam(&team),
                        first as u32,
                        0.7,
                        [0.5, 0.25, 0.75],
                    )?;
                    let sample = timer.elapsed().as_micros();
                    assert_eq!(reference, token);
                    let timer = Instant::now();
                    engine.rewind_to(exec, start, &[])?;
                    println!(
                        "single_sample_us={single} sample_us={sample} rewind_us={} sampled_id={token}",
                        timer.elapsed().as_micros()
                    );
                }
                #[cfg(feature = "npu-prefill")]
                if three_way {
                    let Executor::Hybrid(_, stage) = exec else {
                        return Err(usage());
                    };
                    stage.prefill_stream(true);
                }
                let decode_faults = minor_faults()?;
                let mut bursts = Vec::new();
                let mut peak = 0f64;
                let mut head_ns = 0u64;
                let mut rollbacks = Vec::new();
                let mut generated = vec![first as u32];
                let mut accepted = 0;
                qwen4exp::fitq_engine::take_profile();
                qwen4exp::fitq_engine::take_draft_ns();
                let t = Instant::now();
                let mut proposals = 0;
                while generated.len() < o.gen {
                    if TERMINATE.load(Ordering::Relaxed) {
                        return Ok(());
                    }
                    let round = Instant::now();
                    let prior = generated.len();
                    let token = *generated.last().unwrap();
                    let k = o.k.min(o.gen - generated.len() - 1);
                    if o.copy {
                        generated.extend(engine.context_copy_step_with(
                            exec,
                            token,
                            o.gen - generated.len(),
                            o.k,
                        )?);
                    } else if o.mtp && k > 0 {
                        let start = Instant::now();
                        let ids = engine.speculative_step_with(exec, token, k)?;
                        if k == o.k {
                            bursts.push(start.elapsed().as_micros());
                            let (head, rollback) = engine.last_verify_times();
                            head_ns += head;
                            rollbacks.extend(rollback);
                        }
                        proposals += engine.last_proposals();
                        accepted += ids.len() - 1;
                        generated.extend(ids);
                    } else {
                        let row = if three_way {
                            engine.prefill(exec, &[token])?
                        } else {
                            engine.prefill(&mut Executor::CpuTeam(&team), &[token])?
                        };
                        if o.hash_rows {
                            println!(
                                "decode_row_hash={}",
                                blake3::hash(bytemuck::cast_slice(&row))
                            );
                        }
                        generated.push(greedy(&row)? as u32);
                    }
                    let elapsed = round.elapsed().as_secs_f64();
                    if !o.mtp || k == o.k {
                        peak = peak.max((generated.len() - prior) as f64 / elapsed);
                    }
                }
                let steps = o.gen - 1;
                println!(
                    "decode_steps={steps} decode_tok_s={:.4} rss_mib={:.3}",
                    if steps == 0 {
                        0.0
                    } else {
                        steps as f64 / t.elapsed().as_secs_f64()
                    },
                    rss()?
                );
                println!(
                    "decode_minor_faults={}",
                    minor_faults()?.saturating_sub(decode_faults)
                );
                println!("peak_round_tok_s={peak:.4}");
                if !rollbacks.is_empty() {
                    rollbacks.sort_unstable();
                    println!(
                        "inline_commits={} median_commit_ns={}",
                        rollbacks.len(),
                        rollbacks[rollbacks.len() / 2]
                    );
                }
                if !bursts.is_empty() {
                    println!(
                        "verify_head_mean_ms={:.4}",
                        head_ns as f64 / 1e6 / bursts.len() as f64
                    );
                    bursts.sort_unstable();
                    println!("median_burst_us={}", bursts[bursts.len() / 2]);
                }
                if let Some((bursts, copied)) = engine.context_copy_stats() {
                    println!("copy_bursts={bursts:?} copy_accepted={copied}");
                }
                if o.mtp {
                    if let Some(stats) = engine.context_copy_mtp_stats() {
                        (accepted, proposals) = stats;
                    }
                    println!(
                        "draft_ms_per_proposal={:.4}",
                        qwen4exp::fitq_engine::take_draft_ns() as f64
                            / 1e6
                            / proposals.max(1) as f64
                    );
                    println!(
                        "mtp_accepted={accepted}/{proposals} mtp_acceptance={:.6}",
                        accepted as f64 / proposals.max(1) as f64
                    );
                }
                #[cfg(feature = "npu-prefill")]
                if o.copy && o.npu {
                    let [calls, instances, rows] = qwen4exp::fitq_experts::take_fused_counts();
                    println!("decode_fused_commands={calls} decode_fused_experts={instances} decode_fused_rows={rows}");
                }
                profile(steps);
                println!("ids={generated:?}");
                if o.diagnostics {
                    let start = engine.position();
                    let token = *generated.last().unwrap();
                    let ids = engine.speculative_step_with(exec, token, 5)?;
                    let mut inputs = vec![token];
                    inputs.extend_from_slice(&ids[..ids.len().saturating_sub(2)]);
                    let timer = Instant::now();
                    engine.rewind_to(exec, start, &inputs)?;
                    println!(
                        "rewind_keep={} replay_us={}",
                        inputs.len(),
                        timer.elapsed().as_micros()
                    );
                    assert_eq!(engine.position(), start + inputs.len());
                }
                let count = fitq::counters::scalar_fallbacks();
                println!(
                    "scalar_fallbacks={count} preview={:?}",
                    tok.decode(&generated[..generated.len().min(64)], true)
                );
                assert_eq!(count, 0);
                Ok(())
            };
            if o.npu {
                #[cfg(feature = "npu-device")]
                {
                    let mut device = oxn::device::Device::open(1).map_err(Error::other)?;
                    let result = (|| {
                        let mut stage = oxn::fitq::Staging::new(
                            &mut device,
                            qwen4exp::fitq_npu_prefill::CAPACITY,
                        )
                        .map_err(Error::other)?;
                        #[cfg(target_arch = "aarch64")]
                        if three_way {
                            engine.stage_decode(&mut stage)?;
                        } else if banks {
                            engine.stage_turbo(&mut stage, true)?;
                        }
                        if let Some(n) = o.qfloat {
                            generate(
                                &mut engine,
                                &mut Executor::HybridQFloat(&team, &mut stage, n),
                            )
                        } else {
                            let result =
                                generate(&mut engine, &mut Executor::Hybrid(&team, &mut stage));
                            if three_way {
                                stage.prefill_stream(false);
                            }
                            result
                        }
                    })();
                    device.close().map_err(Error::other)?;
                    result?;
                    if TERMINATE.load(Ordering::Relaxed) {
                        eprintln!("SIGTERM received, FastRPC session closed");
                        break;
                    }
                }
                #[cfg(not(feature = "npu-device"))]
                return Err(usage());
            } else {
                generate(&mut engine, &mut Executor::CpuTeam(&team))?
            };
        }
        Ok(())
    }
}
#[cfg(target_os = "linux")]
fn main() -> std::io::Result<()> {
    bench::run()
}
#[cfg(not(target_os = "linux"))]
fn main() {
    panic!("FITQ direct I/O requires Linux")
}
