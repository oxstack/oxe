//! Strict FITQ2 benchmark. `--preverified on` requires immutable, externally
//! verified shards. Build with `npu-device,fitq-adreno` for the device routes.
#[cfg(target_os = "linux")]
mod bench {
    use qwen4exp::{
        fitq_admission::{FitqAdmissionEstimate, FitqExpertResidency},
        fitq_draft::greedy,
        fitq_experts::{quiet_pool, CpuTeam, Executor},
        fitq_model::FitqModel,
        fitq_tokenizer, FitqQwen4Engine,
    };
    use std::{
        io::{Error, Result},
        path::PathBuf,
        time::Instant,
    };
    fn usage() -> Error {
        Error::other("usage: fitq-qwen4 --model DIR [--prompt-tokens N --gen-tokens M --threads K --npu on|off --adreno on|off --mtp on|off --streamed-hot-mib B --preverified on|off]")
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
        model: PathBuf,
        prompt: usize,
        gen: usize,
        threads: usize,
        hot: u64,
        npu: bool,
        adreno: bool,
        mtp: bool,
        preverified: bool,
    }
    impl Options {
        fn parse() -> Result<Self> {
            let mut opts = Self {
                prompt: 16,
                gen: 8,
                threads: 6,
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
                    "--model" => opts.model = PathBuf::from(&v),
                    "--prompt-tokens" => opts.prompt = num()?,
                    "--gen-tokens" => opts.gen = num()?,
                    "--threads" => opts.threads = num()?,
                    "--streamed-hot-mib" => {
                        opts.hot = (num()? as u64).checked_mul(1 << 20).ok_or_else(usage)?
                    }
                    "--npu" => opts.npu = toggle()?,
                    "--adreno" => opts.adreno = toggle()?,
                    "--mtp" => opts.mtp = toggle()?,
                    "--preverified" => opts.preverified = toggle()?,
                    _ => return Err(usage()),
                }
            }
            if !opts.model.is_dir()
                || opts.prompt == 0
                || opts.gen == 0
                || opts.prompt.saturating_add(opts.gen) > 1 << 20
                || !(1..=64).contains(&opts.threads)
            {
                return Err(usage());
            }
            Ok(opts)
        }
    }
    pub fn run() -> Result<()> {
        let o = Options::parse()?;
        if o.npu && !cfg!(feature = "npu-device") {
            return Err(Error::other("--npu on requires feature npu-device"));
        }
        if o.adreno && !cfg!(feature = "fitq-adreno") {
            return Err(Error::other("--adreno on requires feature fitq-adreno"));
        }
        let start = Instant::now();
        let mode = if o.hot == 0 {
            FitqExpertResidency::Resident
        } else {
            FitqExpertResidency::Streamed { hot_bytes: o.hot }
        };
        let ctx = o.prompt + o.gen;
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
        let plan = FitqAdmissionEstimate::new(
            model.active_weights()?,
            mode,
            ctx.next_multiple_of(2048) as u64,
            (2 << 30) + extra,
            o.npu,
        )?;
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
        if o.adreno {
            engine.enable_adreno()?;
        }
        let pool = quiet_pool(o.threads)?;
        let team = CpuTeam::new(&pool)?;
        let mut cpu = Executor::CpuTeam(&team);
        let tok = fitq_tokenizer::load(&o.model)?;
        let seed = tok.encode("Count from one to ten. ", false, false);
        if seed.is_empty() {
            return Err(usage());
        }
        let prompt: Vec<_> = seed.into_iter().cycle().take(o.prompt).collect();
        let mut prefill = |exec: &mut Executor<'_, '_>| -> Result<usize> {
            println!(
                "load_ms={:.3} rss_mib={:.3}",
                start.elapsed().as_secs_f64() * 1000.,
                rss()?
            );
            let t = Instant::now();
            let mut logits = Vec::new();
            for chunk in prompt.chunks(2048) {
                logits = engine.prefill(exec, chunk)?;
            }
            println!(
                "prefill_tokens={} prefill_tok_s={:.4}",
                prompt.len(),
                prompt.len() as f64 / t.elapsed().as_secs_f64()
            );
            greedy(&logits)
        };
        let first = if o.npu {
            #[cfg(feature = "npu-device")]
            {
                let mut device = oxn::device::Device::open(1).map_err(Error::other)?;
                let result = (|| {
                    let mut stage =
                        oxn::fitq::Staging::new(&mut device, qwen4exp::fitq_npu_prefill::CAPACITY)
                            .map_err(Error::other)?;
                    prefill(&mut Executor::Hexagon(&mut stage))
                })();
                device.close().map_err(Error::other)?;
                result?
            }
            #[cfg(not(feature = "npu-device"))]
            return Err(usage());
        } else {
            prefill(&mut cpu)?
        };
        let mut generated = vec![first as u32];
        let mut accepted = 0;
        let t = Instant::now();
        for _ in 1..o.gen {
            let token = *generated.last().unwrap();
            let next = if o.mtp {
                let (winner, ok) = engine.verified_step_with(&mut cpu, token)?;
                accepted += usize::from(ok);
                winner
            } else {
                greedy(&engine.prefill(&mut cpu, &[token])?)?
            };
            generated.push(next as u32);
        }
        let steps = o.gen - 1;
        println!(
            "decode_steps={steps} decode_tok_s={:.4} rss_mib={:.3}",
            steps as f64 / t.elapsed().as_secs_f64(),
            rss()?
        );
        if o.mtp {
            println!(
                "mtp_accepted={accepted}/{steps} mtp_acceptance={:.6}",
                accepted as f64 / steps.max(1) as f64
            );
        }
        let count = fitq::counters::scalar_fallbacks();
        println!(
            "scalar_fallbacks={count} preview={:?}",
            tok.decode(&generated[..generated.len().min(64)], true)
        );
        assert_eq!(count, 0);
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
