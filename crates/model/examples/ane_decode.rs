//! Strict greedy A/B harness. Pass target and optionally a DSpark or DFlash2 sidecar.
use model::{
    dflash::{
        embed_token_from_weights, is_dflash2_gguf, DFlash2Driver, DFlash2Model, DsparkDriver,
        DsparkModel,
    },
    engine::{Engine, EngineConfig, EngineOptions},
};
use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};
fn main() -> Result<(), String> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let target = args.next().ok_or("expected target")?;
    let tokenizer = tokenizer::Tokenizer::from_gguf(&target).map_err(|e| e.to_string())?;
    let prompt = tokenizer.encode(
        concat!(
            "<|im_start|>user\nWrite a Python function to compute the first n Fibonacci numbers.",
            " Include an example.<|im_end|>\n<|im_start|>assistant\n"
        ),
        true,
        true,
    );
    let cpus = [7, 6, 5, 4];
    let pool = sched::Pool::new(&cpus, Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let n_ctx = 512;
    let loaded = model::load::open(&target, cpus.len(), n_ctx, &Default::default())?;
    let (plan, ws) = (&loaded.plan, &loaded.ws);
    let mut eng = Engine::with_options(
        plan,
        ws,
        EngineConfig {
            n_ctx,
            logits: true,
            trace: false,
            profile: false,
        },
        EngineOptions {
            verify_lanes: 8,
            ..Default::default()
        },
    )?;
    enum Driver {
        Spark(Box<DsparkDriver>),
        Flash(Box<DFlash2Driver>),
    }
    let mut driver = if let Some(path) = args.next() {
        let d = &plan.desc;
        if is_dflash2_gguf(&path) {
            let model = DFlash2Model::load_with_ctx(
                &path,
                &target,
                d.n_layer,
                d.n_embd,
                d.n_vocab,
                Some(n_ctx),
                cpus.len(),
                matches!(
                    ws.get(plan.output).layout,
                    model::weights::Layout::Packed(_)
                ),
                |id, out| embed_token_from_weights(plan, ws, id, out),
            )?;
            let mut drv = DFlash2Driver::new(&mut eng, model, 7)?;
            drv.sam_enabled = false;
            drv.tree_enabled = false;
            drv.two_block_enabled = false;
            Some(Driver::Flash(Box::new(drv)))
        } else {
            let mut model =
                DsparkModel::load(&path, d.n_layer, d.n_embd, d.n_vocab, n_ctx, cpus.len())?;
            model.apply_draft_vocab_from_env(&target)?;
            let depth = model.cfg.max_draft_tokens();
            let mut drv = DsparkDriver::new(&mut eng, model, depth)?;
            drv.sam_enabled = false;
            drv.tree_enabled = false;
            drv.two_block_enabled = false;
            Some(Driver::Spark(Box::new(drv)))
        }
    } else {
        None
    };
    let start = Instant::now();
    let mut x = match &mut driver {
        Some(Driver::Spark(d)) => d.prefill_batched(&eng, &pool, &pool, &prompt, 64),
        Some(Driver::Flash(d)) => d.prefill_batched(&eng, &pool, &pool, &prompt, 64),
        None => eng.prefill(&pool, &prompt, 64).ok_or("empty prompt")?,
    };
    let pp = start.elapsed();
    #[cfg(all(target_os = "linux", feature = "ane-profile"))]
    oxe_ane::drm::profile::take();
    let mut ids = vec![x];
    let mut block = Vec::new();
    let mut logits = Sha256::new();
    let mut record = |row: &[f32]| {
        assert_eq!(row.len(), plan.desc.n_vocab);
        for value in row {
            assert!(value.is_finite());
            logits.update(value.to_le_bytes());
        }
    };
    record(eng.logits());
    let mut measured = Duration::ZERO;
    while ids.len() < 65 {
        let now = Instant::now();
        if let Some(d) = &mut driver {
            match d {
                Driver::Spark(d) => d.step(&eng, &pool, x, &mut block),
                Driver::Flash(d) => d.step(&eng, &pool, x, &mut block),
            }
            x = *block.last().ok_or("empty block")?;
            measured += now.elapsed();
            // A tree can commit non-contiguous lanes. Exclude surplus rows
            // in the final block from both digests, but charge all work.
            let path = match d {
                Driver::Spark(d) => d.last_path(),
                Driver::Flash(d) => d.last_path(),
            };
            assert_eq!(path.len(), block.len());
            for &lane in path.iter().take(65 - ids.len()) {
                record(eng.logits_lane(lane));
            }
            ids.extend_from_slice(&block);
        } else {
            x = eng.step(&pool, x);
            measured += now.elapsed();
            record(eng.logits());
            ids.push(x);
        }
    }
    let elapsed = measured.as_secs_f64();
    let mut tokens = Sha256::new();
    for id in &ids[..65] {
        tokens.update(id.to_le_bytes());
    }
    println!(
        "ids65_sha256={:x} logits65_sha256={:x} wall_s={:.6} pp_s={:.6}",
        tokens.finalize(),
        logits.finalize(),
        start.elapsed().as_secs_f64(),
        pp.as_secs_f64()
    );
    #[cfg(all(target_os = "linux", feature = "ane-profile"))]
    println!(
        "exec_count_pack_ns_exec_ns_unpack_ns={:?}",
        oxe_ane::drm::profile::take()
    );
    println!(
        "pp={} {:.2} tok/s decode64={:.3} s {:.3} tok/s computed={} sha256={:x}",
        prompt.len(),
        prompt.len() as f64 / pp.as_secs_f64(),
        elapsed,
        64. / elapsed,
        ids.len() - 1,
        Sha256::digest(tokenizer.decode_bytes(&ids[..65], true))
    );
    println!("ids={:?}", &ids[..65]);
    if let Some(d) = driver.as_ref() {
        let s = match d {
            Driver::Spark(d) => &d.stats,
            Driver::Flash(d) => &d.stats,
        };
        println!(
            "steps={} draft_ms={:.3} accepted={}/{} sam={} plain={}",
            s.steps,
            s.draft_s * 1000. / s.steps.max(1) as f64,
            s.accepted,
            s.drafted,
            s.sam_steps,
            s.plain_steps
        );
    }
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        println!(
            "{}",
            status
                .lines()
                .find(|l| l.starts_with("VmHWM"))
                .unwrap_or_default()
        );
    }
    Ok(())
}
