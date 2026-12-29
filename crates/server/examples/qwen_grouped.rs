//! Read-only Qwen4 prefill qualification. Pass a GGUF and JSON arrays of
//! prompt IDs. Run once with native weights and once with grouped streaming.
//! The strict digest includes every logit in all 16 teacher-forced rows.
use server::{
    engine::{Engine, FastConfig, FastMode},
    qwen4_engine::Qwen4Engine,
    sampling::argmax,
};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::PathBuf};

fn log_z(row: &[f32]) -> f64 {
    assert!(row.iter().all(|v| v.is_finite()));
    let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    max + row
        .iter()
        .map(|&v| (f64::from(v) - max).exp())
        .sum::<f64>()
        .ln()
}

fn kl(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (za, zb) = (log_z(a), log_z(b));
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let p = f64::from(x) - za;
            p.exp() * (p - (f64::from(y) - zb))
        })
        .sum()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let path = args.next().ok_or("expected Qwen4 GGUF and prompt IDs")?;
    let mut engine =
        Qwen4Engine::open_with_mtp_and_npu(&path, 12288, 6, 7, 0, &[], Some("device"))?;
    assert!(engine.npu_active());
    let grouped = engine.arith_id().contains("w4a8_moe=grouped");
    println!("profile={}", engine.arith_id());
    for file in args {
        let ids: Vec<u32> = serde_json::from_reader(File::open(file)?.take(128 << 10))?;
        assert!((64..=12272).contains(&ids.len()));
        let mut reference: Vec<Vec<f32>> = Vec::new();
        for (label, mode) in [
            ("strict", FastMode::Strict),
            (
                "fast",
                FastMode::NearLossless(FastConfig::default_near_lossless()),
            ),
            ("turbo", FastMode::NearLossless(FastConfig::default_turbo())),
            ("replay", FastMode::Strict),
        ] {
            engine.set_fast_mode(FastMode::Strict);
            engine.reset();
            assert_eq!(
                engine.prepare_fast_experts(mode)?,
                grouped && mode.is_fast()
            );
            let mut logits = engine.prefill(&ids)?.to_vec();
            engine.set_decode_mode(mode);
            let mut digest = Sha256::new();
            let mut matches = 0;
            let mut divergences = Vec::new();
            for i in 0..16 {
                assert_eq!(logits.len(), engine.n_vocab());
                for x in &logits {
                    digest.update(x.to_le_bytes());
                }
                if label == "strict" {
                    reference.push(logits.clone());
                }
                let teacher = argmax(&reference[i]);
                matches += usize::from(teacher == argmax(&logits));
                divergences.push(kl(&reference[i], &logits));
                if i < 15 {
                    logits = engine.decode(teacher)?.to_vec();
                }
            }
            engine.report_stats();
            println!("n={} vocab={} mode={label} sha256={:x} match={matches}/16 first_kl={:.9} mean_kl={:.9} max_kl={:.9}",ids.len(),engine.n_vocab(),digest.finalize(),divergences[0],divergences.iter().sum::<f64>()/16.,divergences.iter().copied().fold(0.,f64::max));
            if !grouped {
                break;
            }
        }
    }
    Ok(())
}
