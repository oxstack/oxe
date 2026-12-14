//! Compare separate, warmed CPU and approximate Vulkan runs on identical IDs.
use model::engine::vulkan::generate;
use sha2::{Digest, Sha256};

fn main() -> Result<(), String> {
    let path = std::env::args_os().nth(1).ok_or("expected GGUF")?;
    if std::env::args_os().nth(2).is_some_and(|a| a == "phases") {
        return model::engine::vulkan::qualify(path.as_ref(), &[7, 6, 5, 4, 3, 2, 1, 0], |r| {
            println!("{r:?}")
        });
    }
    let n: u32 = std::env::args()
        .nth(2)
        .map_or(Ok(64), |v| v.parse())
        .map_err(|_| "invalid length")?;
    if !(1..=4096).contains(&n) {
        return Err("length must be 1..4096".into());
    }
    let prompt: Vec<_> = (1024..1024 + n).collect();
    let run = |mode: &str| {
        std::env::set_var("OXE_LLM_VULKAN", mode);
        let r = generate(path.as_ref(), &[7, 6, 5, 4], &prompt, 16)?;
        let mut hash = Sha256::new();
        for id in &r.tokens {
            hash.update(id.to_le_bytes());
        }
        println!(
            "{mode} layers={} stats={:?} decode_GB_s={:?} PP{n}={:.3} TG16={:.3} verify8_ms={:.3} top1={} sha256={:x}",
            r.layers,
            r.stats,
            r.decode_gb_s,
            f64::from(n) / r.prefill.as_secs_f64(),
            16. / r.decode.as_secs_f64(),
            r.verify.as_secs_f64()*1000.,
            r.tokens[0],
            hash.finalize()
        );
        Ok::<_, String>(r)
    };
    let a = run("off")?;
    let b = run("on")?;
    let (mut aa, mut ab, mut bb, mut ulp) = (0., 0., 0., 0);
    let key = |x: f32| {
        if x.is_sign_negative() {
            !x.to_bits()
        } else {
            x.to_bits() | 0x80000000
        }
    };
    for (&x, &y) in a.logits.iter().zip(&b.logits) {
        assert!(x.is_finite() && y.is_finite());
        ulp = ulp.max(key(x).abs_diff(key(y)));
        let (x, y) = (f64::from(x), f64::from(y));
        aa += x * x;
        ab += x * y;
        bb += y * y;
    }
    println!(
        "max_ulp={ulp} cosine={:.10} equal_ids={}/17",
        ab / (aa * bb).sqrt(),
        a.tokens
            .iter()
            .zip(&b.tokens)
            .filter(|(x, y)| x == y)
            .count()
    );
    Ok(())
}
