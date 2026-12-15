//! Isolated MiniCPM5 routed-branch probe. Never publishes model state.
use super::*;
use model::{desc::ExpertGating, weights::WeightRef};

unsafe extern "C" {
    fn oxe_moe_probe(
        source: *const u8,
        mapping: *mut u8,
        bytes: usize,
        offsets: *const usize,
        down: u32,
        scale: f32,
        input: *const f32,
        output: *mut f32,
        rows: u32,
        seconds: *mut f64,
    ) -> bool;
}

fn projection(w: &WeightRef, expert: usize, x: &[f32]) -> Vec<f32> {
    let q = w.qtype();
    let mut a = vec![0; q.act().bytes(x.len())];
    kernels_sys::quantize_act(q.act(), x, &mut a);
    let mut y = vec![0.; w.rows];
    // SAFETY: caller checked the complete mapped tensor extent and layout.
    let bytes = unsafe { std::slice::from_raw_parts(w.ptr as *const u8, w.bytes) };
    kernels_sys::gemv(q, x.len(), &mut y, &bytes[expert * w.expert_bytes()..], &a);
    y
}

/// Run three submissions with deterministic synthetic activations and real
/// expert weights. Compare sampled rows to independently routed CPU GEMVs.
pub fn probe(path: &Path, layer: usize, rows: usize) -> Result<(), String> {
    if !(1..=4096).contains(&rows) {
        return Err("expected 1..4096 rows".into());
    }
    let model = model::load::open(path, 8, 512, &Default::default())?;
    let d = &model.plan.desc;
    if d.arch != "minicpm5_moe"
        || d.n_expert != 160
        || d.n_expert_used != 16
        || !matches!(d.expert_gating, ExpertGating::Sigmoid)
        || !d.expert_weights_norm
        || !d.expert_weights_scale.is_finite()
        || d.expert_weights_scale <= 0.
    {
        return Err("expected MiniCPM5 sigmoid top-16".into());
    }
    let Some(Ffn::Moe(f)) = model.plan.layers.get(layer).map(|l| &l.ffn) else {
        return Err("expected MoE layer".into());
    };
    let [router, bias, gate, up, down] = [
        f.router,
        f.exp_probs_b.ok_or("missing selection bias")?,
        f.gate_exps,
        f.up_exps,
        f.down_exps,
    ]
    .map(|id| model.ws.get(id));
    let (qd, kind) = match down.layout {
        Layout::Packed(QType::Q4K) => (QType::Q4K, 4),
        Layout::Packed(QType::Q6K) => (QType::Q6K, 6),
        _ => return Err("unsupported expert down".into()),
    };
    let arena = &model.ws.arena;
    let mut offsets = [0usize; 5];
    for (slot, (w, k, n, count, ty)) in offsets.iter_mut().zip([
        (router, 2048, 160, 1, None),
        (bias, 160, 1, 1, None),
        (gate, 2048, 512, 160, Some(QType::Q4K)),
        (up, 2048, 512, 160, Some(QType::Q4K)),
        (down, 512, 2048, 160, Some(qd)),
    ]) {
        *slot = w
            .ptr
            .checked_sub(arena.base() as usize)
            .ok_or("unmapped weight")?;
        let len = ty.map_or(4 * k, |q| q.row_bytes(k)) * n * count;
        if w.layout != ty.map_or(Layout::F32, Layout::Packed)
            || (w.k, w.rows, w.n_expert, w.bytes) != (k, n, count, len)
            || *slot % 4 != 0
            || *slot > arena.len()
            || len > arena.len() - *slot
        {
            return Err(format!(
                "unexpected expert layout {:?} {}x{}x{}",
                w.layout, w.k, w.rows, w.n_expert
            ));
        }
    }
    let source = format!(
        "{}{}\0",
        &SOURCE[..SOURCE.len() - 1],
        include_str!("moe.metal")
    );
    let mut seed = 12345u32;
    let x: Vec<_> = (0..rows * 2048)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32) as f32 / 2147483648.
        })
        .collect();
    let mut y = vec![0.; x.len()];
    let mut seconds = [0.; 3];
    // SAFETY: all five weight spans were checked against the mapping.
    // Both row buffers and all three timings live until synchronous return.
    if !unsafe {
        oxe_moe_probe(
            source.as_ptr(),
            arena.base(),
            arena.len(),
            offsets.as_ptr(),
            kind,
            d.expert_weights_scale,
            x.as_ptr(),
            y.as_mut_ptr(),
            rows as u32,
            seconds.as_mut_ptr(),
        )
    } {
        return Err("Metal MoE execution failed".into());
    }
    if !y.iter().all(|v| v.is_finite()) {
        return Err("nonfinite projection".into());
    }
    let mut worst = 1.0f64;
    for t in [0, rows / 2, rows - 1] {
        let input = &x[t * 2048..][..2048];
        let mut scores: Vec<_> = router
            .f32_slice()
            .as_chunks::<2048>()
            .0
            .iter()
            .enumerate()
            .map(|(e, w)| {
                let dot = w.iter().zip(input).map(|(a, b)| a * b).sum::<f32>();
                let p = 1. / (1. + (-dot).exp());
                (e, p, p + bias.f32_slice()[e])
            })
            .collect();
        scores.sort_by(|a, b| b.2.total_cmp(&a.2));
        scores.truncate(16);
        let total = scores.iter().map(|s| s.1).sum::<f32>().max(1. / 16384.);
        let mut reference = vec![0.; 2048];
        for (e, p, _) in scores {
            let mut hidden = projection(gate, e, input);
            for (g, u) in hidden.iter_mut().zip(projection(up, e, input)) {
                *g = *g / (1. + (-*g).exp()) * u;
            }
            let weight = p / total * d.expert_weights_scale;
            for (r, v) in reference.iter_mut().zip(projection(down, e, &hidden)) {
                *r += weight * v;
            }
        }
        let (mut xx, mut xy, mut yy) = (0., 0., 0.);
        for (&a, &b) in reference.iter().zip(&y[t * 2048..]) {
            let (a, b) = (a as f64, b as f64);
            xx += a * a;
            xy += a * b;
            yy += b * b;
        }
        let cosine = xy / (xx * yy).sqrt();
        if !cosine.is_finite() || cosine < 0.98 {
            return Err(format!("row {t} cosine {cosine}"));
        }
        worst = worst.min(cosine);
    }
    println!(
        "layer={layer} rows={rows} down={qd:?} GPU seconds={seconds:?} sampled min cosine={worst}"
    );
    Ok(())
}
