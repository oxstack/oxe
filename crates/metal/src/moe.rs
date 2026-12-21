//! MiniCPM5 prompt graph and isolated routed-branch probe.
use super::*;
use model::{desc::ExpertGating, weights::WeightRef};

fn source() -> String {
    format!(
        "{}#define MINI_GRAPH 1\n{}{}{}\0",
        if cfg!(feature = "mini-experimental") {
            "#define MINI_EXPERIMENTAL 1\n"
        } else {
            ""
        },
        &SOURCE[..SOURCE.len() - 1],
        include_str!("moe.metal"),
        if cfg!(feature = "mini-experimental") {
            include_str!("mini_small.metal")
        } else {
            ""
        }
    )
}

/// Compile model-independent kernels at engine startup.
pub fn prepare() {
    // SAFETY: preparation consumes the NUL-terminated source synchronously.
    unsafe { oxe_mini_prepare(source().as_ptr()) }
}

unsafe extern "C" {
    fn oxe_mini_prepare(source: *const u8);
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
        model: *const Mini,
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

/// Time three submissions with deterministic activations and real weights.
/// Warm up 12 times for up to eight rows. Compare sampled rows to CPU GEMVs.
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
    let source = source();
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
            std::ptr::null(),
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
    let mut digest = Sha256::new();
    for value in y {
        digest.update(value.to_le_bytes());
    }
    let hash = digest.finalize();
    println!(
        "layer={layer} rows={rows} down={qd:?} GPU seconds={seconds:?} sampled min cosine={worst} output_sha256={hash:x}"
    );
    Ok(())
}

#[repr(C)]
struct Mini {
    offsets: [[usize; 15]; 28],
    norm: usize,
    head: usize,
    types: [[u32; 2]; 28],
    context: u32,
    stride: u32,
    kv: *mut u8,
    taps: *mut f32,
    rope: *const f32,
    ready: Option<unsafe extern "C" fn(*mut std::ffi::c_void, *const f32, usize)>,
    context_ptr: *mut std::ffi::c_void,
}

pub(super) type Inject<'a> = &'a mut dyn FnMut(&[f32]);

struct Callback<'a> {
    inject: Option<Inject<'a>>,
    len: usize,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

unsafe extern "C" fn ready(ctx: *mut std::ffi::c_void, ptr: *const f32, len: usize) {
    // SAFETY: oxe_moe_probe calls this synchronously at most once on the
    // calling thread. The shared event fences all writes to the buffer,
    // which the native caller retains through command completion.
    let cb = unsafe { &mut *ctx.cast::<Callback<'_>>() };
    if ptr.is_null() || len != cb.len {
        return;
    }
    if let Some(inject) = cb.inject.take() {
        cb.panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            inject(unsafe { std::slice::from_raw_parts(ptr, len) });
        }))
        .err();
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prompt(
    plan: &model::plan::Plan,
    ws: &model::weights::WeightStore,
    tokens: &[u32],
    kv: &mut [u8],
    logits: &mut [f32],
    taps: &mut [f32],
    (ctx, stride): (usize, usize),
    inject: Option<Inject<'_>>,
) -> Option<u32> {
    let d = &plan.desc;
    if plan.layers.len() != 28
        || d.n_head != 32
        || d.n_head_kv != 2
        || d.head_dim != 128
        || d.n_rot != 128
        || d.rope_freq_base != 5000000.
        || !d.rope_neox
        || d.is_imrope
        || d.n_ctx_train > i32::MAX as usize
        || d.rms_eps != 1e-6
        || d.n_expert != 160
        || d.n_expert_used != 16
        || !d.expert_weights_norm
        || !matches!(d.expert_gating, ExpertGating::Sigmoid)
        || !d.expert_weights_scale.is_finite()
        || d.expert_weights_scale <= 0.
        || logits.len() != 130560
        || kv.len() != 28 * 256 * 2 * (ctx + stride)
        || (!taps.is_empty() && taps.len() != tokens.len() * 5 * 2048)
    {
        return None;
    }
    let arena = &ws.arena;
    let check = |id, k, n, e, q: Option<QType>| {
        let w = ws.get(id);
        let off = w.ptr.checked_sub(arena.base() as usize)?;
        let len = q.map_or(4 * k, |q| q.row_bytes(k)) * n * e;
        (w.layout == q.map_or(Layout::F32, Layout::Packed)
            && (w.k, w.rows, w.n_expert, w.bytes) == (k, n, e, len)
            && off % 4 == 0
            && off <= arena.len()
            && len <= arena.len() - off)
            .then_some(off)
    };
    let ty = |id| match ws.get(id).layout {
        Layout::Packed(QType::Q4K) => Some((Some(QType::Q4K), 4)),
        Layout::Packed(QType::Q6K) => Some((Some(QType::Q6K), 6)),
        _ => None,
    };
    let mut angles = vec![0.; tokens.len() * 128];
    for (pos, row) in angles.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        // SAFETY: four sections, 128 rotary dimensions, 128 outputs.
        unsafe {
            kernels_sys::ffi::oxe_mrope_cache_init(
                pos as i64,
                d.rope_sections.as_ptr(),
                0,
                128,
                128,
                d.rope_freq_base,
                1.,
                0.,
                d.rope_attn_factor,
                32.,
                1.,
                d.n_ctx_train as i32,
                0,
                row.as_mut_ptr(),
            );
        }
    }
    let mut cb = Callback {
        inject,
        len: taps.len(),
        panic: None,
    };
    let mut m = Mini {
        ready: cb.inject.is_some().then_some(ready),
        context_ptr: std::ptr::from_mut(&mut cb).cast(),
        offsets: [[0; 15]; 28],
        types: [[0; 2]; 28],
        context: ctx as u32,
        stride: stride as u32,
        norm: check(plan.out_norm, 2048, 1, 1, None)?,
        head: check(plan.output, 2048, 130560, 1, Some(QType::Q6K))?,
        kv: kv.as_mut_ptr(),
        taps: if taps.is_empty() {
            std::ptr::null_mut()
        } else {
            taps.as_mut_ptr()
        },
        rope: angles.as_ptr(),
    };
    let q4 = Some(QType::Q4K);
    for (l, layer) in plan.layers.iter().enumerate() {
        let Mixer::Attention {
            q,
            k,
            v,
            gate: Some(gate),
            out,
            q_norm: None,
            k_norm: None,
        } = layer.mixer
        else {
            return None;
        };
        let (vq, vt) = ty(v)?;
        let w = &mut m.offsets[l];
        w[..7].copy_from_slice(&[
            check(layer.attn_norm, 2048, 1, 1, None)?,
            check(q, 2048, 4096, 1, q4)?,
            check(k, 2048, 256, 1, q4)?,
            check(v, 2048, 256, 1, vq)?,
            check(gate, 2048, 4096, 1, q4)?,
            check(out, 4096, 2048, 1, q4)?,
            check(layer.post_norm, 2048, 1, 1, None)?,
        ]);
        let (g, u, dn, width) = match &layer.ffn {
            Ffn::Dense(f) if l == 0 => (f.gate, f.up, f.down, 8192),
            Ffn::Moe(f) if l > 0 => {
                w[10..].copy_from_slice(&[
                    check(f.router, 2048, 160, 1, None)?,
                    check(f.exp_probs_b?, 160, 1, 1, None)?,
                    check(f.gate_exps, 2048, 512, 160, q4)?,
                    check(f.up_exps, 2048, 512, 160, q4)?,
                    check(f.down_exps, 512, 2048, 160, ty(f.down_shexp)?.0)?,
                ]);
                (f.gate_shexp, f.up_shexp, f.down_shexp, 512)
            }
            _ => return None,
        };
        let (dq, dt) = ty(dn)?;
        w[7..10].copy_from_slice(&[
            check(g, 2048, width, 1, q4)?,
            check(u, 2048, width, 1, q4)?,
            check(dn, width, 2048, 1, dq)?,
        ]);
        m.types[l] = [vt, dt];
    }
    let mut x = vec![0.; tokens.len() * 2048];
    for (&token, row) in tokens.iter().zip(x.as_chunks_mut::<2048>().0) {
        model::dflash::embed_token_from_weights(plan, ws, token, row).ok()?;
    }
    let source = source();
    let mut seconds = [0.; 3];
    // SAFETY: all tensor extents, cache strides and output spans checked.
    // The caller exclusively owns the engine until this command finishes.
    let ok = unsafe {
        oxe_moe_probe(
            source.as_ptr(),
            arena.base(),
            arena.len(),
            std::ptr::null(),
            4,
            d.expert_weights_scale,
            x.as_ptr(),
            logits.as_mut_ptr(),
            tokens.len() as u32,
            seconds.as_mut_ptr(),
            &m,
        )
    };
    if let Some(payload) = cb.panic {
        std::panic::resume_unwind(payload);
    }
    if !ok {
        return None;
    }
    eprintln!("oxe Metal: resident MiniCPM5 prompt, {} rows", tokens.len());
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i as u32)
}
