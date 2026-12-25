//! MiniCPM5 prompt graph, resident decode session and projection probes.
use super::*;
use model::{desc::ExpertGating, weights::WeightRef};

/// Part of the persisted MiniCPM5 prompt arithmetic identity.
pub const GPU_GATE: bool = cfg!(feature = "mini-gpu-gate");

fn source(narrow: bool) -> String {
    format!(
        "{}{}#define MINI_GRAPH 1\n{}{}{}{}\0",
        if cfg!(feature = "mini-fused-gate") {
            "#define MINI_FUSED_GATE 1\n"
        } else {
            ""
        },
        if cfg!(feature = "mini-shared-gqa") {
            "#define MINI_SHARED_GQA 1\n"
        } else {
            ""
        },
        &SOURCE[..SOURCE.len() - 1],
        include_str!("moe.metal"),
        if cfg!(feature = "mini-gemv") && (narrow || cfg!(feature = "mini-experimental")) {
            concat!(
                include_str!("mini_gemv.metal"),
                "\n",
                include_str!("mini_dspark.metal")
            )
        } else {
            ""
        },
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
    unsafe { oxe_mini_prepare(source(false).as_ptr()) }
}

unsafe extern "C" {
    #[cfg(feature = "mini-gemv")]
    fn oxe_mini_linear_probe(
        source: *const u8,
        weights: *const u8,
        bytes: usize,
        q: u32,
        k: u32,
        n: u32,
        input: *const f32,
        output: *mut f32,
        draft: bool,
    ) -> bool;
    fn oxe_mini_new(
        source: *const u8,
        mapping: *mut u8,
        bytes: usize,
        angles: *const f32,
        context: u32,
        flash: bool,
        unretained: bool,
    ) -> *mut c_void;
    fn oxe_mini_bind_draft(
        session: *mut c_void,
        matrices: *const *const u8,
        norms: *const *const f32,
        k: *mut u16,
        v: *mut u16,
        shape: *const u32,
    ) -> *mut c_void;
    fn oxe_mini_free_draft(views: *mut c_void);
    fn oxe_mini_draft(
        session: *mut c_void,
        views: *mut c_void,
        embedding: usize,
        ids: *const u32,
        taps: *const f32,
        shape: *const u32,
        hidden: *mut f32,
        top: *mut u32,
    ) -> bool;
    fn oxe_mini_unbind(session: *mut c_void);
    fn oxe_mini_free(session: *mut c_void);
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

#[cfg(feature = "mini-gemv")]
fn check_replay(row: usize, single: &[f32], batch: &[f32]) -> Result<(), String> {
    assert_eq!(single.len(), batch.len());
    for (i, (&a, &b)) in single.iter().zip(batch).enumerate() {
        if !a.is_finite() || a.to_bits() != b.to_bits() {
            return Err(format!(
                "replay mismatch at row {row}, channel {i}: {a:?} vs {b:?}"
            ));
        }
    }
    Ok(())
}

fn activations(len: usize) -> Vec<f32> {
    let mut seed = 12345u32;
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32) as f32 / 2147483648.
        })
        .collect()
}

fn cosine(reference: &[f32], y: &[f32]) -> f64 {
    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
    for (&a, &b) in reference.iter().zip(y) {
        let (a, b) = (a as f64, b as f64);
        xx += a * a;
        xy += a * b;
        yy += b * b;
    }
    xy / (xx * yy).sqrt()
}

/// Time three submissions with deterministic activations and real weights.
/// With mini-gemv, warm up 128 times for up to 16 rows and replay each
/// row independently. Compare sampled rows to CPU GEMVs in both modes.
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
            || (cfg!(feature = "mini-gemv") && ty.is_some() && *slot % 16 != 0)
            || *slot > arena.len()
            || len > arena.len() - *slot
        {
            return Err(format!(
                "unexpected expert layout {:?} {}x{}x{}",
                w.layout, w.k, w.rows, w.n_expert
            ));
        }
    }
    let source = source(true);
    let x = activations(rows * 2048);
    let mut y = vec![0.; x.len()];
    let mut seconds = [0.; 3];
    let run = |input: &[f32], output: &mut [f32], timing: Option<&mut [f64; 3]>| {
        assert_eq!(input.len(), output.len());
        assert!(input.len().is_multiple_of(2048) && input.len() <= x.len());
        // SAFETY: all five weight spans were checked against the mapping.
        // Both row buffers and optional three timings live until synchronous
        // return. A null timing pointer requests one untimed replay.
        if !unsafe {
            oxe_moe_probe(
                source.as_ptr(),
                arena.base(),
                arena.len(),
                offsets.as_ptr(),
                kind,
                d.expert_weights_scale,
                input.as_ptr(),
                output.as_mut_ptr(),
                (input.len() / 2048) as u32,
                timing.map_or(std::ptr::null_mut(), |t| t.as_mut_ptr()),
                std::ptr::null(),
            )
        } {
            return Err(String::from("Metal MoE execution failed"));
        }
        Ok(())
    };
    run(&x, &mut y, Some(&mut seconds))?;
    #[cfg(feature = "mini-gemv")]
    if rows <= 16 {
        let mut single = vec![0.; 2048];
        for (t, input) in x.as_chunks::<2048>().0.iter().enumerate() {
            run(input, &mut single, None)?;
            check_replay(t, &single, &y[t * 2048..][..2048])?;
        }
        if rows > 8 {
            // Force every selected expert into the wide panel, regardless of
            // the routing distribution for the random inputs.
            let mut skew = vec![0.; x.len()];
            run(&x[..2048].repeat(rows), &mut skew, None)?;
            for (t, row) in skew.as_chunks::<2048>().0.iter().enumerate() {
                check_replay(t, &y[..2048], row)?;
            }
        }
        println!("replay_rows={rows} bitwise_match=true");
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
        let cosine = cosine(&reference, &y[t * 2048..][..2048]);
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
#[derive(Default)]
struct MiniPath {
    base: u32,
    first: u32,
    context: u32,
    stride: u32,
    layer: u32,
    masks: [u32; 16],
    positions: [u32; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MiniSpan {
    kv: *mut u8,
    base: u32,
    first: u32,
    rows: u32,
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
    session: *mut c_void,
    embedding: usize,
    ids: *const u32,
    hidden: *mut f32,
    top: *mut [u32; 4],
    path: MiniPath,
    spans: *const MiniSpan,
    matrix: u32,
    routed_k: u32,
    ticks: u32,
    stops: [u32; 17],
    chain_out: *mut u32,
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

fn layout(plan: &model::plan::Plan, ws: &model::weights::WeightStore) -> Option<Mini> {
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
            && off % (if q.is_some() { 16 } else { 4 }) == 0
            && off <= arena.len()
            && len <= arena.len() - off)
            .then_some(off)
    };
    let ty = |id| match ws.get(id).layout {
        Layout::Packed(QType::Q4K) => Some((Some(QType::Q4K), 4)),
        Layout::Packed(QType::Q6K) => Some((Some(QType::Q6K), 6)),
        _ => None,
    };
    let mut m = Mini {
        offsets: [[0; 15]; 28],
        types: [[0; 2]; 28],
        norm: check(plan.out_norm, 2048, 1, 1, None)?,
        head: check(plan.output, 2048, 130560, 1, Some(QType::Q6K))?,
        ready: None,
        context_ptr: std::ptr::null_mut(),
        context: 0,
        stride: 0,
        kv: std::ptr::null_mut(),
        taps: std::ptr::null_mut(),
        rope: std::ptr::null(),
        session: std::ptr::null_mut(),
        embedding: 0,
        ids: std::ptr::null(),
        hidden: std::ptr::null_mut(),
        top: std::ptr::null_mut(),
        path: MiniPath::default(),
        spans: std::ptr::null(),
        matrix: 0,
        routed_k: 16,
        ticks: 0,
        stops: [0; 17],
        chain_out: std::ptr::null_mut(),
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
    Some(m)
}

fn rotary(plan: &model::plan::Plan, rows: usize) -> Vec<f32> {
    let d = &plan.desc;
    let mut angles = vec![0.; rows * 128];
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
    angles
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
    let arena = &ws.arena;
    if logits.len() != 130560
        || kv.len() != 28 * 256 * 2 * (ctx + stride)
        || (!taps.is_empty() && taps.len() != tokens.len() * 5 * 2048)
    {
        return None;
    }
    let angles = rotary(plan, tokens.len());
    let mut cb = Callback {
        inject,
        len: taps.len(),
        panic: None,
    };
    let mut m = layout(plan, ws)?;
    m.ready = cb.inject.is_some().then_some(ready);
    m.context_ptr = std::ptr::from_mut(&mut cb).cast();
    m.context = ctx as u32;
    m.stride = stride as u32;
    m.kv = kv.as_mut_ptr();
    if !taps.is_empty() {
        m.taps = taps.as_mut_ptr();
    }
    m.rope = angles.as_ptr();
    let mut x = vec![0.; tokens.len() * 2048];
    for (&token, row) in tokens.iter().zip(x.as_chunks_mut::<2048>().0) {
        model::dflash::embed_token_from_weights(plan, ws, token, row).ok()?;
    }
    let source = source(false);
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
        sched::forbid_fallback("MiniCPM5 Metal resident prompt failed");
        return None;
    }
    eprintln!("oxe Metal: resident MiniCPM5 prompt, {} rows", tokens.len());
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i as u32)
}

pub const MAX_DECODE_CONTEXT: usize = 32_768;

/// `OXE_MINI_METAL_DECODE=on|1` asks for resident Metal decode and makes a
/// failed install fatal instead of falling back to the CPU path.
pub fn decode_required() -> bool {
    decode_requested(std::env::var("OXE_MINI_METAL_DECODE").ok().as_deref())
}

fn decode_requested(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on")
    )
}

/// Resident Metal decode is opt-in. Single-token Metal decode runs at ~80
/// tok/s on Apple M4 Pro against ~107 tok/s for the CPU SME2 path, so the
/// default keeps decode on the CPU and leaves Metal to prefill. The native
/// session checks unified memory and the working-set limit.
pub fn decode_enabled() -> bool {
    cfg!(feature = "mini-gemv") && crate::resident_enabled() && decode_required()
}

#[cfg(test)]
mod decode_gate_tests {
    use super::decode_requested;

    #[test]
    fn metal_decode_is_opt_in() {
        assert!(!decode_requested(None));
        assert!(!decode_requested(Some("")));
        assert!(!decode_requested(Some("off")));
        assert!(!decode_requested(Some("0")));
        assert!(!decode_requested(Some("true")));
        assert!(!decode_requested(Some("yes")));
        assert!(!decode_requested(Some("auto")));
        assert!(decode_requested(Some("on")));
        assert!(decode_requested(Some(" 1 ")));
        assert!(decode_requested(Some("ON")));
    }
}

pub fn attach(engine: &mut Engine<'_>) -> Result<(), String> {
    if !decode_enabled() || engine.plan.desc.arch != "minicpm5_moe" {
        return Ok(());
    }
    // Disabling batched verification keeps each lane on the same backend.
    let batch = !matches!(
        std::env::var("OXE_MINI_METAL_VERIFY")
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "off")
    );
    install(engine, batch)
}

fn install(engine: &mut Engine<'_>, batch: bool) -> Result<(), String> {
    if !cfg!(feature = "mini-gemv") || !(1..=MAX_DECODE_CONTEXT).contains(&engine.n_ctx) {
        return Err("MiniCPM5 requires mini-gemv and context <=32768".into());
    }
    let plan = engine.plan;
    let ws = engine.weights();
    let mut model = layout(plan, ws).ok_or("unsupported MiniCPM5 weights")?;
    let emb = ws.get(plan.embd);
    let offset = emb
        .ptr
        .checked_sub(ws.arena.base() as usize)
        .ok_or("unmapped embedding")?;
    if emb.layout != Layout::Raw(QType::Q4K)
        || (emb.k, emb.rows, emb.n_expert, emb.bytes) != (2048, 130560, 1, 130560 * 8 * 144)
        || offset % 4 != 0
        || offset > ws.arena.len()
        || emb.bytes > ws.arena.len() - offset
    {
        return Err(format!(
            "unexpected MiniCPM5 embedding {:?} {} {} {} {}",
            emb.layout, emb.k, emb.rows, emb.n_expert, emb.bytes
        ));
    }
    model.embedding = offset;
    model.context = engine.n_ctx as u32;
    let source = source(true);
    let angles = rotary(plan, engine.n_ctx);
    // Packed spans use standard attention. Select it before deriving the
    // session's state layout so replay uses the same reduction order.
    let flash = std::env::var("OXE_MINI_METAL_SPANS")
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
        != Ok("1")
        && !matches!(
            std::env::var("OXE_MINI_METAL_FLASH")
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "off")
        );
    // SAFETY: source and one rotary row per context position are consumed
    // synchronously. The session borrows the mapped weights through Drop.
    model.session = unsafe {
        oxe_mini_new(
            source.as_ptr(),
            ws.arena.base(),
            ws.arena.len(),
            angles.as_ptr(),
            model.context,
            flash,
            std::env::var("OXE_MINI_METAL_UNRETAINED")
                .map(|v| v.trim().eq_ignore_ascii_case("on"))
                .unwrap_or(true),
        )
    };
    if model.session.is_null() {
        return Err("MiniCPM5 Metal initialization failed".into());
    }
    let session = MiniMetalSession {
        draft: DraftLease::default(),
        prune: std::env::var("OXE_MINI_METAL_PRUNE")
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
            == Ok("on"),
        model,
        _weights: ws,
        flash,
        scale: plan.desc.expert_weights_scale,
        batch,
    };
    engine.install_mini_backend(Box::new(session))?;
    eprintln!("oxe Metal: resident MiniCPM5 decode verify={batch} flash={flash}");
    Ok(())
}

struct DraftViews(std::ptr::NonNull<c_void>);

// SAFETY: shared Metal resources are thread independent. The lease mutex
// serializes dispatch and destruction, including concurrent owner teardown.
unsafe impl Send for DraftViews {}
impl Drop for DraftViews {
    fn drop(&mut self) {
        // SAFETY: sole owner of a successfully constructed binding set.
        unsafe { oxe_mini_free_draft(self.0.as_ptr()) }
    }
}

// One lease per owner. Dropping either side synchronously clears both,
// even if the other owner outlives it or a new allocation reuses its address.
#[derive(Clone, Default)]
struct DraftLease(std::sync::Arc<std::sync::Mutex<Option<DraftViews>>>);
impl DraftLease {
    fn clear(&self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

impl Drop for DraftLease {
    fn drop(&mut self) {
        self.clear();
    }
}

struct MiniMetalSession<'a> {
    draft: DraftLease,
    prune: bool,
    flash: bool,
    model: Mini,
    _weights: &'a model::weights::WeightStore,
    scale: f32,
    batch: bool,
}

// SAFETY: the native queue is thread independent. One exclusive owner
// submits synchronously, and the weight mapping outlives its buffer.
unsafe impl Send for MiniMetalSession<'_> {}
impl Drop for MiniMetalSession<'_> {
    fn drop(&mut self) {
        self.draft.clear();
        // SAFETY: sole owner, no outstanding commands.
        unsafe {
            oxe_mini_free(self.model.session);
        }
    }
}

impl model::engine::MiniBackend for MiniMetalSession<'_> {
    fn split_attention(&self) -> bool {
        self.flash
    }

    fn pruned_routes(&self) -> bool {
        self.prune
    }

    unsafe fn draft(&mut self, mut b: model::dflash::MiniDraft<'_>) -> bool {
        let n = b.ids.len();
        let pending = b.taps.len() / 10240;
        if !(1..=7).contains(&n)
            || b.ids.iter().any(|&i| i >= 130560)
            || pending > 9
            || b.taps.len() != pending * 10240
            || b.start > b.end
            || pending > b.end
            || b.end > b.context
            || b.position < b.end
            || b.position > 32768
            || !(128..=32768).contains(&b.context)
            || !(b.context..=65536).contains(&b.stride)
            || b.k.len() != (b.context * 1280).next_multiple_of(8192)
            || b.v.len() != (b.stride * 1280).next_multiple_of(8192)
            || b.hidden.len() != n * 2048
            || b.top.len() != n * 64
            || b.matrices.len() != 37
            || b.norms.len() != 22
        {
            return false;
        }
        // Q4_K x8 stripes have 144 bytes per 256 weights. Each
        // projection has a 2048 dimension, including transposed O and down.
        let widths = std::iter::once(10240)
            .chain(
                [4096, 256, 256, 4096, 8192, 8192, 8192]
                    .into_iter()
                    .cycle()
                    .take(35),
            )
            .chain([16384]);
        let norms = std::iter::once(2048)
            .chain([2048, 128, 128, 2048].into_iter().cycle().take(20))
            .chain([2048]);
        if b.matrices
            .iter()
            .zip(widths)
            .any(|(m, w)| m.len() != w * 1152)
            || b.norms.iter().zip(norms).any(|(m, w)| m.len() != w)
        {
            return false;
        }
        let shape = [
            n,
            pending,
            b.context,
            b.stride,
            b.start,
            b.end,
            b.position,
            usize::from(b.warmup),
        ]
        .map(|x| x as u32);
        let lease = &mut self.draft;
        let linked = b
            .cached::<DraftLease>()
            .is_some_and(|other| std::sync::Arc::ptr_eq(&lease.0, &other.0));
        if !linked {
            *lease = DraftLease::default();
            b.replace_cache(lease.clone());
        }
        let mut views = lease.0.lock().unwrap();
        // A linked lease with no views already failed to bind. Retry only on a new lease.
        if !linked {
            let matrices = std::array::from_fn::<_, 37, _>(|i| b.matrices[i].as_ptr());
            let norms = std::array::from_fn::<_, 22, _>(|i| b.norms[i].as_ptr());
            // SAFETY: checked spans above. The caller ties all mappings to
            // the model lease and clears it before any backing storage moves.
            let ptr = unsafe {
                oxe_mini_bind_draft(
                    self.model.session,
                    matrices.as_ptr(),
                    norms.as_ptr(),
                    b.k.as_mut_ptr(),
                    b.v.as_mut_ptr(),
                    shape.as_ptr(),
                )
            };
            *views = std::ptr::NonNull::new(ptr).map(DraftViews);
        }
        let Some(views) = views.as_ref() else {
            return false;
        };
        // SAFETY: the guard keeps bindings live through synchronous completion.
        unsafe {
            oxe_mini_draft(
                self.model.session,
                views.0.as_ptr(),
                self.model.embedding,
                b.ids.as_ptr(),
                b.taps.as_ptr(),
                shape.as_ptr(),
                b.hidden.as_mut_ptr(),
                b.top.as_mut_ptr().cast(),
            )
        }
    }

    fn unbind(&mut self) {
        // SAFETY: synchronous queue is idle and the old mapping is still live.
        unsafe { oxe_mini_unbind(self.model.session) };
    }

    fn run(&mut self, mut b: model::engine::MiniBurst<'_>) -> Result<(), String> {
        let n = b.tokens.len();
        let m = &mut self.model;
        let ctx = m.context as usize;
        let bytes = 28 * 256 * 2 * (ctx + b.stride);
        let packed = !b.slots.is_empty();
        let mut end = 0;
        for slot in b.slots.iter() {
            if !(1..=32).contains(&slot.rows)
                || slot.rows > ctx.saturating_sub(slot.base)
                || slot.kv.len() != bytes
                || slot.rows > n - end
                || (0..slot.rows).any(|j| {
                    b.masks.get(end + j) != Some(&(u32::MAX >> (31 - j)))
                        || b.pos_ids.get(end + j) != Some(&((slot.base + j) as u32))
                })
            {
                return Err("invalid packed MiniCPM5 slot".into());
            }
            end += slot.rows;
        }
        if n == 0
            || (packed && end != n)
            || (!packed && (n > 32 || n > ctx.saturating_sub(b.base) || b.kv.len() != bytes))
            || !(ctx..=65536).contains(&b.stride)
            || b.top.as_ref().is_some_and(|t| t.len() != n)
            || b.logits.len() != n * 130560
            || b.hidden.len() != n * 2048
            || !b.taps.is_empty() && b.taps.len() != n * 10240
            || b.tokens.iter().any(|&id| id >= 130560)
            || b.pos_ids.len() != n
            || b.pos_ids.iter().any(|&p| p >= m.context)
            || b.masks.len() != n
            || !packed
                && b.masks
                    .iter()
                    .enumerate()
                    .any(|(i, &mask)| mask.leading_zeros() != 31 - i as u32)
        {
            return Err("invalid MiniCPM5 Metal burst".into());
        }
        // The relaxed matrix kernel changes rounding at M >= 6, and exact_copy
        // verification must keep all 16 routes unpruned.
        let relaxed = b.relaxed && !packed;
        m.matrix = u32::from(relaxed && !b.exact_copy && n <= 16);
        m.routed_k = if relaxed && !b.exact_copy && n <= 16 && matches!(b.routed_k, 8 | 10) {
            u32::from(b.routed_k)
        } else {
            16
        };
        m.ticks = 0;
        m.chain_out = std::ptr::null_mut();
        if let Some((ticks, stops, out)) = b.chain {
            if n != 1
                || packed
                || relaxed
                || !b.taps.is_empty()
                || b.top.is_none()
                || b.pos_ids[0] != b.base as u32
                || b.masks[0] != 1
                || !(1..=8).contains(&ticks)
                || ticks > ctx - b.base
                || stops.len() > 16
            {
                return Err("invalid MiniCPM5 chain".into());
            }
            m.ticks = ticks as u32;
            m.stops[0] = stops.len() as u32;
            m.stops[1..1 + stops.len()].copy_from_slice(stops);
            m.chain_out = out.as_mut_ptr();
        }
        m.stride = b.stride as u32;
        m.kv = b.kv.as_mut_ptr();
        let width = if self.batch || packed { 16 } else { 1 };
        let mut slot = 0;
        let mut offset = 0;
        for first in (0..n).step_by(width) {
            let rows = width.min(n - first);
            m.path.base = b.base as u32;
            m.path.first = first as u32;
            let mut spans = [MiniSpan::default(); 16];
            if packed {
                let mut left = rows;
                for span in &mut spans {
                    let sl = &mut b.slots[slot];
                    let take = left.min(sl.rows - offset);
                    *span = MiniSpan {
                        kv: sl.kv.as_mut_ptr(),
                        base: sl.base as u32,
                        first: offset as u32,
                        rows: take as u32,
                    };
                    offset += take;
                    if offset == sl.rows {
                        slot += 1;
                        offset = 0;
                    }
                    left -= take;
                    if left == 0 {
                        break;
                    }
                }
                m.kv = spans[0].kv;
                m.path.base = spans[0].base;
                m.path.first = spans[0].first;
                m.spans = spans.as_ptr();
            } else {
                m.spans = std::ptr::null();
            }
            m.path.context = m.context;
            m.path.stride = m.stride;
            m.path.masks[..rows].copy_from_slice(&b.masks[first..first + rows]);
            m.path.positions[..rows].copy_from_slice(&b.pos_ids[first..first + rows]);
            m.ids = b.tokens[first..].as_ptr();
            m.top = b
                .top
                .as_deref_mut()
                .map_or(std::ptr::null_mut(), |t| t[first..].as_mut_ptr());
            m.hidden = b.hidden[first * 2048..].as_mut_ptr();
            m.taps = if b.taps.is_empty() {
                std::ptr::null_mut()
            } else {
                b.taps[first * 10240..].as_mut_ptr()
            };
            // SAFETY: layout validated all weight spans. All lane and KV
            // ranges above remain borrowed through synchronous completion.
            if !unsafe {
                oxe_moe_probe(
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                    4,
                    self.scale,
                    std::ptr::null(),
                    b.logits[first * 130560..].as_mut_ptr(),
                    rows as u32,
                    std::ptr::null_mut(),
                    m,
                )
            } {
                return Err("MiniCPM5 Metal dispatch failed".into());
            }
        }
        Ok(())
    }
}

/// Check the contiguous narrow projections at every verification width.
#[cfg(feature = "mini-gemv")]
pub fn probe_linear(path: &Path) -> Result<(), String> {
    let model = model::load::open(path, 8, 512, &Default::default())?;
    let plan = &model.plan;
    if plan.desc.arch != "minicpm5_moe" || plan.layers.len() != 28 {
        return Err("expected MiniCPM5".into());
    }
    let Mixer::Attention {
        q,
        k,
        v,
        gate: Some(gate),
        out,
        ..
    } = plan.layers[0].mixer
    else {
        return Err("missing gated attention".into());
    };
    let Ffn::Dense(dense) = &plan.layers[0].ffn else {
        return Err("missing dense layer".into());
    };
    let Ffn::Moe(shared) = &plan.layers[1].ffn else {
        return Err("missing shared expert".into());
    };
    let arena = &model.ws.arena;
    let source = source(true);
    for (name, id, width, n) in [
        ("query", q, 2048, 4096),
        ("key", k, 2048, 256),
        ("value", v, 2048, 256),
        ("attention_gate", gate, 2048, 4096),
        ("attention_out", out, 4096, 2048),
        ("dense_gate", dense.gate, 2048, 8192),
        ("dense_up", dense.up, 2048, 8192),
        ("dense_down", dense.down, 8192, 2048),
        ("shared_gate", shared.gate_shexp, 2048, 512),
        ("shared_up", shared.up_shexp, 2048, 512),
        ("shared_down", shared.down_shexp, 512, 2048),
        ("head", plan.output, 2048, 130560),
    ] {
        let w = model.ws.get(id);
        let (ty, kind) = match w.layout {
            Layout::Packed(QType::Q4K) => (QType::Q4K, 4),
            Layout::Packed(QType::Q6K) => (QType::Q6K, 6),
            _ => return Err(format!("unsupported {name} layout")),
        };
        let offset = w
            .ptr
            .checked_sub(arena.base() as usize)
            .ok_or("unmapped projection")?;
        let bytes = ty.row_bytes(width) * n;
        if (w.k, w.rows, w.n_expert, w.bytes) != (width, n, 1, bytes)
            || offset % 4 != 0
            || offset > arena.len()
            || bytes > arena.len() - offset
        {
            return Err(format!("invalid {name} span"));
        }
        let x = activations(16 * width);
        let mut y = vec![0f32; 16 * n];
        // SAFETY: fixed dimensions fit u32, the checked packed tensor and
        // both full-width arrays remain live during this synchronous probe.
        if !unsafe {
            oxe_mini_linear_probe(
                source.as_ptr(),
                w.ptr as *const u8,
                bytes,
                kind,
                width as u32,
                n as u32,
                x.as_ptr(),
                y.as_mut_ptr(),
                false,
            )
        } || !y.iter().all(|v| v.is_finite())
        {
            return Err(format!("{name} execution or replay failed"));
        }
        let reference = projection(w, 0, &x[..width]);
        let cosine = cosine(&reference, &y[..n]);
        if !cosine.is_finite() || cosine < 0.98 {
            return Err(format!("{name} cosine {cosine}"));
        }
        println!("{name} {ty:?} widths=1..16 bitwise_match=true first_row_cosine={cosine}");
    }
    Ok(())
}

#[cfg(all(test, feature = "mini-gemv"))]
mod narrow_tests {
    #[test]
    #[ignore = "requires Apple GPU"]
    fn linear_bandwidth() {
        let source = source(true);
        let x = activations(16 * 2048);
        let mut y = vec![0.; 16 * 65536];
        for q in [4, 6, 6, 4] {
            let w = vec![0x33u8; 65536 * 8 * if q == 4 { 144 } else { 210 }];
            // SAFETY: complete 2048 by 65536 packed matrix, 16 input and
            // output rows. The synchronous probe retains no pointers.
            assert!(unsafe {
                oxe_mini_linear_probe(
                    source.as_ptr(),
                    w.as_ptr(),
                    w.len(),
                    q,
                    2048,
                    65536,
                    x.as_ptr(),
                    y.as_mut_ptr(),
                    false,
                )
            });
            assert!(y.iter().all(|v| v.is_finite()));
        }
    }

    use super::*;

    #[test]
    #[ignore = "requires a Metal device with a 16 GiB recommended working set"]
    fn draft_views_release_on_either_drop_and_partial_failure() {
        unsafe extern "C" {
            fn oxe_mini_allocated(session: *mut c_void) -> usize;
        }
        // All bindings use separate complete pages. No GPU work is needed
        // to check the owner contract or the partial construction rollback.
        let mut arena = vec![0u8; 256 << 20];
        let aligned = arena.as_mut_ptr().align_offset(16384);
        let mut free = &mut arena[aligned..];
        let mut alloc = |n| {
            let (span, tail) = std::mem::take(&mut free).split_at_mut(n);
            free = tail;
            span.as_mut_ptr()
        };
        let model = alloc(16384);
        let k = alloc(128 * 2560).cast();
        let v = alloc(128 * 2560).cast();
        let mut weights = std::array::from_fn::<_, 37, _>(|i| {
            let width = match i {
                0 => 10240,
                36 => 16384,
                _ => [4096, 256, 256, 4096, 8192, 8192, 8192][(i - 1) % 7],
            };
            alloc(width * 1152).cast_const()
        });
        let norm = [1f32; 2048];
        let norms = [norm.as_ptr(); 22];
        let shape = [1u32, 0, 128, 128];
        let angles = vec![0f32; 128 * 128];
        // SAFETY: all spans above outlive the session and its two leases.
        // The deliberately misaligned last span is rejected before use.
        unsafe {
            let session = oxe_mini_new(
                source(true).as_ptr(),
                model,
                16384,
                angles.as_ptr(),
                128,
                false,
                false,
            );
            assert!(!session.is_null());
            let before = oxe_mini_allocated(session);
            for model_first in [true, false, true, false] {
                let target = DraftLease::default();
                let draft = target.clone();
                let ptr = oxe_mini_bind_draft(
                    session,
                    weights.as_ptr(),
                    norms.as_ptr(),
                    k,
                    v,
                    shape.as_ptr(),
                );
                *draft.0.lock().unwrap() = Some(DraftViews(std::ptr::NonNull::new(ptr).unwrap()));
                assert!(oxe_mini_allocated(session) > before);
                let (first, last) = if model_first {
                    (draft, target)
                } else {
                    (target, draft)
                };
                drop(first);
                assert!(last.0.lock().unwrap().is_none());
                assert_eq!(oxe_mini_allocated(session), before);
            }
            weights[36] = weights[36].wrapping_add(1);
            assert!(oxe_mini_bind_draft(
                session,
                weights.as_ptr(),
                norms.as_ptr(),
                k,
                v,
                shape.as_ptr()
            )
            .is_null());
            assert_eq!(oxe_mini_allocated(session), before);
            oxe_mini_free(session);
        }
    }

    #[test]
    fn replay_rejects_one_ulp_and_nonfinite() {
        assert!(check_replay(0, &[1.], &[1.]).is_ok());
        assert!(check_replay(0, &[1.], &[1. + f32::EPSILON]).is_err());
        assert!(check_replay(0, &[f32::INFINITY], &[f32::INFINITY]).is_err());
    }

    #[test]
    #[ignore = "requires an Apple Silicon GPU"]
    fn draft_top64_ties_and_stripes() {
        unsafe extern "C" {
            fn oxe_mini_top_probe(source: *const u8, input: *const f32, top: *mut u32) -> bool;
        }
        for stride in [0, 1, 32, 256, 512, 997] {
            let mut input = vec![-12.0f32; 16384];
            for i in 0..64 {
                input[(i * stride + 255) % 16384] = (i / 3) as f32;
            }
            let mut sorted: Vec<_> = (0..16384usize).collect();
            sorted.sort_by(|&a, &b| input[b].total_cmp(&input[a]));
            let mut output = [[0u32; 2]; 64];
            // SAFETY: the synchronous probe reads 16384 scores and writes 64 pairs.
            assert!(unsafe {
                oxe_mini_top_probe(
                    source(true).as_ptr(),
                    input.as_ptr(),
                    output.as_mut_ptr().cast(),
                )
            });
            for ([index, bits], expected) in output.into_iter().zip(sorted) {
                assert_eq!(index as usize, expected);
                assert_eq!(bits, input[expected].to_bits());
            }
        }
    }

    #[test]
    #[ignore = "requires a Metal device with a 16 GiB recommended working set"]
    fn draft_wide_matches_two_register_tiles() {
        // Distinct channels and lanes expose a transposition or plane offset error.
        let mut weights = vec![0u8; 2 * 8 * 1152];
        for (i, byte) in weights.iter_mut().enumerate() {
            *byte = (i * 131 + i / 103) as u8;
        }
        for block in weights.as_chunks_mut::<1152>().0 {
            for (i, scale) in block[..32].as_chunks_mut::<2>().0.iter_mut().enumerate() {
                scale.copy_from_slice(&(0x1800u16 + i as u16).to_le_bytes());
            }
        }
        let input: Vec<_> = (0..16 * 512)
            .map(|i| ((i * 43 % 191) as f32 - 95.) / 95.)
            .collect();
        let mut output = [0f32; 16 * 64];
        // SAFETY: the synchronous probe consumes a packed Q4_K 64x512
        // matrix and 16 input rows, and writes at most 16 rows of 64 floats.
        assert!(unsafe {
            oxe_mini_linear_probe(
                source(true).as_ptr(),
                weights.as_ptr(),
                weights.len(),
                4,
                512,
                64,
                input.as_ptr(),
                output.as_mut_ptr(),
                true,
            )
        });
        assert!(output.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[ignore = "requires a Metal device with a 16 GiB recommended working set"]
    fn packed_stripes_and_panels() {
        // Two K blocks, eight output channels. Unit codes and integral
        // activations give an exactly representable independent oracle.
        let x: Vec<_> = (1..=16)
            .flat_map(|t| std::iter::repeat_n(t as f32, 512))
            .collect();
        for (q, block) in [(4, 1152), (6, 1680)] {
            let mut w = vec![0u8; 2 * block];
            for b in w.chunks_exact_mut(block) {
                for r in 0..8 {
                    b[2 * r..2 * r + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
                }
                if q == 4 {
                    for group in b[32..128].as_chunks_mut::<12>().0 {
                        group[..4].copy_from_slice(&[1, 2, 3, 4]);
                        group[8..].copy_from_slice(&[5, 6, 7, 8]);
                    }
                    b[128..].fill(0x11);
                } else {
                    for group in b[16..144].as_chunks_mut::<8>().0 {
                        group.copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
                    }
                    b[144..1168].fill(0x11);
                    b[1168..].fill(0xaa);
                }
            }
            let mut y = [0f32; 16 * 8];
            // SAFETY: the packed 8x512 matrix and both 16-row arrays have
            // the exact sizes required by the synchronous projection probe.
            assert!(unsafe {
                oxe_mini_linear_probe(
                    source(true).as_ptr(),
                    w.as_ptr(),
                    w.len(),
                    q,
                    512,
                    8,
                    x.as_ptr(),
                    y.as_mut_ptr(),
                    false,
                )
            });
            for (i, &v) in y.iter().enumerate() {
                assert_eq!(v, (512 * (i / 8 + 1) * (i % 8 + 1)) as f32);
            }
        }
    }
}

/// Explicit projection using a verified, page-padded OXF-3 mapping.
#[cfg(target_arch = "aarch64")]
pub fn oxf3_q4k(
    mapping: &[u8],
    file_len: usize,
    digest: [u8; 32],
    x: &[f32],
) -> Result<Vec<f32>, String> {
    oxw::metal::project(
        mapping,
        file_len,
        digest,
        oxw::oxf3::Layout::GpuVec4Aligned,
        x,
    )
    .map_err(|e| e.to_string())
}
