//! Apple Silicon resident prompt graphs and opt-in decode experiments.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use kernels_sys::QType;
use model::{
    engine::{Engine, EngineConfig, EngineOptions},
    load::Loaded,
    plan::{Ffn, Mixer},
    weights::Layout,
};
use sha2::{Digest, Sha256};
use std::{
    ffi::c_void,
    path::Path,
    ptr::NonNull,
    time::{Duration, Instant},
};

pub mod moe;
pub use model::mlx::nax_direct;

const VOCAB: usize = 166144;
const FEATURES: usize = 5 * 3072;
const TAPS: usize = 44 * 3072;
const SOURCE: &str = concat!(
    "#ifndef MINI_GRAPH\n#define EXPAND_KV 1\n#endif\n",
    include_str!("graph.metal"),
    include_str!("winner.metal"),
    "\n#define RESIDENT_PANEL 1\n",
    include_str!("../../kernels-sys/csrc/apple_matrix.metal"),
    include_str!("verify.metal"),
    include_str!("../../kernels-sys/csrc/apple_exact.metal"),
    "\0"
);

#[repr(C)]
struct Tensor {
    offset: usize,
    bytes: usize,
    q: u32,
    k: u32,
    n: u32,
}

/// Sample process-wide Metal allocations between completed commands.
pub fn allocated_bytes() -> usize {
    unsafe extern "C" {
        fn oxe_mlx_allocated_bytes() -> usize;
    }
    // SAFETY: the existing read-only device counter takes no arguments.
    unsafe { oxe_mlx_allocated_bytes() }
}

/// Sustained GPU copy traffic (source plus destination) in decimal GB/s.
pub fn copy_bandwidth_gb_s() -> Option<f64> {
    // SAFETY: No caller-owned memory crosses the FFI boundary. The probe
    // waits for completion and releases all resources before returning.
    let rate = unsafe { oxe_metal_copy_gb_s() };
    (rate.is_finite() && rate > 0.).then_some(rate)
}

unsafe extern "C" {
    fn oxe_metal_copy_gb_s() -> f64;
    fn oxe_graph_prepare(source: *const u8);
    fn oxe_graph_open(
        source: *const u8,
        weights: *const Tensor,
        angles: *const f32,
        mapping: *mut u8,
        length: usize,
        capacity: u32,
        kv: *mut u8,
        kv_bytes: usize,
    ) -> *mut c_void;
    fn oxe_graph_seed(graph: *mut c_void, layer: u32, n: u32, k: *const u8, v: *const u8);
    fn oxe_graph_kv(graph: *mut c_void) -> *const u8;
    fn oxe_graph_taps(graph: *mut c_void) -> *const f32;
    fn oxe_graph_drop(graph: *mut c_void);
    fn oxe_graph_run(
        graph: *mut c_void,
        tokens: *const u32,
        rows: u32,
        prefix: u32,
        ids: *mut u32,
        audit: *mut f32,
        features: *mut f32,
        ctx: *mut c_void,
        prepare: Option<unsafe extern "C" fn(*mut c_void)>,
        matrix_verify: bool,
        integer_prefill: bool,
    ) -> bool;
}

// Only committed history enters the index. Look up all eight possible
// prefix lengths between submission and completion. A continuation can
// replace a neural draft only when its anchor is the verified winner.
#[derive(Default)]
struct Lookahead {
    history: model::dflash::SuffixAutomaton,
    input: [u32; 8],
    continuations: [Vec<u32>; 8],
}

unsafe extern "C" fn prepare(ctx: *mut c_void) {
    // SAFETY: run_with_lookahead lends one exclusive Lookahead for this
    // synchronous callback on the submitting thread.
    let state = unsafe { &mut *ctx.cast::<Lookahead>() };
    for (i, out) in state.continuations.iter_mut().enumerate() {
        state
            .history
            .try_draft_slice_with_match_len(&state.input[..=i], 8, 8, 8, out);
    }
}

struct Graph<'a> {
    _owner: &'a model::weights::WeightStore,
    _kv: Option<&'a mut [u8]>,
    handle: NonNull<c_void>,
    valid: usize,
    capacity: usize,
    matrix_verify: bool,
    integer_prefill: bool,
    bytes: usize,
}

impl Drop for Graph<'_> {
    fn drop(&mut self) {
        // SAFETY: unique owner, synchronous submissions.
        unsafe { oxe_graph_drop(self.handle.as_ptr()) }
    }
}

impl<'a> Graph<'a> {
    // Private: only accept a freshly opened, unmodified weight store.
    fn open(model: &'a Loaded, bf16: bool, capacity: usize) -> Result<Self, String> {
        Self::open_parts(&model.plan, &model.ws, bf16, capacity, None)
    }

    fn open_parts(
        p: &model::plan::Plan,
        ws: &'a model::weights::WeightStore,
        bf16: bool,
        capacity: usize,
        mut kv: Option<&'a mut [u8]>,
    ) -> Result<Self, String> {
        if !(512..=4096).contains(&capacity) || !capacity.is_multiple_of(64) {
            return Err("invalid Metal graph capacity".into());
        }
        let d = &p.desc;
        if d.arch != "nanbeige"
            || d.n_blocks != 22
            || d.num_loops != 2
            || p.layers.len() != 44
            || d.n_head != 48
            || d.n_head_kv != 8
            || d.head_dim != 128
            || d.n_rot != 128
            || d.rope_neox
            || d.is_imrope
            || d.skip_loop_final_norm
            || d.rope_freq_base != 120000000.
            || d.rms_eps != 1e-5
            || d.n_embd != 3072
            || d.n_vocab != VOCAB
            || d.ff_dense != 10752
        {
            return Err("expected Nanbeige 4.3 3B geometry".into());
        }
        let source = if bf16 {
            format!("#define PANEL_BF16 1\n{SOURCE}")
        } else {
            SOURCE.to_owned()
        };
        let arena = &ws.arena;
        let mut weights = Vec::with_capacity(201);
        let mut load = |id, k: usize, n: usize, raw: bool| -> Result<(), String> {
            let w = ws.get(id);
            let (q, bytes) = match w.layout {
                Layout::F32 if n == 1 && !raw => (0, 4 * k),
                Layout::Raw(QType::Q8_0) if raw => (8, QType::Q8_0.row_bytes(k) * n),
                Layout::Packed(ty @ (QType::Q6K | QType::Q8_0)) if !raw && n != 1 => {
                    (if ty == QType::Q6K { 6 } else { 8 }, ty.row_bytes(k) * n)
                }
                _ => return Err(format!("unsupported layout for tensor {id}")),
            };
            if (w.k, w.rows, w.n_expert, w.bytes) != (k, n, 1, bytes) {
                return Err(format!("bad tensor extent {id}"));
            }
            weights.push(Tensor {
                offset: w
                    .ptr
                    .checked_sub(arena.base() as usize)
                    .ok_or("weight outside mapped cache")?,
                bytes,
                q,
                k: k as u32,
                n: n as u32,
            });
            Ok(())
        };
        load(p.embd, 3072, VOCAB, true)?;
        load(p.out_norm, 3072, 1, false)?;
        load(p.output, 3072, VOCAB, false)?;
        for layer in &p.layers[..22] {
            let Mixer::Attention {
                q,
                k,
                v,
                out,
                gate: None,
                q_norm: None,
                k_norm: None,
            } = layer.mixer
            else {
                return Err("unexpected mixer".into());
            };
            let Ffn::Dense(f) = &layer.ffn else {
                return Err("unexpected experts".into());
            };
            load(layer.attn_norm, 3072, 1, false)?;
            load(q, 3072, 6144, false)?;
            load(k, 3072, 1024, false)?;
            load(v, 3072, 1024, false)?;
            load(out, 6144, 3072, false)?;
            load(layer.post_norm, 3072, 1, false)?;
            load(f.gate, 3072, 10752, false)?;
            load(f.up, 3072, 10752, false)?;
            load(f.down, 10752, 3072, false)?;
        }
        assert_eq!(weights.len(), 201);
        let bytes = weights[3..].iter().map(|t| t.bytes).sum::<usize>() * 2
            + weights[1].bytes * 2
            + weights[2].bytes;
        // Compute shared RoPE coefficients once, using the engine's exact
        // frequency recurrence. The rotations themselves execute on GPU.
        let mut angles = vec![0.; capacity * 128];
        for (pos, row) in angles.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            // SAFETY: four sections, 128 rotary dimensions and 128 outputs.
            unsafe {
                kernels_sys::ffi::oxe_mrope_cache_init(
                    pos as i64,
                    [64, 0, 0, 0].as_ptr(),
                    0,
                    128,
                    128,
                    120000000.,
                    1.,
                    0.,
                    d.rope_attn_factor,
                    32.,
                    1.,
                    524288,
                    0,
                    row.as_mut_ptr(),
                );
            }
        }
        let kv_bytes = kv.as_deref().map_or(0, |v| v.len());
        // SAFETY: 201 complete validated tensors in the live weight arena.
        // The owner outlives all submitted work and the Metal arena view.
        let handle = NonNull::new(unsafe {
            oxe_graph_open(
                source.as_ptr(),
                weights.as_ptr(),
                angles.as_ptr(),
                arena.base(),
                arena.len(),
                capacity as u32,
                kv.as_deref_mut()
                    .map_or(std::ptr::null_mut(), |v| v.as_mut_ptr()),
                kv_bytes,
            )
        })
        .ok_or("Metal graph initialization failed")?;
        Ok(Self {
            _owner: ws,
            _kv: kv,
            handle,
            valid: 0,
            capacity,
            matrix_verify: false,
            integer_prefill: false,
            bytes,
        })
    }

    fn seed(&mut self, cpu: &Engine) -> Result<(), String> {
        let n = cpu.pos();
        if n > self.capacity || cpu.kv_type() != model::engine::KvType::KV8 {
            return Err("expected Q8 KV within graph capacity".into());
        }
        self.valid = 0;
        for l in 0..44 {
            let (k, v) = cpu.kv_layer_bytes(l);
            if k.len() != n * 8 * 136 || k.len() != v.len() {
                return Err("invalid KV plane".into());
            }
            // SAFETY: complete host planes, in-range layer and prefix.
            // The exclusive graph has no commands in flight.
            unsafe {
                oxe_graph_seed(
                    self.handle.as_ptr(),
                    l as u32,
                    n as u32,
                    k.as_ptr(),
                    v.as_ptr(),
                )
            }
        }
        self.valid = n;
        Ok(())
    }

    fn audit_kv(&self, cpu: &Engine) -> Result<usize, String> {
        let n = cpu.pos();
        if n != self.valid || n == 0 || cpu.kv_type() != model::engine::KvType::KV8 {
            return Err("expected equal Q8 prefixes".into());
        }
        let stride = self.capacity * 136;
        let plane = 44 * 8 * stride;
        // SAFETY: setup allocated both planes in shared storage at this
        // bounded capacity. No command is in flight during the comparison.
        let kv =
            unsafe { std::slice::from_raw_parts(oxe_graph_kv(self.handle.as_ptr()), 2 * plane) };
        let mut unequal = 0;
        for layer in 0..44 {
            let (k, v) = cpu.kv_layer_bytes(layer);
            for (name, offset, data) in [("K", 0, k), ("V", plane, v)] {
                if data.len() != n * 8 * 136 {
                    return Err("invalid CPU plane".into());
                }
                for (head, expected) in data.chunks_exact(n * 136).enumerate() {
                    let start = offset + (layer * 8 + head) * stride;
                    let actual = &kv[start..start + expected.len()];
                    if actual != expected {
                        if unequal == 0 {
                            let byte = actual
                                .iter()
                                .zip(expected)
                                .position(|(a, b)| a != b)
                                .unwrap();
                            println!("first KV difference {name} layer={layer} head={head} token={} byte={}", byte / 136, byte % 136);
                        }
                        unequal += 1;
                    }
                }
            }
        }
        Ok(unequal)
    }

    /// Borrow the completed prompt's five tap planes until the next submission.
    fn prefill(
        &mut self,
        tokens: &[u32],
        audit: Option<&mut [f32]>,
    ) -> Result<(u32, &[f32]), String> {
        if tokens.len() <= 8 {
            return Err("expected a prompt submission".into());
        }
        let anchor = self.run(0, tokens, audit, None)?[0];
        // SAFETY: run checked the token count against capacity and waited for
        // all five writes into the graph-owned shared buffer. The borrow of
        // self prevents another submission or drop while the slice is live.
        let taps = unsafe {
            std::slice::from_raw_parts(
                oxe_graph_taps(self.handle.as_ptr()),
                tokens.len() * FEATURES,
            )
        };
        Ok((anchor, taps))
    }

    fn run(
        &mut self,
        prefix: usize,
        tokens: &[u32],
        audit: Option<&mut [f32]>,
        features: Option<&mut [f32]>,
    ) -> Result<Vec<u32>, String> {
        self.run_with_lookahead(prefix, tokens, audit, features, None)
    }

    fn run_with_lookahead(
        &mut self,
        prefix: usize,
        tokens: &[u32],
        audit: Option<&mut [f32]>,
        features: Option<&mut [f32]>,
        lookahead: Option<&mut Lookahead>,
    ) -> Result<Vec<u32>, String> {
        let rows = tokens.len();
        let ctx = lookahead.map_or(std::ptr::null_mut(), |v| {
            std::ptr::from_mut(v).cast::<c_void>()
        });
        if !matches!(rows, 1 | 4 | 8..=4096)
            || features
                .as_ref()
                .is_some_and(|v| rows > 8 || v.len() != rows * FEATURES)
            || prefix > self.valid
            || prefix + rows > self.capacity
            || tokens.iter().any(|&t| t as usize >= VOCAB)
            || audit.as_ref().is_some_and(|a| {
                a.len()
                    != if rows > 8 {
                        VOCAB
                    } else {
                        rows * (VOCAB + TAPS)
                    }
            })
        {
            return Err("invalid graph request".into());
        }
        let mut ids = vec![0; if rows > 8 { 1 } else { rows }];
        // Rewind before encoding. A failed command can have partially written
        // an arbitrary subset of KV slabs beyond the accepted prefix.
        self.valid = prefix;
        // SAFETY: all spans checked above. No pointer survives completion.
        let ok = unsafe {
            oxe_graph_run(
                self.handle.as_ptr(),
                tokens.as_ptr(),
                rows as u32,
                prefix as u32,
                ids.as_mut_ptr(),
                audit.map_or(std::ptr::null_mut(), |a| a.as_mut_ptr()),
                features.map_or(std::ptr::null_mut(), |a| a.as_mut_ptr()),
                ctx,
                (!ctx.is_null()).then_some(prepare),
                self.matrix_verify,
                self.integer_prefill,
            )
        };
        if !ok || ids.iter().any(|&t| t as usize >= VOCAB) {
            return Err("Metal graph execution failed".into());
        }
        self.valid += rows;
        Ok(ids)
    }
}

/// Compare the full graph to strict teacher-forced decode, then measure
/// warmed one-, four- and eight-row submissions with only GPU argmax readback.
pub fn qualify(path: &Path) -> Result<(), String> {
    let cpus = [7, 6, 5, 4, 3, 2, 1, 0];
    let model = model::load::open(path, cpus.len(), 512, &Default::default())?;
    let mut graph = Graph::open(&model, false, 512)?;
    let pool = sched::Pool::new(&cpus, Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let mut engine = Engine::with_options(
        &model.plan,
        &model.ws,
        EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        },
        EngineOptions::default(),
    )?;
    engine.set_hidden_tap(&(0..44).collect::<Vec<_>>());
    let tokens: Vec<u32> = (1024..1088).collect();
    let mut batch = vec![0.; 8 * (VOCAB + TAPS)];
    let mut four = vec![0.; 4 * (VOCAB + TAPS)];
    let mut one = vec![0.; VOCAB + TAPS];
    let mut first_layer = None;
    let mut max_abs = 0f32;
    let mut unequal = 0;
    let mut hits = 0;
    let mut reference = Sha256::new();
    let mut gpu = Sha256::new();
    for (group, chunk) in tokens.as_chunks::<8>().0.iter().enumerate() {
        let ids = graph.run(group * 8, chunk, Some(&mut batch), None)?;
        for (half, input) in chunk.as_chunks::<4>().0.iter().enumerate() {
            let offset = half * 4;
            let partial = graph.run(group * 8 + offset, input, Some(&mut four), None)?;
            let start = offset * VOCAB;
            let taps = 8 * VOCAB + offset * TAPS;
            let expected = batch[start..start + 4 * VOCAB]
                .iter()
                .chain(&batch[taps..taps + 4 * TAPS]);
            if partial != ids[offset..offset + 4]
                || four
                    .iter()
                    .zip(expected)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(format!("four-row divergence at {}", group * 8 + offset));
            }
        }
        for (i, &token) in chunk.iter().enumerate() {
            let pos = group * 8 + i;
            let top = engine.step(&pool, token);
            hits += usize::from(top == ids[i]);
            let serial = graph.run(pos, &[token], Some(&mut one), None)?;
            let serial_taps = &one[VOCAB..];
            let batch_start = 8 * VOCAB + i * TAPS;
            if !serial_taps
                .iter()
                .zip(&batch[batch_start..])
                .all(|(&a, &b)| a.is_finite() && a.to_bits() == b.to_bits())
            {
                return Err(format!(
                    "serial and batched hidden states diverged at {pos}"
                ));
            }
            if first_layer.is_none() {
                first_layer = engine
                    .tapped_lane(0)
                    .iter()
                    .zip(serial_taps)
                    .position(|(a, b)| a.to_bits() != b.to_bits())
                    .map(|idx| (pos, idx / 3072));
            }
            if serial[0] != ids[i] {
                return Err("serial and batched argmax disagree".into());
            }
            for ((&x, &y), &z) in engine.logits().iter().zip(&one).zip(&batch[i * VOCAB..]) {
                if !x.is_finite() || !y.is_finite() || y.to_bits() != z.to_bits() {
                    return Err(format!(
                        "invalid or divergent GPU logit at row {pos}: {x} {y} {z}"
                    ));
                }
                unequal += usize::from(x.to_bits() != y.to_bits());
                reference.update(x.to_le_bytes());
                gpu.update(y.to_le_bytes());
                max_abs = max_abs.max((x - y).abs());
            }
        }
        println!("n={} top1={hits} max_abs={max_abs} unequal={unequal} first divergence={first_layer:?} CPU={:x} GPU={:x}",(group+1)*8,reference.clone().finalize(),gpu.clone().finalize());
    }
    if first_layer.is_some() || unequal != 0 || hits != tokens.len() {
        return Err("graph failed CPU parity".into());
    }
    for rows in [1, 4, 8] {
        let now = Instant::now();
        for i in 0..16 {
            graph.run(8 + i * rows, &tokens[..rows], None, None)?;
        }
        let seconds = now.elapsed().as_secs_f64() / 16.;
        println!(
            "rows={rows} ms={:.3} rows/s={:.2} logical weight GB/s={:.2}",
            seconds * 1e3,
            rows as f64 / seconds,
            graph.bytes as f64 / seconds / 1e9
        );
    }
    Ok(())
}

#[derive(Default)]
struct Quality {
    max_abs: f32,
    kl: f64,
    cosine: f64,
}

impl Quality {
    fn observe(&mut self, cpu: &[f32], gpu: &[f32]) -> Result<(), String> {
        assert_eq!(cpu.len(), gpu.len());
        let peak = |v: &[f32]| v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let (a, b) = (peak(cpu), peak(gpu));
        let (mut xx, mut yy, mut xy, mut p, mut q, mut diff) = (0., 0., 0., 0., 0., 0.);
        for (&x, &y) in cpu.iter().zip(gpu) {
            if !x.is_finite() || !y.is_finite() {
                return Err("nonfinite comparison".into());
            }
            self.max_abs = self.max_abs.max((x - y).abs());
            let (x, y) = (x as f64, y as f64);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            let weight = (x - a).exp();
            p += weight;
            q += (y - b).exp();
            diff += weight * ((x - a) - (y - b));
        }
        if xx == 0. || yy == 0. {
            return Err("undefined cosine".into());
        }
        self.kl += diff / p + (q / p).ln();
        self.cosine += xy / (xx * yy).sqrt();
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Integer,
    CpuPrefill,
    Overlap,
    Resident320,
    Fp16Prefill,
    Fp16,
    Bf16,
}

/// Run an isolated greedy DFlash2 comparison. Each target command handles
/// the anchor plus seven guesses. Only a contiguous verified prefix may
/// enter draft history. Unaccepted KV is overwritten on the next command.
pub fn speculative(path: &Path, draft: &Path, mode: Mode) -> Result<(), String> {
    speculative_prompt(path, draft, mode, None)
}

/// Optional pre-rendered input IDs from the server's apply-template route.
/// Reserve room for the last eight-row speculative submission, including
/// the unaccepted suffix. Keep the original 406-token probe unchanged.
pub fn speculative_prompt(
    path: &Path,
    draft: &Path,
    mode: Mode,
    input: Option<&[u32]>,
) -> Result<(), String> {
    use model::dflash::{embed_token_from_weights, DFlash2Model, ExternalLmHead};
    let replay = mode == Mode::Resident320;
    let count = if replay { 320 } else { 64 };
    let mut capacity = prompt_capacity(input)?;
    if replay {
        let rows = input.map_or(406, <[u32]>::len);
        capacity = (rows + count + 7).next_multiple_of(64);
        if capacity > 4096 || std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1") {
            return Err(
                "resident replay requires room for 327 rows and a separate CPU audit".into(),
            );
        }
    }
    let cpus = [7, 6, 5, 4, 3, 2, 1, 0];
    let pool = sched::Pool::new(&cpus, Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let model = model::load::open(path, 8, capacity, &Default::default())?;
    let mut graph = Graph::open(&model, mode == Mode::Bf16, capacity)?;
    let gpu_prefill = matches!(
        mode,
        Mode::Resident320 | Mode::Integer | Mode::Fp16Prefill | Mode::Fp16 | Mode::Bf16
    );
    let overlap = replay || mode == Mode::Overlap;
    graph.integer_prefill = mode == Mode::Integer;
    graph.matrix_verify = matches!(mode, Mode::Fp16 | Mode::Bf16);
    let embed = |tok, out: &mut [f32]| embed_token_from_weights(&model.plan, &model.ws, tok, out);
    let mut neural =
        DFlash2Model::load_with_ctx(draft, path, 44, 3072, VOCAB, Some(capacity), 8, true, embed)?;
    if neural.cfg.tap_layers != [1, 10, 22, 32, 40] || neural.cfg.max_draft_tokens() != 7 {
        return Err("expected canonical Nanbeige DFlash2 layers and depth".into());
    }
    let w = model.ws.get(model.plan.output);
    let head = ExternalLmHead {
        ty: w.qtype(),
        ptr: w.ptr as *const u8,
        k: w.k,
        rows: w.rows,
    };
    let prompt = if let Some(ids) = input {
        ids.to_vec()
    } else {
        let mut text = String::new();
        for i in 0..14 {
            text.push_str(&format!(
                "pub fn offset_{i}(x: i32) -> i32 {{\n    x + {i}\n}}\n\n"
            ));
        }
        text.push_str("pub fn offset_14(x: i32) -> i32 {\n");
        let tokenizer = tokenizer::Tokenizer::from_gguf(path).map_err(|e| e.to_string())?;
        let prompt = tokenizer.encode(&text, true, true);
        if prompt.len() != 406 {
            return Err(format!("expected 406 input IDs, got {}", prompt.len()));
        }
        prompt
    };
    let mut embedding = vec![0.; 3072];
    let mut result = Vec::with_capacity(count + 1);
    let mut cpu = Engine::with_options(
        &model.plan,
        &model.ws,
        EngineConfig {
            n_ctx: capacity,
            logits: true,
            trace: false,
            profile: false,
        },
        EngineOptions {
            verify_lanes: 8,
            ..Default::default()
        },
    )?;
    cpu.set_hidden_tap(&neural.cfg.tap_layers);
    let mut pos = prompt.len();
    let mut anchor;
    let mut audit = (std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1"))
        .then(|| vec![0.; 8 * (VOCAB + TAPS)]);
    let mut logits = Sha256::new();
    let mut reference = Sha256::new();
    let mut unequal = 0usize;
    let mut top1 = 0;
    let mut quality = Quality::default();
    let mut first = None;
    if audit.is_some() && gpu_prefill {
        cpu.prefill(&pool, &prompt, capacity)
            .ok_or("audit prefill failed")?;
    }
    let now = Instant::now();
    if !gpu_prefill {
        anchor = cpu
            .prefill(&pool, &prompt, capacity)
            .ok_or("prefill failed")?;
        graph.seed(&cpu)?;
        neural.push_target_features(&pool, cpu.tapped_prefill(), 0, prompt.len());
        if audit.is_some() {
            quality.observe(cpu.logits(), cpu.logits())?;
            for v in cpu.logits() {
                logits.update(v.to_le_bytes());
            }
        }
    } else {
        let buf = audit.as_mut().map(|v| &mut v[..VOCAB]);
        let (winner, taps) = graph.prefill(&prompt, buf)?;
        anchor = winner;
        if let Some(buf) = &audit {
            quality.observe(cpu.logits(), &buf[..VOCAB])?;
            for v in &buf[..VOCAB] {
                logits.update(v.to_le_bytes());
            }
        }
        neural.push_target_features(&pool, taps, 0, prompt.len());
    }
    neural.observe_tokens(&prompt);
    let mut features = vec![0.; 8 * FEATURES];
    if audit.is_some() {
        top1 += usize::from(
            cpu.logits()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                == Some(anchor as usize),
        );
        for v in cpu.logits() {
            reference.update(v.to_le_bytes());
        }
        cpu.set_hidden_tap(&(0..44).collect::<Vec<_>>());
    }
    neural.observe_tokens(&[anchor]);
    let pp = now.elapsed();
    let mut kv_mismatches = 0;
    if audit.is_some() && gpu_prefill {
        kv_mismatches = graph.audit_kv(&cpu)?;
        println!(
            "prompt logits SHA256={:x} CPU={:x} unequal KV heads={kv_mismatches}/704",
            logits.clone().finalize(),
            reference.clone().finalize()
        );
    }
    let now = Instant::now();
    let mut rounds = 0;
    let mut warm_bytes = None;
    let mut lookahead = Lookahead::default();
    if overlap {
        lookahead.history.extend_slice(&prompt);
    }
    let mut prepared: Option<usize> = None;
    let mut copies = 0;
    result.push(anchor);
    while result.len() <= count {
        let mut input = [anchor; 8];
        if let Some(index) = prepared {
            let guess = &lookahead.continuations[index];
            input[1..].copy_from_slice(&guess[1..]);
            copies += 1;
        } else {
            embed(anchor, &mut embedding)?;
            let draft = neural.draft_block(&pool, anchor, &embedding, pos, 7, Some(head));
            if draft.len != 7 {
                return Err("incomplete draft".into());
            }
            input[1..].copy_from_slice(&draft.tokens[..7]);
        }
        lookahead.input = input;
        let ids = graph.run_with_lookahead(
            pos,
            &input,
            audit.as_deref_mut(),
            Some(&mut features),
            overlap.then_some(&mut lookahead),
        )?;
        let accepted = ids
            .iter()
            .zip(&input[1..])
            .take_while(|(a, b)| a == b)
            .count();
        let advance = (1 + accepted).min(count + 1 - result.len());
        result.extend_from_slice(&ids[..advance]);
        neural.queue_target_features(&features[..advance * FEATURES], pos, advance);
        neural.observe_tokens(&ids[..advance]);
        if let Some(buf) = &audit {
            for i in 0..advance {
                let gold = cpu.step(&pool, input[i]);
                top1 += usize::from(gold == ids[i]);
                if first.is_none() {
                    first = cpu
                        .tapped_lane(0)
                        .iter()
                        .zip(&buf[8 * VOCAB + i * TAPS..])
                        .position(|(a, b)| a.to_bits() != b.to_bits())
                        .map(|idx| (pos + i, idx / 3072));
                }
                quality.observe(cpu.logits(), &buf[i * VOCAB..(i + 1) * VOCAB])?;
                for (a, b) in cpu.logits().iter().zip(&buf[i * VOCAB..]) {
                    if !a.is_finite() || !b.is_finite() {
                        return Err("nonfinite comparison".into());
                    }
                    reference.update(a.to_le_bytes());
                    logits.update(b.to_le_bytes());
                    unequal += usize::from(a.to_bits() != b.to_bits());
                }
            }
        }
        pos += advance;
        graph.valid = pos;
        anchor = ids[advance - 1];
        if overlap {
            lookahead.history.extend_slice(&input[..advance]);
        }
        let guess = &lookahead.continuations[advance - 1];
        prepared = (guess.len() == 8 && guess[0] == anchor).then_some(advance - 1);
        rounds += 1;
        if replay && rounds == 1 {
            warm_bytes = Some(allocated_bytes());
        }
    }
    let tg = now.elapsed();
    if replay {
        let growth = allocated_bytes() as i64 - warm_bytes.unwrap() as i64;
        println!("resident verify growth={growth}");
        // Rebuild the prompt in the same allocation. A stale rejected
        // suffix must never affect an earlier causal row.
        let mut plain = graph.prefill(&prompt, None)?.0;
        if plain != result[0] {
            return Err("resident replay prefill mismatch".into());
        }
        let start = Instant::now();
        for (i, &expected) in result[1..].iter().enumerate() {
            plain = graph.run(prompt.len() + i, &[plain], None, None)?[0];
            if plain != expected {
                return Err(format!("resident replay mismatch at token {i}"));
            }
        }
        println!(
            "resident parity={count}/{count} plain={:.2}",
            count as f64 / start.elapsed().as_secs_f64()
        );
    }
    let mut hash = Sha256::new();
    for id in &result {
        hash.update(id.to_le_bytes());
    }
    println!(
        "PP{}={:.2} TG{count}={:.2} rounds={rounds} suffix_copies={copies} {} IDs SHA256={:x}",
        prompt.len(),
        prompt.len() as f64 / pp.as_secs_f64(),
        count as f64 / tg.as_secs_f64(),
        result.len(),
        hash.finalize()
    );

    if audit.is_some() {
        let actual = logits.finalize();
        let expected = reference.finalize();
        println!("65 logits SHA256={actual:x} CPU={expected:x} top1={top1} first={first:?} decode unequal={unequal} max_abs={} mean_KL={} mean_cosine={}", quality.max_abs,quality.kl/65.,quality.cosine/65.);
        if kv_mismatches != 0 || actual != expected || first.is_some() || top1 != 65 {
            return Err("trajectory failed CPU parity".into());
        }
    }
    Ok(())
}

fn prompt_capacity(input: Option<&[u32]>) -> Result<usize, String> {
    match input {
        None => Ok(512),
        Some(ids)
            if (9..=4025).contains(&ids.len()) && ids.iter().all(|&id| (id as usize) < VOCAB) =>
        {
            Ok((ids.len() + 71).next_multiple_of(64).max(512))
        }
        _ => Err("expected 9 to 4025 valid Nanbeige token IDs".into()),
    }
}

#[test]
fn capacity_reserves_verify_tail() {
    assert_eq!(prompt_capacity(None), Ok(512));
    assert_eq!(prompt_capacity(Some(&[0; 441])), Ok(512));
    assert_eq!(prompt_capacity(Some(&[0; 442])), Ok(576));
    assert_eq!(prompt_capacity(Some(&[0; 4025])), Ok(4096));
    assert!(prompt_capacity(Some(&[0; 4026])).is_err());
    assert!(prompt_capacity(Some(&[0; 8])).is_err());
    assert!(prompt_capacity(Some(&[VOCAB as u32; 9])).is_err());
}

/// Compile the fixed cold-prompt program before processing requests.
pub fn prepare_nanbeige() {
    nax_direct::runtime::router();
    // SAFETY: SOURCE is a static NUL-terminated string. The call only
    // initializes process-owned pipelines and retains no engine data.
    unsafe { oxe_graph_prepare(SOURCE.as_ptr()) }
}

/// Cold prompts on supported MiniCPM5 and Nanbeige layouts use Metal by default.
/// The server namespaces disk state by backend and KV layout.
pub fn resident_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        resident_policy(
            std::env::var_os("OXE_METAL").as_deref(),
            std::env::var_os("OXE_METAL_RESIDENT").as_deref(),
        )
    })
}

fn resident_policy(metal: Option<&std::ffi::OsStr>, resident: Option<&std::ffi::OsStr>) -> bool {
    kernels_sys::metal::enabled(metal)
        && resident.is_none_or(|s| {
            s.to_str().is_some_and(|value| {
                value.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b') == "1"
            })
        })
}

#[test]
fn resident_defaults_and_explicit_opt_out() {
    use std::ffi::OsStr;
    assert!(resident_policy(None, None));
    for raw in ["auto", "on", "1", "true", " ON "] {
        let mode = Some(OsStr::new(raw));
        assert!(resident_policy(mode, Some(OsStr::new("1"))));
        assert!(!resident_policy(mode, Some(OsStr::new("0"))));
    }
    assert!(!resident_policy(Some(OsStr::new("0")), None));
    assert!(!resident_policy(None, Some(OsStr::new("0"))));
    assert!(!resident_policy(
        Some(OsStr::new("off")),
        Some(OsStr::new("1"))
    ));
}

/// A single Metal command writes the target's actual K and V mappings.
/// The temporary graph is dropped before the CPU decode pool can run.
pub fn resident_prompt(engine: &mut Engine, tokens: &[u32]) -> Option<u32> {
    run_resident(engine, tokens, false, None)
}

/// Overlap DSpark feature projection with the final MiniCPM5 layers.
/// If the graph subsequently fails, the caller must discard the projection.
pub fn resident_dspark(
    engine: &mut Engine,
    tokens: &[u32],
    inject: &mut dyn FnMut(&[f32]),
) -> Option<u32> {
    run_resident(engine, tokens, false, Some(inject))
}

fn run_resident(
    engine: &mut Engine,
    tokens: &[u32],
    integer: bool,
    inject: Option<moe::Inject<'_>>,
) -> Option<u32> {
    if !resident_enabled()
        || !model::engine::metal_prompt_rows(&engine.plan.desc.arch, tokens.len())
        || (integer && engine.plan.desc.arch != "nanbeige")
    {
        return None;
    }
    let capacity = tokens.len().next_multiple_of(64).max(512);
    engine.with_metal_prompt(tokens.len(), |plan, ws, kv, logits, taps, ctx, stride| {
        if plan.desc.arch == "minicpm5_moe" {
            return moe::prompt(plan, ws, tokens, kv, logits, taps, (ctx, stride), inject);
        }
        let mut graph = Graph::open_parts(plan, ws, false, capacity, Some(kv))
            .inspect_err(|e| {
                eprintln!("Metal prefill: {e}");
                if e == "Metal graph initialization failed" {
                    sched::forbid_fallback("Metal resident graph initialization failed");
                }
            })
            .ok()?;
        graph.integer_prefill = integer;
        let (anchor, features) = graph
            .prefill(tokens, Some(logits))
            .inspect_err(|e| {
                eprintln!("Metal prefill: {e}");
                sched::forbid_fallback("Metal resident prefill failed");
            })
            .ok()?;
        if !taps.is_empty() {
            if taps.len() != features.len() {
                sched::forbid_fallback("Metal resident prefill tap length mismatch");
                return None;
            }
            taps.copy_from_slice(features);
        }
        eprintln!("oxe Metal: resident Nanbeige prompt, {} rows", tokens.len());
        Some(anchor)
    })
}

/// Evaluate both target distributions on the same 64 greedy GPU-prefix
/// continuations. Decode is CPU on both sides, as in the HTTP engine.
pub fn audit_resident(path: &Path, tokens: &[u32], integer: bool) -> Result<(), String> {
    if !(32..=4096).contains(&tokens.len()) {
        return Err("expected 32..4096 rendered tokens".into());
    }
    let cpus = [7, 6, 5, 4, 3, 2, 1, 0];
    let pool = sched::Pool::new(&cpus, Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let model = model::load::open(path, 8, 16384, &Default::default())?;
    if tokens
        .iter()
        .any(|&t| t as usize >= model.plan.desc.n_vocab)
    {
        return Err("invalid token".into());
    }
    let new_engine = || {
        Engine::with_options(
            &model.plan,
            &model.ws,
            EngineConfig {
                n_ctx: 16384,
                logits: true,
                trace: false,
                profile: false,
            },
            EngineOptions::default(),
        )
    };
    let mut gpu = new_engine()?;
    let cpu = new_engine()?;
    let mut actual =
        run_resident(&mut gpu, tokens, integer, None).ok_or("resident graph unavailable")?;
    let mut expected = cpu
        .prefill(&pool, tokens, 4096)
        .ok_or("CPU prefill failed")?;
    if integer {
        for layer in 0..44 {
            if cpu.kv_layer_bytes(layer) != gpu.kv_layer_bytes(layer) {
                return Err(format!("integer prompt KV mismatch at layer {layer}"));
            }
        }
    }
    let mut quality = Quality::default();
    let mut hits = 0;
    let mut hashes = [Sha256::new(), Sha256::new()];
    for i in 0..64 {
        hits += usize::from(actual == expected);
        quality.observe(cpu.logits(), gpu.logits())?;
        for (hash, logits) in hashes.iter_mut().zip([cpu.logits(), gpu.logits()]) {
            for x in logits {
                hash.update(x.to_le_bytes());
            }
        }
        if i < 63 {
            expected = cpu.step(&pool, actual);
            actual = gpu.step(&pool, actual);
        }
    }
    let [reference, metal] = hashes.map(Digest::finalize);
    println!("rows=64 top1={hits} mean_kl={} mean_cosine={} max_abs={} cpu_sha256={:x} metal_sha256={:x}",quality.kl/64.,quality.cosine/64.,quality.max_abs,reference,metal);
    if integer && (hits != 64 || reference != metal) {
        return Err("integer prefill and CPU decode failed parity".into());
    }
    Ok(())
}

/// Projection-only policy for nonresident transformer prefill. Cache keys
/// distinguish this schedule even if an individual panel falls back to CPU.
pub fn projection_prefill_enabled() -> bool {
    kernels_sys::metal::prefill() || kernels_sys::metal::forced()
}

/// Keep App Nap suppression scoped to work, including errors and unwinds.
pub struct InferenceActivity(NonNull<c_void>);

impl InferenceActivity {
    pub fn begin() -> Option<Self> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !ENABLED.get_or_init(|| match std::env::var("OXE_METAL_ACTIVITY") {
            Ok(value) => value == "on",
            Err(std::env::VarError::NotPresent) => {
                cfg!(all(target_os = "macos", target_arch = "aarch64"))
            }
            Err(_) => false,
        }) {
            return None;
        }
        unsafe extern "C" {
            fn oxe_activity_begin() -> *mut c_void;
        }
        // SAFETY: The bridge returns a retained opaque token or null.
        let token = NonNull::new(unsafe { oxe_activity_begin() });
        if token.is_none() {
            eprintln!("Metal inference activity unavailable");
        }
        token.map(Self)
    }
}

impl Drop for InferenceActivity {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn oxe_activity_end(handle: *mut c_void);
        }
        // SAFETY: This non-cloneable guard owns the sole retained handle.
        unsafe { oxe_activity_end(self.0.as_ptr()) }
    }
}
