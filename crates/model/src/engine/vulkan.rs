//! Experimental, isolated inference. The approximate engine never escapes
//! this module, so it cannot seed strict KV caches or speculative decisions.
use super::*;
use oxe_gpu::llm::{Layer, Resident, LIMIT};
use std::time::{Duration, Instant};

pub(super) struct Backend {
    layers: usize,
    queue: Mutex<Resident>,
    pub(super) ok: std::sync::atomic::AtomicBool,
}

impl Backend {
    fn open(g: &gguf::Gguf, plan: &Plan) -> Option<Self> {
        let d = &plan.desc;
        let mut layers = Vec::new();
        for lt in &plan.layers {
            let (ids, hidden, experts) = match &lt.ffn {
                Ffn::Dense(f) => ([f.gate, f.up, f.down], d.ff_dense, 1),
                Ffn::Moe(f) => ([f.gate_exps, f.up_exps, f.down_exps], d.ff_exp, d.n_expert),
            };
            let [a, b, c] = ids.map(|id| &g.header.tensors[id]);
            if a.ty != b.ty {
                break;
            }
            layers.push(Layer {
                embedding: d.n_embd,
                hidden,
                experts,
                formats: [a.ty.0, c.ty.0],
                weights: [a, b, c].map(|t| g.tensor_data(t)),
            });
        }
        let budget = (crate::weights::mem_available_bytes()? / 8).min(LIMIT as u64) as usize;
        let q = Resident::open(&layers, budget)?;
        Some(Self {
            layers: q.layers(),
            queue: Mutex::new(q),
            ok: false.into(),
        })
    }

    pub(super) fn dense(&self, l: usize, x: &[f32], out: &mut [f32], n: usize) -> bool {
        self.queue.lock().unwrap().run(l, &[0; 512][..n], x, out)
    }

    // Sort by expert, pad to complete cooperative panels, then scatter to
    // canonical (lane, route slot) positions before the existing reduction.
    pub(super) fn routed<'a>(
        &self,
        l: usize,
        de: usize,
        mut routes: Vec<(usize, usize)>,
        input: impl Fn(usize) -> &'a [f32],
        mut store: impl FnMut(usize, &[f32]),
    ) -> bool {
        routes.sort_unstable();
        let mut queue = self.queue.lock().unwrap();
        let width = if routes.len() > 32 && queue.stats().cooperative {
            8
        } else {
            1
        };
        let capacity = if width == 8 {
            8 * queue.panel_capacity(l)
        } else {
            256
        };
        let mut schedule = Vec::with_capacity(routes.len() * width);
        for group in routes.chunk_by(|a, b| a.0 == b.0) {
            for panel in group.chunks(width) {
                for i in 0..width {
                    let (expert, slot) = panel[i % panel.len()];
                    schedule.push((expert, slot, i < panel.len()));
                }
            }
        }
        let mut x = Vec::with_capacity(capacity.min(schedule.len()) * de);
        let mut out = vec![0.; x.capacity()];
        let mut ids = Vec::with_capacity(capacity);
        for batch in schedule.chunks(capacity) {
            ids.clear();
            x.clear();
            for &(expert, slot, _) in batch {
                ids.push(expert);
                x.extend_from_slice(input(slot));
            }
            if !queue.run(l, &ids, &x, &mut out[..x.len()]) {
                return false;
            }
            for (&(_, slot, valid), y) in batch.iter().zip(out.chunks_exact(de)) {
                if valid {
                    store(slot, y);
                }
            }
        }
        true
    }
}

impl Engine<'_> {
    pub(super) fn vk_layer(&self, l: usize) -> Option<&Backend> {
        self.vulkan.as_deref().filter(|v| l < v.layers)
    }

    pub(super) fn vk_dense(&self, ctx: &mut Ctx, tss: &mut [ThreadState], l: usize) -> bool {
        let Some(v) = self.vk_layer(l) else {
            return false;
        };
        let de = self.plan.desc.n_embd;
        if ctx.tid == 0 {
            let mut x = Vec::with_capacity(tss.len() * de);
            for (i, ts) in tss.iter_mut().enumerate() {
                // SAFETY: mixer barrier completed, only worker zero is reading.
                self.norm(
                    ts,
                    Some(unsafe { self.scratch.x1.at(i, 0..de) }),
                    self.layer(l).post_norm,
                );
                x.extend_from_slice(&ts.xn[..de]);
            }
            let mut out = vec![0.; x.len()];
            let ok = v.dense(l, &x, &mut out, tss.len());
            if ok {
                for (i, y) in out.chunks_exact(de).enumerate() {
                    // SAFETY: sole writer before the phase barrier.
                    unsafe {
                        let a = self.scratch.x1.at(i, 0..de);
                        let b = self.scratch.x2.at(i, 0..de);
                        for j in 0..de {
                            b[j] = a[j] + y[j];
                        }
                    }
                }
            }
            v.ok.store(ok, Release);
        }
        self.ibar(ctx);
        v.ok.load(Acquire)
    }
}

/// One uncached greedy run, with the first full logit vector for differential checks.
pub struct Measurement {
    pub prefill: Duration,
    pub decode: Duration,
    pub verify: Duration,
    pub logits: Vec<f32>,
    pub tokens: Vec<u32>,
    pub layers: usize,
    pub stats: Option<oxe_gpu::llm::Stats>,
    pub decode_gb_s: Option<f64>,
}

/// Private comparison context. With OXE_ANE_PREFILL=1 the accelerator
/// runs only the first dense FFN during prefill, then decode runs on CPU.
pub fn generate(
    path: &std::path::Path,
    cpus: &[usize],
    prompt: &[u32],
    steps: usize,
) -> Result<Measurement, String> {
    if prompt.is_empty() || prompt.len() > 4096 || steps > 512 || cpus.is_empty() || cpus.len() > 32
    {
        return Err("invalid workload".into());
    }
    let pool = sched::Pool::new(cpus, Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let n_ctx = (prompt.len() + steps + 8).next_multiple_of(256);
    let loaded = crate::load::open(path, cpus.len(), n_ctx, &Default::default())?;
    if prompt
        .iter()
        .any(|&t| t as usize >= loaded.plan.desc.n_vocab)
    {
        return Err("invalid token".into());
    }
    let mut eng = Engine::with_options(
        &loaded.plan,
        &loaded.ws,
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
    let comparison = oxe_ane::enabled() && std::env::var("OXE_ANE_PREFILL").as_deref() == Ok("1");
    if std::env::var("OXE_LLM_VULKAN").as_deref() == Ok("on") {
        let mut backend = open_backend(path, &loaded)?;
        if comparison {
            backend.layers = 1;
        }
        eng.vulkan = Some(Box::new(backend));
    } else if comparison {
        #[cfg(target_os = "linux")]
        {
            eng.ane_ffn = Some(Box::new(AneFfn::open(path, &loaded)?));
        }
        #[cfg(not(target_os = "linux"))]
        return Err("ANE prefill requires Linux".into());
    }
    let layers = eng.vulkan.as_ref().map_or(0, |v| v.layers);
    #[cfg(target_os = "linux")]
    let layers = if eng.ane_ffn.is_some() { 1 } else { layers };
    let stats = |eng: &Engine| eng.vulkan.as_ref().map(|v| v.queue.lock().unwrap().stats());
    // Warm the same decode route as well as the prompt before timing.
    let mut warm = eng.prefill(&pool, prompt, 64).ok_or("warm-up failed")?;
    for _ in 0..steps {
        warm = eng.step(&pool, warm);
    }
    eng.reset();
    #[cfg(target_os = "linux")]
    if let Some(a) = &eng.ane_ffn {
        a.calls.store(0, Relaxed);
    }
    #[cfg(all(target_os = "linux", feature = "ane-profile"))]
    oxe_ane::drm::profile::take();
    let now = Instant::now();
    let mut token = eng.prefill(&pool, prompt, 64).ok_or("prefill failed")?;
    let prefill = now.elapsed();
    #[cfg(target_os = "linux")]
    if let Some(a) = &eng.ane_ffn {
        #[cfg(feature = "ane-profile")]
        eprintln!(
            "exec_count_pack_ns_exec_ns_unpack_ns={:?}",
            oxe_ane::drm::profile::take()
        );
        let calls = a.calls.load(Relaxed);
        if calls != prompt.len().div_ceil(64) || !a.ok.load(Acquire) {
            return Err("ANE prefill failed".into());
        }
        eprintln!("ANE first FFN timed calls: {calls}");
    }
    let logits = eng.logits().to_vec();
    let mut tokens = vec![token];
    let before = stats(&eng);
    let prefill_backend = if comparison { eng.vulkan.take() } else { None };
    if prefill_backend
        .as_ref()
        .is_some_and(|v| !v.ok.load(Acquire))
    {
        return Err("Vulkan prefill failed".into());
    }
    let now = Instant::now();
    for _ in 0..steps {
        token = eng.step(&pool, token);
        tokens.push(token);
    }
    let decode = now.elapsed();
    let decode_gb_s = before.zip(stats(&eng)).and_then(|(a, b)| {
        let t = (b.queue_time - a.queue_time).as_secs_f64();
        (t > 0.).then(|| (b.panel_bytes - a.panel_bytes) as f64 / t / 1e9)
    });
    // Price an eight-lane target pass without committing any speculative KV.
    let now = Instant::now();
    eng.verify(&pool, &[token; 8]);
    let verify = now.elapsed();
    Ok(Measurement {
        verify,
        prefill,
        decode,
        logits,
        tokens,
        layers,
        stats: if comparison { before } else { stats(&eng) },
        decode_gb_s,
    })
}

/// Comparison of complete target logits at a common phase boundary.
#[derive(Debug)]
pub struct PhaseResult {
    pub phase: &'static str,
    pub rows: usize,
    pub cpu_rows_s: f64,
    pub hybrid_rows_s: f64,
    pub submissions: usize,
    pub max_ulp: u32,
    pub cosine: f64,
    pub matched: usize,
    pub compared: usize,
}

/// An explicit A/B qualification run. Reset before each trial and replay the
/// same CPU prefix for verify. Never commit provisional or approximate state.
pub fn qualify(
    path: &std::path::Path,
    cpus: &[usize],
    mut report: impl FnMut(PhaseResult),
) -> Result<(), String> {
    if !(4..=32).contains(&cpus.len()) {
        return Err("expected at least four CPUs".into());
    }
    let decode =
        sched::Pool::new(&cpus[..4], Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let wide = sched::Pool::new(cpus, Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let loaded = crate::load::open(path, 4, 512, &Default::default())?;
    let cfg = EngineConfig {
        n_ctx: 512,
        logits: true,
        trace: false,
        profile: false,
    };
    let mut eng = Engine::with_options_and_verify_threads(
        &loaded.plan,
        &loaded.ws,
        cfg,
        EngineOptions {
            verify_lanes: 32,
            ..Default::default()
        },
        cpus.len(),
    )?;
    let mut gpu = Some(Box::new(open_backend(path, &loaded)?));
    let tokens: Vec<_> = (1024..1536)
        .map(|i| i % loaded.plan.desc.n_vocab as u32)
        .collect();
    for (phase, rows) in [
        ("decode", 1),
        ("verify", 8),
        ("verify", 16),
        ("verify", 32),
        ("prefill", 16),
        ("prefill", 64),
        ("prefill", 256),
        ("prefill", 512),
    ] {
        let pp = phase == "prefill";
        let lanes = if pp { 1 } else { rows };
        let mut reference = Vec::new();
        let mut winners = Vec::new();
        let mut cpu = Duration::ZERO;
        // Warm both paths before timing, keeping the allocation resident.
        for (warm, on) in [(true, false), (true, true), (false, false), (false, true)] {
            eng.reset();
            if !pp {
                eng.prefill(&wide, &tokens[..64], 64)
                    .ok_or("prefix failed")?;
            }
            let before = gpu.as_ref().unwrap().queue.lock().unwrap().stats();
            if on {
                eng.vulkan = gpu.take();
            }
            let now = Instant::now();
            let ids = if pp {
                let first = eng
                    .prefill(&wide, &tokens[..rows], rows)
                    .ok_or("prefill failed")?;
                [first; MAX_LANES]
            } else {
                eng.verify(
                    if rows == 1 { &decode } else { &wide },
                    &tokens[64..64 + rows],
                )
            };
            let elapsed = now.elapsed();
            if on {
                gpu = eng.vulkan.take();
            }
            if warm {
                continue;
            }
            let logits = (0..lanes).flat_map(|i| eng.logits_lane(i).iter().copied());
            if !on {
                cpu = elapsed;
                winners.extend_from_slice(&ids[..lanes]);
                reference.extend(logits);
                continue;
            }
            let after = gpu.as_ref().unwrap().queue.lock().unwrap().stats();
            let (mut aa, mut ab, mut bb, mut max_ulp) = (0., 0., 0., 0);
            for (x, y) in reference.iter().copied().zip(logits) {
                if !x.is_finite() || !y.is_finite() {
                    return Err("nonfinite logits".into());
                }
                let key = |v: f32| {
                    if v.is_sign_negative() {
                        !v.to_bits()
                    } else {
                        v.to_bits() | 0x80000000
                    }
                };
                max_ulp = max_ulp.max(key(x).abs_diff(key(y)));
                let (x, y) = (f64::from(x), f64::from(y));
                aa += x * x;
                ab += x * y;
                bb += y * y;
            }
            if aa == 0.0 || bb == 0.0 {
                return Err("zero-norm logits cannot qualify a phase".into());
            }
            report(PhaseResult {
                phase,
                rows,
                cpu_rows_s: rows as f64 / cpu.as_secs_f64(),
                hybrid_rows_s: rows as f64 / elapsed.as_secs_f64(),
                submissions: after.submissions - before.submissions,
                max_ulp,
                cosine: ab / (aa * bb).sqrt(),
                matched: winners.iter().zip(&ids).filter(|(a, b)| a == b).count(),
                compared: lanes,
            });
        }
    }
    Ok(())
}

fn open_backend(path: &std::path::Path, loaded: &crate::load::Loaded) -> Result<Backend, String> {
    let g = gguf::Gguf::open(path).map_err(|e| e.to_string())?;
    if g.header.tensors != loaded.tensors {
        return Err("GGUF changed".into());
    }
    Backend::open(&g, &loaded.plan).ok_or_else(|| "Vulkan FFN unavailable".into())
}

/// Shared synchronization for the private comparative prefill runner.
pub(super) trait Dense {
    fn project(&self, l: usize, x: &[f32], y: &mut [f32], n: usize) -> bool;
    fn success(&self) -> &std::sync::atomic::AtomicBool;
}
impl Dense for Backend {
    fn project(&self, l: usize, x: &[f32], y: &mut [f32], n: usize) -> bool {
        self.dense(l, x, y, n)
    }
    fn success(&self) -> &std::sync::atomic::AtomicBool {
        &self.ok
    }
}
#[cfg(target_os = "linux")]
pub(super) struct AneFfn {
    projections: Mutex<(Vec<oxe_ane::drm::Projection>, oxe_ane::drm::Projection)>,
    ff: usize,
    ok: std::sync::atomic::AtomicBool,
    calls: std::sync::atomic::AtomicUsize,
}
#[cfg(target_os = "linux")]
impl AneFfn {
    fn open(path: &std::path::Path, loaded: &crate::load::Loaded) -> Result<Self, String> {
        let g = gguf::Gguf::open(path).map_err(|e| e.to_string())?;
        if g.header.tensors != loaded.tensors {
            return Err("GGUF changed".into());
        }
        let Ffn::Dense(f) = &loaded.plan.layers[0].ffn else {
            return Err("expected dense first layer".into());
        };
        let load = |rows| {
            let project = |i: usize| crate::ane::load(&g, &g.header.tensors[i], rows);
            let panels =
                crate::ane::gate_up(&g, &g.header.tensors[f.gate], &g.header.tensors[f.up], rows)?;
            let down = project(f.down)?;
            eprintln!("ANE prefill rows={rows} gate_up_panels={}", panels.len());
            std::io::Result::Ok((panels, down))
        };
        // Aurora pools published BOs by exact size. Reuse draft geometries
        // under allocation pressure, keeping the CPU prompt schedule intact.
        let projections = match load(64) {
            Err(e) if e.kind() == std::io::ErrorKind::OutOfMemory => {
                eprintln!("ANE prefill retry with 8-row tiles");
                load(8)
            }
            result => result,
        }
        .map_err(|e| e.to_string())?;
        Ok(Self {
            projections: Mutex::new(projections),
            ff: loaded.plan.desc.ff_dense,
            ok: false.into(),
            calls: 0.into(),
        })
    }
}
#[cfg(target_os = "linux")]
impl Dense for AneFfn {
    fn project(&self, _l: usize, x: &[f32], y: &mut [f32], n: usize) -> bool {
        let mut p = self.projections.lock().unwrap();
        let width = self.ff / p.0.len();
        let mut pair = vec![0.; 2 * n * width];
        let mut u = vec![0.; n * self.ff];
        for (i, panel) in p.0.iter_mut().enumerate() {
            if panel.run(x, &mut pair).is_err() {
                return false;
            }
            for (src, dst) in pair
                .chunks_exact(2 * width)
                .zip(u.chunks_exact_mut(self.ff))
            {
                let (gate, up) = src.split_at(width);
                kernels_sys::ops::swiglu(gate, up, &mut dst[i * width..][..width]);
            }
        }
        if p.1.run(&u, y).is_err() {
            return false;
        }
        self.calls.fetch_add(1, Relaxed);
        true
    }
    fn success(&self) -> &std::sync::atomic::AtomicBool {
        &self.ok
    }
}
impl Engine<'_> {
    pub(super) fn comparison_ffn(&self, l: usize) -> Option<&dyn Dense> {
        #[cfg(target_os = "linux")]
        if l == 0 {
            if let Some(a) = self.ane_ffn.as_deref() {
                return Some(a);
            }
        }
        self.vk_layer(l).map(|v| v as &dyn Dense)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires a Vulkan compute device and glslang"]
    fn packed_ffn_vs_dequantized() {
        for (fmt, q) in [(12, QType::Q4K), (14, QType::Q6K), (8, QType::Q8_0)] {
            let make = |seed: u32| {
                let mut state = seed;
                let mut w: Vec<_> = (0..q.row_bytes(256) * 512 * 2)
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        (state >> 24) as u8
                    })
                    .collect();
                for b in w.chunks_exact_mut(q.row_bytes(q.qk())) {
                    match fmt {
                        12 => b[..4].copy_from_slice(&[0, 8, 0, 16]),
                        14 => b[208..].copy_from_slice(&[0, 4]),
                        _ => b[..2].copy_from_slice(&[0, 16]),
                    }
                }
                w
            };
            let weights = [make(1), make(2), make(3)];
            let layer = Layer {
                embedding: 256,
                hidden: 512,
                experts: 2,
                formats: [fmt, fmt],
                weights: weights.each_ref().map(Vec::as_slice),
            };
            let mut gpu = Resident::open(&[layer], LIMIT).unwrap();
            let x: Vec<_> = (0..8192)
                .map(|i| ((i * 71 % 137) as f32 - 68.) / 100.)
                .collect();
            let mut out = vec![0.; x.len()];
            assert!(!gpu.run(0, &[2; 8], &x[..2048], &mut out[..2048]));
            for n in [1, 8, 32] {
                assert!(gpu.run(0, &[1; 32][..n], &x[..256 * n], &mut out[..256 * n]));
                let mut err = 0f64;
                let mut norm = 0f64;
                for (input, result) in x
                    .as_chunks::<256>()
                    .0
                    .iter()
                    .zip(out.as_chunks::<256>().0.iter())
                    .take(n)
                {
                    let project = |w: &[u8], a: &[f32]| {
                        let mut row = vec![0.; a.len()];
                        w[w.len() / 2..]
                            .chunks_exact(q.row_bytes(a.len()))
                            .map(|b| {
                                kernels_sys::dequantize_row(q, b, &mut row);
                                row.iter().zip(a).map(|(v, u)| v * u).sum::<f32>()
                            })
                            .collect::<Vec<_>>()
                    };
                    let gate = project(&weights[0], input);
                    let up = project(&weights[1], input);
                    let h: Vec<_> = gate
                        .iter()
                        .zip(up)
                        .map(|(&g, u)| g / (1. + (-g).exp()) * u)
                        .collect();
                    for (a, b) in project(&weights[2], &h).iter().zip(result) {
                        err += f64::from(a - b).powi(2);
                        norm += f64::from(*a).powi(2);
                    }
                }
                let rel = (err / norm).sqrt();
                eprintln!("fmt={fmt} rows={n} relative L2={rel}");
                assert!(rel < if n == 1 { 0.0001 } else { 0.003 });
            }
        }
    }
}
