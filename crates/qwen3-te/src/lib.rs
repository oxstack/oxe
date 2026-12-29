//! Native Qwen3 dense text encoder for FLUX.2 klein conditioning.
//!
//! Replaces the probe-sd-cli prompt hand-over (sd-cli start, Qwen3-4B Q8_0 load + encode, DiT load
//! to reach model call 0) with an in-process encoder that produces the same `[n_txt][7680]` context
//! (`dump.flux.txt`).
//!
//! - [`config`]: model shape from GGUF and the klein spec (template, padding, layers 9/18/27).
//! - [`prompt`]: template + tokenization + pad/mask, refusing prompts outside the plain subset.
//! - [`weights`]: borrowed GGUF linears (row readers), only the 27 blocks klein needs.
//! - [`encoder`]: the graph, with a [`encoder::Linears`] backend: CPU f32 reference, CPU Q8
//!   (sd.cpp arithmetic emulation), or [`npu::NpuLinears`] (oxn emulator or device).
//!   [`ggml::GgmlLinears`] (`cpu-ggml`, sd.cpp's ggml Q8_0 kernels: the production CPU path).
//! - [`metrics`]: hidden-state agreement and the gate.

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
mod adreno;
pub mod attn_gqa;
pub mod config;
pub mod cpu;
#[cfg(unix)]
mod embedding_cache;
pub mod encoder;
pub mod ggml;
mod ideogram;
pub mod metrics;
pub mod npu;
pub mod prompt;
pub mod weights;

#[cfg(test)]
mod tests;

use config::KleinSpec;
use encoder::{CpuLinears, CpuMode, Encoder, Linears};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;

#[derive(Debug)]
pub enum TeError {
    /// The prompt is valid for sd.cpp but outside the native subset: use the sd-cli route.
    NeedsReference(String),
    Other(String),
}

impl std::fmt::Display for TeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TeError::NeedsReference(s) => write!(f, "needs the reference encoder: {s}"),
            TeError::Other(s) => f.write_str(s),
        }
    }
}

impl From<String> for TeError {
    fn from(s: String) -> Self {
        TeError::Other(s)
    }
}

/// Which arithmetic runs the linears.
pub enum TeBackend {
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    AdrenoFp16,
    CpuF32,
    CpuQ8,
    /// sd.cpp's ggml Q8_0 kernels (repacked weights): the production CPU path
    CpuGgml,
    /// Use ggml when every linear is Q8_0, otherwise retain f32 fallback.
    CpuAuto,
    /// W8 placement with parallel ggml Q8_0 for unplaced linears.
    NpuGgml {
        backend: Box<dyn oxn::Backend>,
        opts: npu::NpuOpts,
    },
    Npu {
        backend: Box<dyn oxn::Backend>,
        opts: npu::NpuOpts,
    },
}

pub fn ggml_arithmetic(weights: oxn::wfmt::WFmt, budget: usize) -> String {
    format!("npu-{weights:?}-ggml-{budget}")
}

impl TeBackend {
    /// Arithmetic class, part of the encoder identity (cache namespace).
    pub fn arith(&self) -> String {
        match self {
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            TeBackend::AdrenoFp16 => "adreno-fp16".into(),
            TeBackend::CpuF32 => "cpu-f32".into(),
            TeBackend::CpuQ8 => "cpu-q8".into(),
            TeBackend::CpuGgml => "cpu-ggml".into(),
            TeBackend::CpuAuto => "cpu-auto".into(),
            TeBackend::NpuGgml { opts, .. } => ggml_arithmetic(opts.weights, opts.budget_bytes),
            TeBackend::Npu { opts, .. } => {
                format!(
                    "npu-{}",
                    if opts.weights == oxn::wfmt::WFmt::Fp16 {
                        "fp16"
                    } else {
                        "w8"
                    }
                )
            }
        }
    }
}

/// Version of the native graph + prompt handling. Bump on any change that can alter the context.
pub const ENCODER_VERSION: &str = "qwen3-te/1";

/// Encoder identity for cache provenance: graph version, arithmetic class and the TE file
/// (name and size, like the DiT part of the key). Computable without loading the model.
pub fn encoder_identity(te: &Path, arith: &str) -> Result<String, String> {
    let meta = std::fs::metadata(te).map_err(|e| format!("{}: {e}", te.display()))?;
    let name = te
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or("text encoder path has no file name")?;
    let hybrid = ["npu-W8-ggml-", "npu-Fp16-ggml-"].iter().any(|prefix| {
        arith
            .strip_prefix(prefix)
            .is_some_and(|n| n.parse::<usize>().is_ok())
    });
    if !hybrid
        && ![
            "adreno-fp16",
            "cpu-f32",
            "cpu-q8",
            "cpu-ggml",
            "npu-fp16",
            "npu-w8",
        ]
        .contains(&arith)
    {
        return Err(format!("unknown encoder arithmetic '{arith}'"));
    }
    Ok(format!("{ENCODER_VERSION};{arith};{name};{}", meta.len()))
}

pub struct TeOutput {
    /// `[n][ctx_dim]`
    pub ctx: Vec<f32>,
    pub n: usize,
    pub n_real: usize,
    pub ctx_dim: usize,
    pub tokens: Vec<u32>,
    pub summary: Value,
}

/// `VmRSS` and `VmHWM` of this process in KiB.
#[cfg(target_os = "macos")]
pub fn rss_kib() -> Option<(u64, u64)> {
    Some((
        sched::process_rss_bytes(std::process::id())? / 1024,
        sched::peak_rss_bytes()? / 1024,
    ))
}
#[cfg(target_os = "linux")]
pub fn rss_kib() -> Option<(u64, u64)> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let f = |k: &str| {
        s.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse().ok())
    };
    Some((f("VmRSS:")?, f("VmHWM:")?))
}

/// Open `gguf`, tokenize `prompt` with its vocabulary, and encode it for klein.
/// `max_n` > 0: a prompt whose padded length exceeds it is refused as `NeedsReference` (the
/// native path is gated at n_txt 512). Every accelerator session is released before return
/// (`summary.release_s`), so the DiT can place its weights afterwards (one at a time).
pub fn encode_prompt(
    gguf: &Path,
    prompt: &str,
    backend: TeBackend,
    threads: usize,
    max_n: usize,
) -> Result<TeOutput, TeError> {
    let t_all = Instant::now();
    let rss0 = rss_kib();
    let spec = KleinSpec::klein();
    let t = Instant::now();
    let tok = tokenizer::Tokenizer::from_gguf(gguf)
        .map_err(|e| TeError::Other(format!("tokenizer: {}", e.0)))?;
    let enc = match prompt::klein_tokens(&tok, &spec, prompt) {
        Ok(e) => e,
        Err(prompt::PromptError::NeedsReference(s)) => return Err(TeError::NeedsReference(s)),
        Err(e) => return Err(TeError::Other(e.to_string())),
    };
    drop(tok);
    if max_n > 0 && enc.tokens.len() > max_n {
        return Err(TeError::NeedsReference(format!(
            "{} tokens, the native path is gated at {max_n}",
            enc.tokens.len()
        )));
    }
    let tokenize_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let g = gguf::Gguf::open(gguf).map_err(|e| TeError::Other(e.0))?;
    let w = weights::TeWeights::from_gguf(&g, spec.layers_needed())?;
    let all_q8 = || {
        w.layers.iter().all(|layer| {
            weights::Kind::ALL
                .into_iter()
                .all(|kind| layer.mat(kind).q8_0().is_some())
        })
    };
    let backend = match backend {
        TeBackend::CpuAuto if all_q8() => TeBackend::CpuGgml,
        TeBackend::CpuAuto => TeBackend::CpuF32,
        TeBackend::NpuGgml { backend, opts } if !all_q8() => TeBackend::Npu { backend, opts },
        selected => selected,
    };
    let arith = backend.arith();
    let open_s = t.elapsed().as_secs_f64();
    let encd = Encoder::new(&w, spec.clone(), threads)?;
    let dma = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    #[cfg_attr(
        not(all(target_os = "linux", target_arch = "aarch64")),
        allow(unused_labels)
    )]
    let (ctx, tm, name, lsum, prep_s) = 'encode: {
        let t = Instant::now();
        let lin: Box<dyn Linears + '_> = match backend {
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            TeBackend::AdrenoFp16 => {
                let (ctx, tm, stats) = adreno::encode(&encd, &enc)?;
                break 'encode (ctx, tm, arith.clone(), stats, 0.);
            }
            TeBackend::CpuF32 | TeBackend::CpuAuto => Box::new(CpuLinears {
                w: &w,
                threads,
                mode: CpuMode::F32,
            }),
            TeBackend::CpuQ8 => Box::new(CpuLinears {
                w: &w,
                threads,
                mode: CpuMode::Q8,
            }),
            TeBackend::CpuGgml => Box::new(ggml::GgmlLinears::new(&w, threads)?),
            TeBackend::NpuGgml { backend, opts } => {
                let counted = Box::new(npu::CountingBackend::new(backend, dma.clone()));
                let mut lin = npu::NpuLinears::new(&w, counted, opts, threads)?;
                lin.pack_cpu(&w, threads)?;
                Box::new(lin)
            }
            TeBackend::Npu { backend, opts } => {
                let counted = Box::new(npu::CountingBackend::new(backend, dma.clone()));
                Box::new(npu::NpuLinears::new(&w, counted, opts, threads)?)
            }
        };
        let prep_s = t.elapsed().as_secs_f64();
        let (ctx, tm) = encd.encode(&*lin, &enc)?;
        (ctx, tm, lin.name(), lin.summary(), prep_s)
        // `lin` (accelerator sessions and buffers, or the repacked weights) is dropped here
    };
    let release_s = t_all.elapsed().as_secs_f64() - tokenize_s - open_s - prep_s - tm.total_s;
    let rss1 = rss_kib();
    let summary = json!({
        "backend": name,
        "encoder_identity": encoder_identity(gguf, &arith).ok(),
        "n": enc.tokens.len(),
        "n_real": enc.n_real,
        "ctx_dim": spec.ctx_dim(&w.cfg),
        "out_layers": spec.out_layers,
        "tokenize_s": tokenize_s,
        "open_s": open_s,
        "prepare_s": prep_s,
        "encode": tm.json(),
        "release_s": release_s,
        "linears": lsum,
        "dma_allocated_bytes": dma.load(std::sync::atomic::Ordering::Relaxed),
        "host": {"rss_start_kib": rss0.map(|r| r.0), "rss_end_kib": rss1.map(|r| r.0), "hwm_kib": rss1.map(|r| r.1)},
        "wall_s": t_all.elapsed().as_secs_f64(),
    });
    Ok(TeOutput {
        ctx,
        n: enc.tokens.len(),
        n_real: enc.n_real,
        ctx_dim: spec.ctx_dim(&w.cfg),
        tokens: enc.tokens,
        summary,
    })
}

/// Backend from command-line style options (shared by the `qwen3-te` binary and `oxi`):
/// `te-backend` cpu-f32 (default) | cpu-q8 | cpu-ggml | adreno (Linux aarch64) | npu; for npu: `te-npu` emu|device (default emu),
/// `te-npu-weights` fp16|w8 (default fp16), `te-npu-sessions` 1..4 (default 3),
/// `te-npu-budget-mib` (default 6144), `te-npu-kc` (default 0 = whole K),
/// `te-io-threads` (default 8).
pub fn backend_from_opts(get: &dyn Fn(&str) -> Option<String>) -> Result<TeBackend, String> {
    let num = |k: &str, d: usize| -> Result<usize, String> {
        match get(k) {
            None => Ok(d),
            Some(v) => v
                .parse()
                .map_err(|_| format!("--{k} must be an integer, got '{v}'")),
        }
    };
    match get("te-backend")
        .or_else(|| std::env::var("OXE_TE_BACKEND").ok())
        .as_deref()
        .unwrap_or("cpu-f32")
    {
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        "adreno" => Ok(TeBackend::AdrenoFp16),
        "cpu-f32" => Ok(TeBackend::CpuF32),
        "cpu-q8" => Ok(TeBackend::CpuQ8),
        "cpu-ggml" => Ok(TeBackend::CpuGgml),
        "npu" => {
            let sessions = num("te-npu-sessions", 3)?;
            if !(1..=4).contains(&sessions) {
                return Err(format!("--te-npu-sessions must be 1..4, got {sessions}"));
            }
            let weights = match get("te-npu-weights").as_deref().unwrap_or("fp16") {
                "fp16" => oxn::wfmt::WFmt::Fp16,
                "w8" => oxn::wfmt::WFmt::W8,
                o => return Err(format!("--te-npu-weights must be fp16 or w8, got '{o}'")),
            };
            let kc_max = num("te-npu-kc", 0)?;
            if kc_max != 0 && kc_max < 32 {
                return Err("--te-npu-kc must be 0 or at least 32".into());
            }
            let budget = num("te-npu-budget-mib", 6144)?
                .checked_mul(1 << 20)
                .ok_or("--te-npu-budget-mib too large")?;
            let backend: Box<dyn oxn::Backend> = match get("te-npu").as_deref().unwrap_or("emu") {
                "emu" => Box::new(oxn::emu::Emu::new(8 << 20, sessions)),
                "device" => device_backend(sessions)?,
                o => return Err(format!("--te-npu must be emu or device, got '{o}'")),
            };
            let opts = npu::NpuOpts {
                budget_bytes: budget,
                weights,
                kc_max,
                pack_threads: 0,
                io_threads: num("te-io-threads", 8)?,
            };
            Ok(TeBackend::Npu { backend, opts })
        }
        o => Err(format!(
            "--te-backend must be cpu-f32, cpu-q8, cpu-ggml, adreno (Linux aarch64) or npu, got '{o}'"
        )),
    }
}

#[cfg(feature = "npu-device")]
fn device_backend(sessions: usize) -> Result<Box<dyn oxn::Backend>, String> {
    Ok(Box::new(oxn::device::Device::open(sessions)?))
}

#[cfg(not(feature = "npu-device"))]
fn device_backend(_sessions: usize) -> Result<Box<dyn oxn::Backend>, String> {
    Err("built without the npu-device feature".into())
}

/// Write `[n][ctx_dim]` little-endian f32.
pub fn write_f32(path: &Path, v: &[f32]) -> Result<(), String> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(path, b).map_err(|e| format!("{}: {e}", path.display()))
}

#[expect(clippy::chunks_exact_to_as_chunks)]
pub fn read_f32(path: &Path) -> Result<Vec<f32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() % 4 != 0 {
        return Err(format!(
            "{}: {} bytes is not f32 data",
            path.display(),
            b.len()
        ));
    }
    Ok(b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub fn ideogram46(path: &Path, user: &str, edit: bool, threads: usize) -> Result<Vec<f32>, String> {
    ideogram46_with_backend(path, user, edit, threads, TeBackend::CpuF32)
}

pub fn ideogram46_with_backend(
    path: &Path,
    user: &str,
    edit: bool,
    threads: usize,
    backend: TeBackend,
) -> Result<Vec<f32>, String> {
    ideogram46_with_precision(path, user, edit, threads, backend, false)
}

// Magic Prompt validation can precede stage checkout. Share one parsed
// vocabulary across both callers without retaining a GGUF mapping.
#[cfg(unix)]
struct CaptionTokenizer {
    stamp: (u64, u64, u64, i64, i64),
    tokenizer: tokenizer::Tokenizer,
}

#[cfg(unix)]
static CAPTION_TOKENIZER: std::sync::Mutex<Option<CaptionTokenizer>> = std::sync::Mutex::new(None);

pub fn evict_caption_tokenizer() {
    #[cfg(unix)]
    CAPTION_TOKENIZER
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
}

fn caption_tokens(path: &Path, user: &str, edit: bool) -> Result<Vec<u32>, String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mut slot = CAPTION_TOKENIZER.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = || {
            let m = path.metadata().map_err(|e| e.to_string())?;
            Ok::<_, String>((m.dev(), m.ino(), m.len(), m.ctime(), m.ctime_nsec()))
        };
        let before = stamp()?;
        if let Some(entry) = slot.as_ref().filter(|e| e.stamp == before) {
            return ideogram_tokens(&entry.tokenizer, user, edit);
        }
        *slot = None;
        let tokenizer = tokenizer::Tokenizer::from_gguf(path).map_err(|e| e.0)?;
        if before != stamp()? {
            return Err("conditioning tokenizer changed during load".into());
        }
        let entry = slot.insert(CaptionTokenizer {
            stamp: before,
            tokenizer,
        });
        ideogram_tokens(&entry.tokenizer, user, edit)
    }
    #[cfg(not(unix))]
    {
        let tok = tokenizer::Tokenizer::from_gguf(path).map_err(|e| e.0)?;
        ideogram_tokens(&tok, user, edit)
    }
}

/// Request packed W4 for the image encoder when the device supports it.
pub fn ideogram46_with_precision(
    path: &Path,
    user: &str,
    edit: bool,
    threads: usize,
    backend: TeBackend,
    packed_w4: bool,
) -> Result<Vec<f32>, String> {
    let tokens = caption_tokens(path, user, edit)?;
    #[cfg(unix)]
    let mut backend = backend;
    #[cfg(unix)]
    let cache = match &mut backend {
        TeBackend::NpuGgml { backend, opts }
            if packed_w4
                && backend.name() == "device"
                && opts.weights == oxn::wfmt::WFmt::W8
                && opts.kc_max == 0
                && opts.budget_bytes >= 128 << 20 =>
        {
            embedding_cache::Request::new(path, &tokens, threads, || backend.supports_gemm_w4a8())
        }
        _ => None,
    };
    #[cfg(unix)]
    if let Some(taps) = cache.as_ref().and_then(|c| c.get()) {
        return Ok(taps);
    }
    let n_real = tokens.len();
    let input = prompt::Encoded {
        tokens,
        mask: vec![true; n_real],
        n_real,
    };
    let g = gguf::Gguf::open(path).map_err(|e| e.0)?;
    let expected = config::Qwen3Config {
        hidden: 4096,
        ff: 12288,
        rope_theta: 5_000_000.,
        ..config::Qwen3Config::qwen3_4b()
    };
    if config::Qwen3Config::from_header(&g.header)? != expected {
        return Err("expected Qwen3-VL-8B language stack".into());
    }
    let w = weights::TeWeights::from_gguf(&g, 36)?;
    let spec = KleinSpec {
        out_layers: vec![1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36],
        min_len: 0,
        ..KleinSpec::klein()
    };
    let encoder = Encoder::new(&w, spec, threads)?;
    let (mut taps, _) = match backend {
        TeBackend::CpuF32 => encoder.encode(
            &CpuLinears {
                w: &w,
                threads,
                mode: CpuMode::F32,
            },
            &input,
        )?,
        TeBackend::CpuAuto => encoder.encode(
            &ideogram::Stream {
                #[cfg(target_arch = "aarch64")]
                pool: ideogram::panel_pool(threads),
                w: &w,
                device: None,
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                file: Some(g.file()),
                threads,
            },
            &input,
        )?,
        TeBackend::NpuGgml { backend, opts } => {
            use oxn::linear::stream::{Cache, Window};
            // All native encoder matrices fit in a single 128 MiB slab.
            if opts.budget_bytes < 128 << 20 || opts.kc_max != 0 {
                return Err("Ideogram encoder requires one 128 MiB slab and whole K".into());
            }
            let mut device = if packed_w4 && opts.weights == oxn::wfmt::WFmt::W8 {
                Window::new_w4(backend, 64, Cache::open(path, "te-w4"))?
            } else {
                Window::new(
                    backend,
                    opts.weights == oxn::wfmt::WFmt::Fp16,
                    Cache::open(path, "te"),
                )?
            };
            device.limit_workers(opts.pack_threads, opts.io_threads);
            encoder.encode(
                &ideogram::Stream {
                    #[cfg(target_arch = "aarch64")]
                    pool: None,
                    w: &w,
                    device: Some(std::sync::Mutex::new(device)),
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    file: None,
                    threads,
                },
                &input,
            )?
        }
        _ => return Err("unsupported Ideogram encoder backend".into()),
    };
    tap_fastest(&mut taps);
    #[cfg(unix)]
    if let Some(c) = cache {
        c.store(path, &taps);
    }
    Ok(taps)
}
/// Check the same frame used by the encoder, without loading weights.
pub fn check_framed_token_budget(path: &Path, user: &str, edit: bool) -> Result<usize, String> {
    caption_tokens(path, user, edit).map(|tokens| tokens.len())
}

#[test]
fn framed_budget_includes_template() {
    struct Bytes;
    impl prompt::Tokenize for Bytes {
        fn encode_piece(&self, text: &str) -> Result<Vec<u32>, String> {
            Ok(vec![0; text.len()])
        }
    }
    for edit in [false, true] {
        let overhead = ideogram_tokens(&Bytes, "", edit).unwrap().len();
        let limit = 2048 - overhead;
        assert_eq!(
            ideogram_tokens(&Bytes, &"a".repeat(limit), edit)
                .unwrap()
                .len(),
            2048
        );
        let err = ideogram_tokens(&Bytes, &"a".repeat(limit + 1), edit).unwrap_err();
        assert!(err.contains("2049") && err.contains("2048"));
    }
}
fn ideogram_tokens(tok: &dyn prompt::Tokenize, user: &str, edit: bool) -> Result<Vec<u32>, String> {
    let suffix = if edit { "" } else { "<|im_start|>assistant\n" };
    let tokens = tok.encode_piece(&format!("<|im_start|>user\n{user}<|im_end|>\n{suffix}"))?;
    if !(1..=2048).contains(&tokens.len()) {
        return Err(format!(
            "prompt has {} framed tokens, Qwen3 limit is 2048 (minimum 1)",
            tokens.len()
        ));
    }
    Ok(tokens)
}
fn tap_fastest(taps: &mut [f32]) {
    let mut tmp = vec![0.; 53248];
    for row in taps.chunks_mut(53248) {
        tmp.copy_from_slice(row);
        for (i, v) in row.iter_mut().enumerate() {
            *v = tmp[i % 13 * 4096 + i / 13];
        }
    }
}
