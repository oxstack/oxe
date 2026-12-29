//! Start-up checks of `oxe-server`, run as the first statement of `main` (v0.1.3 lane G):
//!
//! - **CPU features** (F-CI4): the Linux release build targets Oryon (`target-cpu=oryon-1`, ggml
//!   `armv8.6-a+i8mm+bf16+dotprod+fp16`). On a core without one of them the binary used to die
//!   with SIGILL somewhere in the first kernel; now it stops at start with a clear message
//!   (exit [`EXIT_CPU`]).
//! - **OXE_\* environment** (W4-5, F96): the engine reads its knobs with `parse().ok().unwrap_or(default)`,
//!   so a typo (`OXE_PF_TILES=0x3ff`, `OXE_KV_TYPE=kv`, `OXE_DEC_ATTN_PAD=O`) silently became the
//!   default and measured as "no gain". Every known knob is validated here; a malformed value stops
//!   the server (exit 2) with one line per problem. Unknown `OXE_*` names are reported as a warning
//!   (bench / test drivers set their own), and an inherited `OXE_KV_TYPE` is pointed out (the
//!   `--cache-type-k/-v f16` flags do not clear it).
//! - **CLI-mode output on a closed pipe** (F-CI9): `oxe-server --help | head -1` aborted with a core
//!   dump (println! panics on EPIPE; release is panic=abort). `--help` and `--check-args` are
//!   answered here with EPIPE-safe writes and exit 0; other print-and-exit modes
//!   (`--flash-admit-dry-run`) get the [`sched::cli::exit_zero_on_epipe`] hook. A serving
//!   process does NOT get the hook: a closed stdout while serving stays a crash (systemd restarts it).
//! - **`--check-args`** (F96 c): validate the environment and the flag names, print the effective
//!   `OXE_*` configuration as JSON, exit (0 = clean, 2 = a problem). Values of the flags themselves are
//!   parsed by `main` (lane B owns it); the flag NAMES are checked against the usage text here.

use std::io::Write;

/// Exit status when the CPU lacks a feature the build needs.
pub const EXIT_CPU: i32 = 3;

/// The aarch64 features the release build assumes (rustc and ggml flags).
#[cfg(target_os = "macos")]
pub const REQUIRED_CPU_FEATURES: [&str; 2] = ["dotprod", "fp16"];
#[cfg(not(target_os = "macos"))]
pub const REQUIRED_CPU_FEATURES: [&str; 4] = ["i8mm", "bf16", "dotprod", "fp16"];

/// Known bits of `OXE_PF_TILES` (model::engine prefill: bits 0..=11).
pub const PF_TILES_KNOWN: u32 = 0xfff;
/// Known bits of `OXE_VL` (model::engine VL_MV | VL_HEAD | VL_Q6K_ONE | VL_DN_FROM).
pub const VL_KNOWN: u32 = 0xf;

/// The whole start-up check; call once, first thing in `main`, with the usage text.
pub fn run(usage: &str) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // print-and-exit modes: a closed stdout must end with status 0, not a core dump
    if args.iter().any(|a| a == "--flash-admit-dry-run") {
        sched::cli::exit_zero_on_epipe();
    }
    if args.iter().any(|a| a == "-h" || a == "--help") {
        let flash = if cfg!(feature = "flash") { "yes" } else { "no" };
        write_out_and_exit(&format!("{usage}\nCompiled flash: {flash}\n"), 0);
    }
    let missing = missing_cpu_features(&cpu_has);
    if !missing.is_empty() {
        eprintln!("{}", cpu_message(&missing));
        std::process::exit(EXIT_CPU);
    }
    let env: Vec<(String, String)> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.to_string_lossy().into_owned())))
        .filter(|(k, _)| {
            k.starts_with("OXE_")
                || ((k.starts_with("OXN_") || k.starts_with("OXI_"))
                    && KNOWN.iter().any(|(n, _)| n == k))
        })
        .collect();
    let rep = check_env(&env);
    for w in &rep.warnings {
        eprintln!("oxe-server: WARNING: {w}");
    }
    let check_args = args.iter().any(|a| a == "--check-args");
    if check_args {
        let unknown = flags_not_in_usage(&args, usage);
        let ok = rep.errors.is_empty();
        let out = serde_json::json!({
            "ok": ok,
            "cpu": REQUIRED_CPU_FEATURES.iter().map(|f| (f.to_string(), serde_json::Value::Bool(cpu_has(f)))).collect::<serde_json::Map<_, _>>(),
            "env": rep.effective,
            "errors": rep.errors,
            "warnings": rep.warnings,
            // flag names not in --help: llama-server flags accepted for compatibility, or typos
            "flags_not_in_usage": unknown,
        });
        let mut s = serde_json::to_string_pretty(&out).unwrap_or_default();
        s.push('\n');
        if !ok {
            for e in &rep.errors {
                eprintln!("oxe-server: {e}");
            }
        }
        write_out_and_exit(&s, if ok { 0 } else { 2 });
    }
    if !rep.errors.is_empty() {
        for e in &rep.errors {
            eprintln!("oxe-server: {e}");
        }
        eprintln!(
            "oxe-server: refusing to start with malformed OXE_* values (unset them or fix the value; `--check-args` shows the effective configuration)"
        );
        std::process::exit(2);
    }
}

/// Write `s` to stdout, ignore a closed pipe, exit with `code`.
fn write_out_and_exit(s: &str, code: i32) -> ! {
    let mut o = std::io::stdout().lock();
    let _ = o.write_all(s.as_bytes()).and_then(|_| o.flush());
    std::process::exit(code)
}

/// Runtime CPU feature test (non-aarch64 builds: nothing is required).
pub fn cpu_has(f: &str) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        match f {
            "i8mm" => std::arch::is_aarch64_feature_detected!("i8mm"),
            "bf16" => std::arch::is_aarch64_feature_detected!("bf16"),
            "dotprod" => std::arch::is_aarch64_feature_detected!("dotprod"),
            "fp16" => std::arch::is_aarch64_feature_detected!("fp16"),
            _ => false,
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = f;
        true
    }
}

/// The required features `has` reports missing (in [`REQUIRED_CPU_FEATURES`] order).
pub fn missing_cpu_features(has: &dyn Fn(&str) -> bool) -> Vec<&'static str> {
    REQUIRED_CPU_FEATURES
        .iter()
        .copied()
        .filter(|f| !has(f))
        .collect()
}

pub fn cpu_message(missing: &[&str]) -> String {
    format!(
        "oxe-server: this CPU lacks {} (needed: {}). This build targets {}; \
         on this CPU it would crash with an illegal instruction. Use a build for this CPU.",
        missing.join(", "),
        REQUIRED_CPU_FEATURES.join(", "),
        if cfg!(target_os = "macos") {
            "Apple Silicon (M1 or newer)"
        } else {
            "Snapdragon X (Oryon, Armv8.6-A)"
        }
    )
}

/// What [`check_env`] found.
#[derive(Debug, Default)]
pub struct EnvReport {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    /// name -> {"value": raw, "effective": what the engine will use}
    pub effective: serde_json::Map<String, serde_json::Value>,
}

#[derive(Clone, Copy)]
enum Kind {
    /// unsigned integer in [lo, hi]
    Uint(u64, u64),
    /// bit mask with only these bits
    Mask(u32),
    /// "0" or "1"
    Bool01,
    /// A default-on switch with numeric and word forms.
    BoolDefaultOn,
    /// one of these words (trimmed, lower case)
    Word(&'static [&'static str]),
    /// checked by a function (the engine's own parser); the error text is the function's reason
    Check(fn(&str) -> Result<(), String>),
    NonnegativeF32,
    /// a positive finite number
    PosFloat,
    /// presence matters (or a path / free text): not validated
    Any,
}

const VTCM_PACK: Kind = Kind::Check(|v| {
    let path = std::path::Path::new(v);
    if !path
        .metadata()
        .is_ok_and(|m| m.is_file() && m.len() == 6_926_464)
    {
        return Err("expected a regular 6,926,464-byte OXVD01 pack".into());
    }
    #[cfg(feature = "npu-prefill")]
    oxn::vdraft::OxvdPack::from_file(path)?;
    Ok(())
});
const QWEN4_STQ: Kind = Kind::Check(|v| {
    if std::path::Path::new(v)
        .extension()
        .is_some_and(|s| s == "oxqstq" || s == "oxstq")
    {
        Ok(())
    } else {
        Err("expected a .oxqstq or .oxstq path".into())
    }
});
const ONLINE_SAVE: Kind = Kind::Check(|v| {
    let path = std::path::Path::new(v);
    if !path.is_absolute()
        || path.file_name().is_none()
        || path
            .symlink_metadata()
            .is_ok_and(|m| !m.is_file() || m.len() != 6_926_464)
    {
        return Err("expected absolute path to a new or existing OXVD01 pack".into());
    }
    Ok(())
});
const ONLINE_MODE: Kind = Kind::Check(|v| match v {
    "0" | "1" | "auto" => Ok(()),
    _ => Err("expected 0, 1 or auto".into()),
});
const MTP_CONFIDENCE: Kind = Kind::Check(|v| {
    v.parse::<f32>()
        .ok()
        .filter(|v| (0.0..=1.0).contains(v))
        .map(|_| ())
        .ok_or_else(|| "expected 0..1".into())
});

/// Runtime engine switches and their accepted forms.
const KNOWN: &[(&str, Kind)] = &[
    ("OXI_NPU_STATS", Kind::Any),
    (
        "OXE_NEMO_DENSE_QUANT",
        Kind::Word(&[
            "bf16",
            "q8_0",
            "q4_had",
            "q4_had_agg",
            "q4_had_k",
            "q45_had",
            "q45_had_v",
            "q4_had_head",
            "all_q4_head_q5",
            "kl_arbitrage",
        ]),
    ),
    (
        "OXE_NEMO_LAN_ADDR",
        Kind::Check(|v| {
            v.parse::<std::net::SocketAddr>()
                .ok()
                .filter(|a| a.port() != 0 && !a.ip().is_unspecified())
                .map(|_| ())
                .ok_or_else(|| "expected a concrete IP:port".into())
        }),
    ),
    ("OXE_FITQ_WY", Kind::Bool01),
    ("OXE_FITQ_Q8_ATTN", Kind::Bool01),
    ("OXE_FITQ_SPLIT_FQ6", Kind::Bool01),
    ("OXE_FITQ_DECODE_3WAY", Kind::Bool01),
    ("OXE_FITQ_NOCACHE", Kind::Bool01),
    ("OXE_MINI_METAL_UNRETAINED", Kind::Word(&["on", "off"])),
    ("OXE_FITQ_HOST_FQ6", Kind::Bool01),
    ("OXE_FITQ_PACK_MOE", Kind::Bool01),
    ("OXE_FITQ_PACK_HMX", Kind::Bool01),
    ("OXE_FITQ_MTP_KEY_EXACT_NPU", Kind::Bool01),
    ("OXE_NEMO_LAN_QUICKACK", Kind::Bool01),
    ("OXE_NEMO_LAN_BUSY_POLL_US", Kind::Uint(0, 100)),
    ("OXE_FORGE_DISPATCH", Kind::Word(&["off", "auto", "on"])),
    ("OXE_FORBID_FALLBACK", Kind::Bool01),
    ("OXE_OXS2_SPECULATOR", Kind::Any),
    ("OXE_HYDRA_CALIBRATE", Kind::Word(&["0", "1", "off", "on"])),
    ("OXE_FORGE_KERNELS", Kind::Word(&["on", "off"])),
    ("OXE_DRAFT_QUANT", Kind::Word(&["off", "fq3p5"])),
    ("OXE_FITQ2", Kind::Word(&["off", "auto", "on"])),
    ("OXE_MESH_DRAFTER", Kind::Any),
    ("OXE_MESH_CFG_PEER", Kind::Any),
    ("OXE_MESH_SERVE_DRAFT", Kind::Bool01),
    ("OXE_MESH_TRANSPORT", Kind::Word(&["tcp", "quic"])),
    ("OXE_EXPERT_SLRU", Kind::Bool01),
    ("OXE_HETERO_PREFILL", Kind::Word(&["off", "on"])),
    ("OXE_MESH_WAVEFRONT", Kind::Bool01),
    ("OXE_MESH_THUNDERBOLT_PREF", Kind::Bool01),
    ("OXE_NEMO_FLEET_SPEC_AHEAD", Kind::Bool01),
    (
        "OXE_NEMO_STQ_PATH",
        Kind::Check(|v| {
            if std::path::Path::new(v)
                .extension()
                .is_some_and(|s| s == "oxstq" || s == "oxq2h")
            {
                Ok(())
            } else {
                Err("expected a .oxq2h or .oxstq path".into())
            }
        }),
    ),
    ("OXE_HYPIC_STITCH", Kind::Word(&["off", "on", "0", "1"])),
    // Nano opens or creates this file. Relative paths and arbitrary extensions are valid.
    ("OXE_NEMO_PACK_CACHE", Kind::Any),
    ("OXE_NEMO_EAGLE3", Kind::Any),
    ("OXE_COMPANION_TTL_SECS", Kind::Uint(0, u64::MAX)),
    ("OXE_NEMO_KV_FP8", Kind::Bool01),
    ("OXE_KV_TQ4", Kind::Word(&["off", "on", "0", "1"])),
    ("OXE_AUTO_TUNE", Kind::Word(&["off", "auto"])),
    ("OXE_SHADOW_STRICT", Kind::Word(&["off", "auto", "on"])),
    ("OXE_SHARED_VERIFY", Kind::Word(&["off", "auto", "on"])),
    ("OXE_ELASTIC_MEM", Kind::Word(&["off", "auto", "on"])),
    ("OXE_ADAPTIVE_DRAFTER", Kind::Word(&["off", "auto", "on"])),
    ("OXE_HOT_REWIND_RING", Kind::Word(&["off", "auto", "on"])),
    ("OXE_HOT_REWIND_RING_MB", Kind::Uint(0, 2048)),
    ("OXE_SNAPSHOT_DELTA_ZSTD", Kind::Bool01),
    ("OXE_NEMO_RING", Kind::Word(&["defer", "sqpoll"])),
    ("OXE_VAE_VULKAN_ATTN", Kind::Bool01),
    (
        "OXE_KLEIN_VULKAN_ATTN",
        Kind::Word(&["f16", "f32", "chunk2", "chunk4"]),
    ),
    ("OXE_NEMO_STATS", Kind::Bool01),
    ("OXE_NEMO_ONLINE_DISTILL", ONLINE_MODE),
    ("OXE_QWEN4_ONLINE_DISTILL", ONLINE_MODE),
    ("OXE_QWEN4_ONLINE_DISTILL_INTERVAL", Kind::Uint(1, 65536)),
    ("OXE_NEMO_ONLINE_DISTILL_INTERVAL", Kind::Uint(1, 65536)),
    ("OXE_NEMO_ONLINE_DISTILL_SAVE", ONLINE_SAVE),
    ("OXE_QWEN4_ONLINE_DISTILL_SAVE", ONLINE_SAVE),
    ("OXE_NEMO_DRAFT_VOCAB", Kind::Uint(0, u64::MAX)),
    ("OXE_NEMO_LATIN_VOCAB_ONLY", Kind::Bool01),
    ("OXE_QWEN4_LATIN_VOCAB_ONLY", Kind::Bool01),
    ("OXE_NEMO_MTP_ADAPTIVE_VOCAB", Kind::Uint(0, u64::MAX)),
    ("OXE_NEMO_CURATED", Kind::Bool01),
    ("OXE_NEMO_LMHEAD_EARLY_DROP", Kind::Bool01),
    ("OXE_NEMO_VTCM_DRAFTER", VTCM_PACK),
    ("OXE_QWEN4_VTCM_DRAFTER", VTCM_PACK),
    ("OXE_NEMO_HMX_DSA", Kind::Bool01),
    ("OXE_NEMO_MAX_BATCH", Kind::Uint(1, 8)),
    ("OXE_NEMO_EXPERT_RENDEZVOUS", Kind::Bool01),
    ("OXE_QWEN4_HYBRID_COHORT", Kind::Bool01),
    ("OXE_EXPERT_RENDEZVOUS", Kind::Bool01),
    ("OXE_COHORT_KV_HYBRID", Kind::Bool01),
    (
        "OXN_NEMO_GDP_HVX",
        Kind::Word(&["off", "auto", "on", "prefill"]),
    ),
    ("OXE_NEMO_SPIN_POOL", Kind::Bool01),
    (
        "OXE_NEMO_METAL",
        Kind::Word(&["off", "auto", "on", "experimental"]),
    ),
    ("OXE_NEMO_METAL_ASYNC", Kind::Word(&["off", "on"])),
    ("OXE_NEMO_METAL_OXMX4Z", Kind::Bool01),
    ("OXE_NEMO_METAL_SPARSE_W2", Kind::Bool01),
    ("OXE_NEMO_METAL_SPECTRAL_W1", Kind::Word(&["0", "8", "16"])),
    ("OXE_METAL_BATCH_QSA", Kind::Word(&["0", "off", "1"])),
    ("OXE_MINI_METAL_PANEL8", Kind::Bool01),
    ("OXE_MINI_METAL_SPANS", Kind::Bool01),
    ("OXE_NEMO_METAL_BUCKETS", Kind::Bool01),
    ("OXE_MLX_EXPERT_BUCKETS", Kind::Bool01),
    ("OXE_MLX_DIRECT_AUDIT", Kind::Bool01),
    ("OXE_QWEN4_METAL_SWARM", Kind::Bool01),
    ("OXE_QWEN4_MULTI_BATCH", Kind::Bool01),
    (
        "OXE_MINI_METAL_DECODE",
        Kind::Word(&["on", "off", "0", "1"]),
    ),
    ("OXE_METAL_CHAIN", Kind::Word(&["off", "auto", "on"])),
    ("OXE_MINI_METAL_PRUNE", Kind::Word(&["on", "off"])),
    ("OXE_METAL_QWEN_FIXED_K", Kind::Word(&["on", "off"])),
    ("OXE_MINI_METAL_VERIFY", Kind::Word(&["on", "off", "0"])),
    ("OXE_METAL_Q6_PLANES_AUDIT", Kind::Bool01),
    ("OXE_NO_DIRECT_QGEMM", Kind::Bool01),
    ("OXE_NEMO_MXFP4_ZIP", Kind::Bool01),
    (
        "OXE_NEMO_MXFP4_HOT_UNPACKED_SLOTS",
        Kind::Uint(0, usize::MAX as u64),
    ),
    ("OXE_NEMO_W1_SIGMA_PRUNE", Kind::NonnegativeF32),
    ("OXE_NEMO_SLRU", Kind::Uint(0, 99)),
    ("OXE_NEMO_ROUTE_PREFETCH", Kind::Bool01),
    ("OXE_NEMO_SPECTRAL_W1", Kind::Word(&["0", "1", "8", "16"])),
    ("OXE_NEMO_REGISTERED_IO", Kind::Word(&["0", "1", "auto"])),
    ("OXE_NEMO_GDP_PREFIX", Kind::Bool01),
    (
        "OXE_NEMO_DRAFT_RESIDENT_K",
        Kind::Word(&[
            "off", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
        ]),
    ),
    ("OXE_NEMO_DRAFT_RAW", Kind::Bool01),
    ("OXE_NEMO_MISS_GATE", Kind::Word(&["off", "on", "auto"])),
    ("OXE_NEMO_MISS_GATE_MAX_COLD", Kind::Uint(0, 10)),
    ("OXE_NEMO_MTP_MAX_DEPTH", Kind::Uint(1, 7)),
    ("OXE_NEMO_SAM_MAX_DRAFT", Kind::Uint(0, u64::MAX)),
    ("OXE_NEMO_LAST_LAYER_TAIL", Kind::Bool01),
    // Off unless requested. Auto defers to explicit draft settings and memory admission.
    ("OXE_NEMO_MTP_COARSE2", Kind::Word(&["auto", "on", "off"])),
    ("OXE_NEMO_MTP_2BIT_SCREEN", Kind::Bool01),
    ("OXE_NEMO_MTP_STAGE1_K", Kind::Check(check_mtp_stage1_k)),
    ("OXE_NEMO_MTP_2BIT_K", Kind::Uint(8, 256)),
    ("OXE_NEMO_MTP_Q4", Kind::Bool01),
    ("OXE_NEMO_ROUTE_TRACE", Kind::Any),
    ("OXE_NEMO_PREFILL_BATCH", Kind::Uint(8, 4096)),
    ("OXE_NEMO_ATTN_PREFETCH", Kind::Word(&["auto", "on", "off"])),
    (
        "OXE_NEMO_ORACLE_PREFETCH",
        Kind::Word(&["auto", "on", "off"]),
    ),
    ("OXE_NEMO_ORACLE_HORIZON", Kind::Uint(1, 4)),
    (
        "OXE_QWEN4_ATTN_PREFETCH",
        Kind::Word(&["auto", "on", "off"]),
    ),
    (
        "OXE_QWEN4_VERIFY_HMX",
        Kind::Word(&["off", "auto", "on", "grouped"]),
    ),
    (
        "OXE_NEMO_EXPERT_OVERLAP",
        Kind::Word(&["0", "1", "auto", "true", "false", "on", "off"]),
    ),
    (
        "OXE_NEMO_HMX_PREFILL",
        Kind::Word(&["0", "false", "off", "1", "true", "on", "emu", "auto"]),
    ),
    ("OXE_NEMO_HMX_WIDE_KBLK", Kind::Word(&["0", "1"])),
    ("OXE_NEMO_HMX_2PASS", Kind::Word(&["0", "1"])),
    ("OXE_NEMO_MIXER_TILE", Kind::Word(&["512", "1024"])),
    ("OXE_NEMO_HMX_EXPERTS", Kind::Word(&["0", "1"])),
    (
        "OXN_W4A8_MOE",
        Kind::Word(&["off", "auto", "on", "0", "1", "true", "false"]),
    ),
    (
        "OXN_W8A8",
        Kind::Word(&[
            "off", "auto", "on", "0", "1", "true", "false", "2pass", "3pass", "nofwht",
        ]),
    ),
    (
        "OXN_NEMO_MXFP4_HMX",
        Kind::Check(|v| match v.to_ascii_lowercase().as_str() {
            "off" | "auto" | "on" => Ok(()),
            v if v
                .strip_prefix("slabs:")
                .or_else(|| v.strip_prefix("accum:"))
                .and_then(|n| n.parse::<usize>().ok())
                .is_some_and(|n| (1..=32).contains(&n)) =>
            {
                Ok(())
            }
            _ => Err("expected off|auto|on|slabs:1..32|accum:1..32".into()),
        }),
    ),
    ("OXE_NEMO_HMX_EXPERT_MIN_ROWS", Kind::Uint(64, u64::MAX)),
    ("OXE_NEMO_HMX_EXPERT_FRAC", Kind::Uint(1, 100)),
    ("OXE_NEMO_DRAFT_CONF", MTP_CONFIDENCE),
    ("OXE_NEMO_MTP_CONFIDENCE", MTP_CONFIDENCE),
    ("OXE_NEMO_THREADS", Kind::Uint(1, 64)),
    ("OXE_NEMO_IO_CPUS", Kind::Any),
    ("OXE_NEMO_PREFILL_IO_CPUS", Kind::Any),
    ("OXE_NEMO_DECODE_CORES", Kind::Any),
    ("OXE_THREADS", Kind::Uint(1, 64)),
    ("OXE_QWEN4_QUIET_PREFILL", Kind::Bool01),
    ("OXE_QWEN4_FUSE_ISB", Kind::Bool01),
    ("OXE_QWEN4_SPINS", Kind::Uint(0, 65536)),
    ("OXE_QWEN4_SYNC_BANKS", Kind::Bool01),
    ("OXE_QWEN4_VERIFY_DECODE_TEAM", Kind::Bool01),
    ("OXE_QWEN4_THREADS", Kind::Uint(1, 64)),
    ("OXE_QWEN4_DECODE_THREADS", Kind::Uint(1, 64)),
    ("OXE_NEMO_DECODE_THREADS", Kind::Uint(1, 64)),
    ("OXE_THERMAL_PACE", Kind::Word(&["auto", "on", "off"])),
    ("OXE_THERMAL_PI_TARGET_C", Kind::Uint(55, 78)),
    ("OXE_PF_TILES", Kind::Mask(PF_TILES_KNOWN)),
    ("OXE_VL", Kind::Mask(VL_KNOWN)),
    ("OXE_PF_GROUP", Kind::Uint(0, 16)),
    ("OXE_PF_GROUP_T1", Kind::Uint(0, u64::MAX - 1)),
    ("OXE_PF_GROUP_T2", Kind::Uint(0, u64::MAX - 1)),
    ("OXE_PF_GROUP_UNALIGNED", Kind::Bool01),
    ("OXE_PF_MMID_MIN", Kind::Uint(0, 64)),
    ("OXE_PF_ATTN_PB", Kind::Uint(1, 1 << 20)),
    // Wave 10 Hexagon v73 HMX FlashAttention-2 (`OXN_OP_ATTN = 19`)
    (
        "OXE_NPU_ATTN",
        Kind::Word(&[
            "auto", "hybrid", "only", "hmx", "npu", "off", "0", "false", "no",
        ]),
    ),
    ("OXE_NPU_ATTN_HYBRID_GPU_PERMILLE", Kind::Uint(0, 1000)),
    ("OXE_NPU_ATTN_HYBRID_UA_GPU_PERMILLE", Kind::Uint(0, 1000)),
    ("OXE_NPU_ATTN_HYBRID_CPU_PERMILLE", Kind::Uint(0, 1000)),
    // v0.1.3 PREFILL-POLICY: prefill attention mode and what `auto` resolves to
    (
        "OXE_PF_ATTN",
        Kind::Word(&["auto", "tiled", "fa2", "fa2x", "pfg", ""]),
    ),
    (
        "OXE_PF_ATTN_AUTO_KERNEL",
        Kind::Word(&["fa2", "fa2x", "pfg"]),
    ),
    // v0.1.4 PFG: pfg kernel parameters (an invalid combination warns in the engine and keeps
    // the defaults)
    (
        "OXE_PF_PFG_FOLD",
        Kind::Word(&["16", "32", "16:16", "16:32", "32:16", "32:32"]),
    ),
    ("OXE_PF_PFG_CH", Kind::Uint(32, 256)),
    ("OXE_PF_PFG_TB", Kind::Word(&["8", "16", "32"])),
    ("OXE_PF_PFG_MK", Kind::Word(&["ld1r", "elem"])),
    ("OXE_PF_ATTN_AUTO_MIN_KV", Kind::Any),
    // v0.2.0: the MTP acceptance guard (`mtp_guard::parse`)
    ("OXE_MTP_TREE", Kind::Check(check_mtp_tree)),
    ("OXE_MTP_TREE_RESIDENT", Kind::Bool01),
    ("OXE_MTP_TREE_TRACE", Kind::Any),
    ("OXE_MTP_GUARD", Kind::Check(check_mtp_guard)),
    ("OXE_SMALL_PREFILL", Kind::Uint(0, u64::MAX)),
    (
        "OXE_KV_TYPE",
        Kind::Word(&["f16", "k8", "v8", "kv8", "q8_0", "k8v4", "q4_0", "tq4"]),
    ),
    (
        "OXE_KV8_PV",
        Kind::Word(&["fast", "ref", "i16", "int16", "i8", "int8"]),
    ),
    ("OXE_KV8_FUSED", Kind::Bool01),
    ("OXE_KV_VPAD", Kind::Uint(0, 4096)),
    ("OXE_ATTN", Kind::Word(&["tiled", "fused", "legacy"])),
    ("OXE_ATTN_TILED_MIN_KV", Kind::Uint(0, u64::MAX)),
    ("OXE_ATTN_FUSED_CH", Kind::Uint(128, 4096)),
    ("OXE_DEC_ATTN_PAD", Kind::Bool01),
    ("OXE_DEC_FUSED_DN", Kind::Bool01),
    ("OXE_MOE_FUSED", Kind::Bool01),
    (
        "OXE_MOE_UNION_BUDGET",
        Kind::Word(&["off", "on", "0", "1", "16", "17", "18", "19", "20"]),
    ),
    ("OXE_CPM5_OXQ2H_PATH", Kind::Any),
    ("OXE_CPM5_OXQ2H_PANEL", Kind::Word(&["on", "off", "1", "0"])),
    ("OXE_VERIFY_PANELS", Kind::Bool01),
    ("OXE_PLANE_V2", Kind::Bool01),
    ("OXE_SINGLETON_GEMV", Kind::Bool01),
    ("OXE_GDN_WIDE", Kind::Bool01),
    ("OXE_GDN_WY_CHUNK", Kind::Word(&["32", "64"])),
    ("OXE_GDN_PAIRED_GRAM", Kind::Bool01),
    ("OXE_NPU_MOE_UNSPLIT", Kind::Bool01),
    ("OXE_NPU_EARLY_STREAM", Kind::Bool01),
    ("OXE_NPU_MOE_YCOL", Kind::Word(&["auto", "0", "1"])),
    ("OXE_NPU_MOE_VERIFY", Kind::Bool01),
    ("OXE_NPU_FULL_HOT", Kind::Bool01),
    ("OXE_NPU_RESIDENT_MOE", Kind::Bool01),
    ("OXE_NPU_TRIPLE_MOE", Kind::Bool01),
    ("OXE_QWEN4_OXQ2H_SKIP_R4", Kind::Word(&["auto", "0", "1"])),
    (
        "OXE_QWEN4_OXQ2H",
        Kind::Check(|v| {
            if v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("auto")
                || std::path::Path::new(v).file_name().is_some()
                    && (v.contains('/') || v.contains('.'))
            {
                Ok(())
            } else {
                Err("expected off, auto or a sidecar path".into())
            }
        }),
    ),
    ("OXE_QWEN4_STQ", Kind::Word(&["auto", "on", "off"])),
    ("OXE_QWEN4_STQ_PATH", QWEN4_STQ),
    ("OXE_QWEN4_STQ_SIDECAR", QWEN4_STQ),
    ("OXE_QWEN4_PROFILE", Kind::Bool01),
    ("OXE_SPIRV_RESIDENT", Kind::Bool01),
    ("OXE_EV_DEPTH", Kind::Bool01),
    ("OXE_IDLE_SPIN_US", Kind::Uint(0, 10_000_000)),
    (
        "OXE_IDEOGRAM_W8",
        Kind::Word(&[
            "128",
            "512",
            "certified",
            "512-fwht",
            "256-cert",
            "512-cert",
        ]),
    ),
    ("OXE_KLEIN_CERTIFIED", Kind::Bool01),
    ("OXE_IDEOGRAM_PDS", Kind::Uint(1, 4)),
    ("OXE_IDEOGRAM_EARLY_RAS", Kind::Bool01),
    ("OXE_IDEOGRAM_SWIGLU", Kind::Bool01),
    ("OXE_IDEOGRAM_RAM_CACHE", Kind::Bool01),
    ("OXE_IDEOGRAM_ATTN", Kind::Bool01),
    ("OXE_IMAGE_HMX_FAST_EXP", Kind::Bool01),
    ("OXE_KLEIN_FBC", Kind::NonnegativeF32),
    ("OXE_KLEIN_ATTN", Kind::Word(&["0", "1", "f16"])),
    ("OXE_KLEIN_SWIGLU", Kind::Bool01),
    ("OXE_KLEIN_SELECTIVE", Kind::Bool01),
    ("OXE_KLEIN_METAL", Kind::Word(&["0", "1", "resident"])),
    (
        "OXE_VAE_HMX",
        Kind::Word(&["0", "off", "1", "resnet", "hvx", "fused", "graph"]),
    ),
    ("OXE_VAE_I8_ATTN", Kind::Bool01),
    ("OXE_VAE_VULKAN", Kind::Bool01),
    ("OXE_IMAGE_THREADS", Kind::Uint(1, 16)),
    ("OXE_IMAGE_STREAM", Kind::Bool01),
    ("OXE_IMAGE_PROFILE", Kind::Bool01),
    ("OXE_VAE_STREAM", Kind::Bool01),
    ("OXE_IDEOGRAM_FAST_EXP", Kind::Bool01),
    ("OXE_KLEIN_REQUIRE_HMX", Kind::Bool01),
    (
        "OXE_IDEOGRAM_LARGE_SLABS",
        Kind::Word(&["0", "1", "256", "512"]),
    ),
    ("OXE_IMAGE_VULKAN", Kind::Word(&["auto", "on", "off"])),
    (
        "OXE_TE_BACKEND",
        Kind::Word(&["cpu-f32", "cpu-q8", "cpu-ggml", "adreno", "npu"]),
    ),
    ("OXE_MTP_DRAFT_K", Kind::Uint(1, u64::MAX)),
    ("OXE_OXE2_SIDECAR", Kind::Word(&["auto", "on", "off"])),
    // Keep validation and the supervised launch contract independent of the
    // build host. The selected engine gates execution on the actual device.
    ("OXE_METAL_PREFILL", Kind::Bool01),
    ("OXE_SME2_ROUTERS", Kind::Bool01),
    ("OXE_SILICON_ROUTER", Kind::Word(&["auto", "strict", "off"])),
    ("OXE_METAL_RESIDENT", Kind::Bool01),
    ("OXE_METAL_LAYER_STREAM", Kind::Bool01),
    (
        "OXE_METAL_RESIDENT_PROFILE",
        Kind::Word(&["0", "1", "wall", "decode"]),
    ),
    ("OXE_METAL_WY_AUDIT", Kind::Bool01),
    ("OXE_METAL_QWEN_PREFILL", Kind::Bool01),
    ("OXE_METAL_QWEN_STEP", Kind::Bool01),
    ("OXE_METAL_MMA_PREFILL", Kind::Word(&["auto", "on", "off"])),
    ("OXE_METAL_MOE_TILES", Kind::Bool01),
    ("OXE_METAL_PLE_ASYNC_L0", Kind::Bool01),
    ("OXE_METAL_HEAD_EARLY_STOP", Kind::Bool01),
    (
        "OXE_QWEN4_PLE_PERSIST_CACHE_MB",
        Kind::Uint(0, u32::MAX as u64),
    ),
    ("OXE_QWEN4_PLE_PACKED", Kind::Word(&["auto", "on", "off"])),
    ("OXE_METAL_CONC", Kind::Word(&["off", "auto", "on"])),
    ("OXE_METAL_RESIDENT_KV", Kind::Word(&["off", "on"])),
    ("OXE_METAL_ACTIVITY", Kind::Word(&["off", "on"])),
    ("OXE_METAL_GPU_CHAIN", Kind::Word(&["off", "auto", "on"])),
    ("OXE_METAL_GDN_CONV_FUSE", Kind::Word(&["off", "on"])),
    ("OXE_METAL_DENSE8", Kind::Word(&["off", "on"])),
    ("OXE_METAL_KLEIN64", Kind::Word(&["off", "on"])),
    (
        "OXE_MTP_EARLY_STOP",
        Kind::Word(&["off", "auto", "on", "low", "medium", "high"]),
    ),
    ("OXE_METAL_QWEN_PLE", Kind::Bool01),
    (
        "OXE_METAL_STEP_PROFILE",
        Kind::Word(&["0", "1", "isolated", "host"]),
    ),
    (
        "OXE_METAL_STEP_SCHEDULE",
        Kind::Word(&["default", "fused", "single", "serial"]),
    ),
    (
        "OXE_METAL_STEP_TILES",
        Kind::Word(&["0", "off", "auto", "1"]),
    ),
    ("OXE_METAL_HEAD_AUDIT", Kind::Bool01),
    ("OXE_METAL_KV_Q8_SELF", Kind::Bool01),
    ("OXE_METAL_LONG_CHAIN_SEGMENT", Kind::Bool01),
    ("OXE_TURN_STATE_LADDER", Kind::Bool01),
    ("OXE_TURN_STATE_LADDER_MB", Kind::Uint(0, u32::MAX as u64)),
    ("OXE_METAL_QWEN_LONG", Kind::Bool01),
    ("OXE_METAL_SLRU_MB", Kind::Uint(0, u32::MAX as u64)),
    ("OXE_METAL_QWEN_WINDOW", Kind::Bool01),
    ("OXE_METAL_GROUPED_AUDIT", Kind::Bool01),
    (
        "OXE_METAL",
        Kind::Word(&["auto", "off", "on", "sme", "0", "1", "true", "false"]),
    ),
    ("OXE_WEIGHTS", Kind::Word(&["file", "anon"])),
    ("OXE_THP_COLLAPSE", Kind::Word(&["auto", "on", "off"])),
    ("OXE_WEIGHTS_BACKING", Kind::Word(&["file", "anon"])),
    ("OXE_THP", Kind::Bool01),
    (
        "OXE_ECHO",
        Kind::Word(&["0", "1", "on", "off", "true", "false", "yes", "no"]),
    ),
    ("OXE_ECHO_MAX_TOKENS", Kind::Uint(0, u64::MAX)),
    ("OXE_ECHO_TTL_SECS", Kind::Uint(0, u64::MAX)),
    ("OXE_STREAM_STALL_SECS", Kind::PosFloat),
    // v0.1.3 LONG-APPEND: SSE comment interval during queue wait / prefill (0 = off)
    ("OXE_SSE_KEEPALIVE_SECS", Kind::Any),
    ("OXE_DEFAULT_MAX_TOKENS", Kind::Uint(0, 1 << 30)),
    // v0.2.0 fair time-slicing between generations (fair.rs; 0 = off)
    ("OXE_FAIR_QUANTUM_MS", Kind::Uint(0, 600_000)),
    // Continuous multi-slot HTTP admission
    ("OXE_EXACT_MEMO", Kind::Word(&["off", "on"])),
    ("OXE_PACKED_PREFILL", Kind::Bool01),
    ("OXE_ADAPTIVE_BATCH", Kind::Bool01),
    ("OXE_BATCH_PROFILE", Kind::Bool01),
    ("OXE_BATCH_NPU", Kind::Word(&["auto", "on", "off"])),
    ("OXE_BATCH_CPU_QKV", Kind::Bool01),
    ("OXE_NPU_VERIFY_TILES", Kind::Bool01),
    ("OXE_HTTP_BATCH", Kind::Word(&["auto", "on", "off"])),
    ("OXE_QUANTUM_FORK", Kind::Word(&["auto", "on", "off"])),
    ("OXE_BATCH_SPEC", Kind::Word(&["auto", "on", "off"])),
    ("OXE_HTTP_BATCH_US", Kind::Uint(0, 250)),
    ("OXE_BATCH_MAX_SEQS", Kind::Check(check_batch_max_seqs)),
    ("OXE_PREFILL_QUIET", Kind::Bool01),
    ("OXE_TIMING_DIAG_WARMUP", Kind::Uint(0, u64::MAX)),
    // Flash (lane G v0.1.3): F123 hot-resident protection in batched prefill ops (default off)
    ("OXE_FLASH_PF_PROTECT_HOT", Kind::Bool01),
    // Qwen4 prefill: two-microbatch CPU<->HMX pipelining (default on when NPU prefill active)
    ("OXE_DUAL_MICROBATCH", Kind::Bool01),
    (
        "OXE_QSA_EXACT_PRUNE",
        Kind::Word(&["auto", "1", "0", "off"]),
    ),
    (
        "OXE_GDN_DELTA_REPLAY",
        Kind::Word(&["auto", "defer", "1", "0", "off"]),
    ),
    ("OXE_COW_PREFIX_POOL_MB", Kind::Uint(0, u64::MAX)),
    // v0.5.0 Qwen4 / MiniCPM5 / NPU / Vulkan / Speculative / Memory switches
    ("OXE_ATTN_FUSED_1LANE_MIN_KV", Kind::Any),
    ("OXE_ATTN_FUSED_MIN_KV", Kind::Any),
    ("OXE_ATTN_OUT", Kind::Word(&["legacy", "pb"])),
    ("OXE_ATTN_OUT_FUSED", Kind::Any),
    ("OXE_CLUSTER_STRIDE", Kind::Any),
    ("OXE_CPU_AVOID_IRQ0", Kind::Word(&["on", "off", "0"])),
    ("OXE_ALLOW_CPU0", Kind::Bool01),
    ("OXE_QWEN4_EXPERT_LIMIT_MIB", Kind::Uint(0, u64::MAX >> 20)),
    ("OXE_DECODE_CPUS", Kind::Any),
    ("OXE_PLANE_HEAD_THP", Kind::Word(&["on", "off"])),
    ("OXE_SPIN_CAP", Kind::Uint(0, 1_000_000)),
    ("OXE_W14_RANGE", Kind::Word(&["on", "off"])),
    ("OXE_DFLASH2_CAUSAL", Kind::Any),
    ("OXE_DFLASH2_CONF_THRESH", MTP_CONFIDENCE),
    ("OXE_DFLASH2_HOT_PREFIX", Kind::Any),
    ("OXE_DFLASH2_HYBRID_TREE", Kind::Any),
    (
        "OXE_DFLASH2_MAX_CTX",
        Kind::Check(|v| {
            if v.eq_ignore_ascii_case("unlimited") || v.parse::<usize>().is_ok() {
                Ok(())
            } else {
                Err("expected a context length, 0 or unlimited".into())
            }
        }),
    ),
    ("OXE_DFLASH2_MODEL", Kind::Any),
    ("OXE_DFLASH2_MTP_CASCADE", Kind::Bool01),
    ("OXE_ANE", Kind::Word(&["0", "off", "1", "on", "auto"])),
    ("OXE_DFLASH2_QUANT", Kind::Any),
    ("OXE_DFLASH2_ROPE", Kind::Any),
    ("OXE_DFLASH2_TAP_FEATURE", Kind::Any),
    ("OXE_DFLASH2_TREE", Kind::Any),
    ("OXE_DFLASH2_TREE_TAU", Kind::Any),
    ("OXE_DFLASH2_TREE_TAU_STOP", Kind::Any),
    ("OXE_DFLASH2_VOCAB", Kind::Any),
    ("OXE_DIRECT_NPU_ACT", Kind::Any),
    ("OXE_DSPARK_CONF_MODE", Kind::Any),
    ("OXE_DSPARK_CONF_THRESH", Kind::Any),
    ("OXE_DSPARK_DEFER_PREFILL", Kind::Any),
    ("OXE_DSPARK_DRAFT_VOCAB", Kind::Any),
    ("OXE_DSPARK_GEMM_MODE", Kind::Any),
    ("OXE_DSPARK_LOG", Kind::Any),
    ("OXE_DSPARK_MARKOV", Kind::Any),
    ("OXE_DSPARK_MAX_CTX", Kind::Any),
    ("OXE_DSPARK_MODEL", Kind::Any),
    ("OXE_DSPARK_OPT_STOP", Kind::Any),
    ("OXE_DSPARK_PROF", Kind::Any),
    ("OXE_DSPARK_QUANT", Kind::Any),
    ("OXE_DSPARK_HYDRA", Kind::Word(&["auto", "off", "trace"])),
    ("OXE_DSPARK_SAM", Kind::Any),
    ("OXE_DSPARK_UNION_GATE", Kind::Bool01),
    ("OXE_DSPARK_TRACE", Kind::Any),
    ("OXE_DSPARK_TREE", Kind::Any),
    (
        "OXE_EPISODIC_DRAFT",
        Kind::Word(&["auto", "on", "off", "1", "0", "true", "false", "yes", "no"]),
    ),
    ("OXE_NANBEIGE_SPEC", Kind::Any),
    ("OXE_NANBEIGE_SPLIT_VERIFY", Kind::Any),
    ("OXE_SAM_TREE_MIN_MATCH", Kind::Any),
    ("OXE_VK_ZEROCOPY", Kind::Any),
    ("OXE_W4A8_HOST_BANK_MB", Kind::Any),
    ("OXE_TOOL_ESCAPE_SAM", Kind::BoolDefaultOn),
    ("OXE_TOOL_SCHEMA_SPEC", Kind::BoolDefaultOn),
    ("OXE_COMPILER_ORACLE", Kind::Bool01),
    ("OXE_FUTURE_TURN", Kind::Bool01),
    ("OXE_FUTURE_TURN_ROOT", Kind::Any),
    ("OXE_WORKSPACE_SAM", Kind::Any),
    ("OXE_ONLINE_FAST_WEIGHTS", Kind::Bool01),
    ("OXE_ASYNC_DRAFT_OVERLAP", Kind::Bool01),
    ("OXE_ECHO_COMPACT_BYTES", Kind::Any),
    ("OXE_EX_POOL", Kind::Any),
    ("OXE_KV_V_THP", Kind::Any),
    ("OXE_LOOKUP_LANES", Kind::Any),
    ("OXE_REJECT_WITNESS", Kind::Word(&["auto", "on", "off"])),
    ("OXE_ROUTER_PACKED_F32", Kind::Bool01),
    ("OXE_ROUTER_SHARED", Kind::Bool01),
    ("OXE_ROUTE_FOREST", Kind::Word(&["auto", "on", "off"])),
    ("OXE_MID_VERIFY_DROP", Kind::Any),
    ("OXE_LUT4_PAIRED", Kind::Bool01),
    ("OXE_MOE_MULTIWAVE", Kind::Any),
    ("OXE_NPU_CAL_DYN", Kind::Any),
    ("OXE_NPU_DENSE_PCT", Kind::Any),
    ("OXE_NPU_HC_OUT_ACT", Kind::Any),
    ("OXE_NPU_HC_PRE_GATED", Kind::Any),
    ("OXE_NPU_MOE", Kind::Any),
    ("OXE_NPU_MOE_PCT", Kind::Any),
    ("OXE_NPU_SHEXP_CHAIN", Kind::Any),
    (
        "OXE_NPU_STRICT",
        Kind::Word(&["0", "1", "on", "off", "true", "false", "yes", "no"]),
    ),
    ("OXE_NPU_VERIFY", Kind::Any),
    ("OXE_PF_ATTN_THREADS", Kind::Any),
    ("OXE_PF_FA2X_CH", Kind::Any),
    ("OXE_PF_FA2X_FOLD", Kind::Any),
    ("OXE_PF_GROUP_T", Kind::Any),
    ("OXE_PF_TRACE", Kind::Any),
    ("OXE_PLE_CACHE_MB", Kind::Any),
    ("OXE_PLE_IO", Kind::Any),
    ("OXE_PREFILL_EX_RUN", Kind::Any),
    ("OXE_PREFILL_SCHED_INV", Kind::Any),
    ("OXE_PREWARM", Kind::Any),
    ("OXE_QSA_UNION", Kind::Any),
    ("OXE_QSA_VERIFY_UNION", Kind::Any),
    ("OXE_QWEN4_COLD_VAULT", Kind::Word(&["auto", "on", "off"])),
    ("OXE_QWEN4_KV_PAGE_DIR", Kind::Any),
    ("OXE_QWEN4_LAST_LAYER_TAIL", Kind::Bool01),
    ("OXE_QWEN4_MTP_2BIT_SCREEN", Kind::Bool01),
    ("OXE_QWEN4_MTP_2BIT_K", Kind::Uint(8, 128)),
    ("OXE_QWEN4_MTP_TAIL", Kind::Bool01),
    ("OXE_QWEN4_MTP_VOCAB", Kind::Any),
    ("OXE_QWEN4_NVME_KV", Kind::Any),
    ("OXE_QWEN4_NVME_KV_CACHE_MB", Kind::Any),
    ("OXE_ROUTE_REPAIR", Kind::Word(&["auto", "0", "1"])),
    ("OXE_SPEC_TREE", Kind::Word(&["auto", "on", "off"])),
    ("OXE_SPEC_HORIZON", Kind::Word(&["auto", "0", "1"])),
    ("OXE_SPEC_SERIES", Kind::Bool01),
    (
        "OXE_SPEC_2BLOCK",
        Kind::Word(&["0", "1", "true", "false", "yes", "no", "on", "off"]),
    ),
    ("OXE_SPEC_COPYRO", Kind::Any),
    ("OXE_STATE_BUDGET_SCOPE", Kind::Any),
    ("OXE_STRICT_T1_TAIL", Kind::Any),
    // v0.5.19 `:turbo`-only Skip-Token MoE prefill (`auto|off|<keep_pct>` in 1..=99)
    (
        "OXE_TURBO_PYRAMID_MASS",
        Kind::Check(check_turbo_pyramid_mass),
    ),
    ("OXE_TURBO_SKIP_MOE", Kind::Check(check_turbo_skip_moe)),
    ("OXE_URING_SQPOLL", Kind::Any),
    ("OXE_VK_ATTN", Kind::Any),
    ("OXE_VK_ATTN_F16", Kind::Word(&["0", "1"])),
    ("OXE_VK_VERIFY", Kind::Any),
    ("OXE_VK_DUAL_UA_PERMILLE", Kind::Any),
    ("OXE_VK_DUAL_UB_PERMILLE", Kind::Any),
    ("OXE_VK_QSA", Kind::Any),
    ("OXE_VK_QSA_ASYNC", Kind::Any),
    ("OXE_MLOCK", Kind::Any),
    ("OXE_ATTN_STATS", Kind::Any),
    ("OXE_TIMING_DIAG", Kind::Any),
    // Shared by the suffix helper and Hyperdrive (including Qwen4 gate and head tiles).
    // Only attended "on" dispatches target tiles. Audit checks every tile.
    ("OXE_TRIFORCE_QUEST", Kind::Bool01),
    ("OXE_TRIPLE_AUDIT", Kind::Bool01),
    ("OXE_TRIPLE_SILICON", Kind::Word(&["auto", "on", "off"])),
    ("OXE_MTP_TRACE", Kind::Any),
    ("OXE_MTP_LOG", Kind::Any),
    ("OXE_MTP_FROM", Kind::Any),
    ("OXE_MTP_DRAFT_VOCAB", Kind::Any),
    ("OXE_SERVER_LEGACY", Kind::Any),
    ("OXE_KV", Kind::Any),
    (
        "OXE_QWEN4_MAX_SLOTS",
        Kind::Word(&["auto", "1", "2", "3", "4", "5", "6", "7", "8"]),
    ),
    (
        "OXE_QWEN4_TURBO_GAP_LOCK",
        Kind::Check(|s| {
            let max = crate::engine::FastConfig::default_turbo().gap_lock;
            if s.parse::<f32>().is_ok_and(|x| x > 0. && x < max) {
                Ok(())
            } else {
                Err(format!("expected a positive gap below {max}"))
            }
        }),
    ),
    ("OXE_COHORT_KV", Kind::Word(&["0", "1", "auto"])),
    ("OXE_LLM_VULKAN", Kind::Word(&["auto", "on", "off"])),
    ("OXE_NEMO_EARLY_SLAB_IO", Kind::Word(&["0", "1", "auto"])),
    ("OXE_VDRAFT_ASYNC", Kind::Bool01),
    ("OXE_MINI_METAL_DSPARK", Kind::Word(&["on", "off", "0"])),
    ("OXE_MINI_METAL_FLASH", Kind::Word(&["on", "off", "0"])),
    ("OXE_ADAPTIVE_MOE_SPEC", Kind::Any),
    // additional runtime controls (tests, benches and build scripts live in LOCAL below)
    ("OXE_ANE_IMAGE_FFN", Kind::Bool01),
    ("OXE_ANE_PREFILL", Kind::Bool01),
    ("OXE_ATTN_F16_FUSED", Kind::Word(&["auto", "on", "off"])),
    ("OXE_CONSTRAINED_ROWS", Kind::Uint(0, 2048)),
    ("OXE_CONSTRAINED_TREE", Kind::Word(&["auto", "on", "off"])),
    ("OXE_CPM5_FUSED_NORM", Kind::Word(&["on", "off"])),
    ("OXE_CPM5_MEGAKERNEL", Kind::Word(&["on", "off"])),
    ("OXE_CPM5_OXQ3P_PATH", Kind::Any),
    ("OXE_CPM5_VTCM_DRAFT", Kind::Any),
    ("OXE_DFLASH_NPU", Kind::Any),
    ("OXE_DSPARK_VECTOR_EXP", Kind::Bool01),
    ("OXE_DUO_ATTN", Kind::Any),
    (
        "OXE_DYNAMIC_TILES",
        Kind::Word(&["auto", "off", "on", "64", "128", "256"]),
    ),
    ("OXE_EXACT_DELTA", Kind::Bool01),
    ("OXE_EXPERT_THP_ARENA", Kind::Word(&["on", "off"])),
    ("OXE_FISH_Q4", Kind::Bool01),
    ("OXE_HMX_CERT_INT", Kind::Any),
    ("OXE_IDEOGRAM_CACHE", Kind::Any),
    ("OXE_IDEOGRAM_EMBEDDINGS", Kind::Any),
    ("OXE_IMAGE_MIXED", Kind::Any),
    ("OXE_JSON_FF", Kind::Any),
    ("OXE_KLEIN_CPU_ROWS_PCT", Kind::Any),
    ("OXE_KLEIN_FULL_HMX", Kind::Any),
    ("OXE_KLEIN_WEIGHT_OUTER", Kind::Any),
    ("OXE_KV8_PV_MODE", Kind::Any),
    ("OXE_LOWRANK_COLD_EXPERTS", Kind::Any),
    ("OXE_M2_ANE_DRAFT", Kind::Bool01),
    ("OXE_M2_REPLAY_K14", Kind::Bool01),
    ("OXE_METAL_CERT_HEAD", Kind::Word(&["on", "off"])),
    ("OXE_METAL_ROUTED", Kind::Bool01),
    ("OXE_METAL_TOPK", Kind::Bool01),
    ("OXE_MINI_WARM_DENSE", Kind::Bool01),
    ("OXE_MOE_CLUSTER_LOCAL", Kind::Word(&["on", "off"])),
    ("OXE_MOE_CLUSTER_STEAL", Kind::Any),
    ("OXE_MOE_SPEC_ADAPTIVE", Kind::Any),
    ("OXE_MOE_SPEC_CORE", Kind::Uint(12, 16)),
    ("OXE_MOE_SPLIT_WAVE2", Kind::Word(&["auto", "on", "off"])),
    ("OXE_NEMO_CYCLE_COPY", Kind::Any),
    ("OXE_NEMO_FLEET_OWNERSHIP", Kind::Any),
    ("OXE_NEMO_FLEET_STAGGER", Kind::Bool01),
    ("OXE_NEMO_HOT_SLABS", Kind::Bool01),
    ("OXE_NEMO_METAL_DSA", Kind::Word(&["off", "verify"])),
    ("OXE_NEMO_METAL_STQ", Kind::Bool01),
    ("OXE_NEMO_MTP_SLOTS", Kind::Any),
    ("OXE_NEMO_ORACLE_GATE", Kind::Any),
    ("OXE_NEMO_PACK_CACHE_BUILD", Kind::Any),
    (
        "OXE_NEMO_PACK_VERIFY",
        Kind::Word(&["fast", "crc32", "full"]),
    ),
    ("OXE_NEMO_PROTECT_QUARTER", Kind::Bool01),
    ("OXE_NEMO_STATE_CACHE_MAX_MB", Kind::Uint(0, u64::MAX)),
    ("OXE_NEMO_STATE_CHECKPOINT_STRIDE", Kind::Uint(0, u64::MAX)),
    ("OXE_NEMO_STATE_DIR", Kind::Any),
    (
        "OXE_NPU_DENSE_Q6K_MOE",
        Kind::Word(&["1", "0", "true", "false", "on", "off"]),
    ),
    ("OXE_PLANE_HEAD", Kind::Any),
    ("OXE_PLANE_HEAD_3BIT", Kind::Word(&["on", "off"])),
    ("OXE_PLD_PLUS", Kind::Word(&["on", "off"])),
    ("OXE_Q4K_PAIR", Kind::Word(&["on", "off"])),
    ("OXE_QSA_PROGRESSIVE", Kind::Bool01),
    ("OXE_REPOSAM", Kind::Word(&["on", "off"])),
    ("OXE_TRIPLE_GPU", Kind::Word(&["auto", "staged", "f16"])),
    ("OXN_ATTENDED", Kind::Any),
    ("OXN_DEVICE_SESSIONS", Kind::Uint(1, 8)),
    ("OXN_DOORBELL", Kind::Word(&["auto", "off", "on"])),
    ("OXN_POLL_MODE", Kind::Uint(0, u64::MAX)),
    ("OXN_WAIT_SPINS", Kind::Uint(1, 65536)),
    ("OXN_WAVE16_PASS", Kind::Word(&["auto", "on", "off"])),
    ("OXN_WAVE18_FFN", Kind::Bool01),
    ("OXN_WAVE18_READY", Kind::Bool01),
];

/// Direct server credentials, cache identity overrides, build and test controls
/// are recognized for diagnostics but never inherited by supervised engines.
const LOCAL: &[&str] = &[
    "OXE_ASM_KERNELS",
    "OXE_AUDIO_EXCLUSIVE",
    "OXE_DESKTOP_RECLAIM",
    "OXE_CHANNEL",
    "OXE_CLANG_THINLTO",
    "OXE_CLUSTER_GATE_URL",
    "OXE_CLUSTER_IROH_KEY",
    "OXE_CLUSTER_IROH_LOCAL",
    "OXE_CLUSTER_JOIN_KEY_FILE",
    "OXE_CLUSTER_RELAY_URL",
    "OXE_C_TARGET_CPU",
    "OXE_FORGE_PROFILE",
    "OXE_MODELS_DIR",
    "OXE_MODEL_DIR",
    "OXE_QSA_REPLAY",
    "OXE_TEST_QWEN4_REPLAY",
    "OXE_UPDATE_BASE_URL",
    "OXE_UPDATE_CHANNEL",
    "OXE_VULKAN_QWEN_STEP",
    "OXE_WITH_MODEL",
    "OXN_Q4K_HMX",
    "OXN_W13A_CHECK_REF",
    "OXN_W13A_DUMP_REF",
    "OXE_MESH_SECRET",
    "OXE_API_KEY",
    "OXE_API_KEY_FILE",
    "OXE_FUZZ_RECORDING",
    "OXE_GIT_COMMIT",
    "OXE_INT8_GEMM_CFLAGS",
    "OXE_KBENCH_CASES",
    "OXE_KBENCH_CH",
    "OXE_KBENCH_CPUS",
    "OXE_KBENCH_CTX",
    "OXE_KBENCH_LAYERS",
    "OXE_KBENCH_REPS",
    "OXE_KBENCH_THREADS",
    "OXE_KERNEL_CFLAGS",
    "OXE_MINI_OUT",
    "OXE_MODEL_ORNITH",
    "OXE_MODEL_QWEN36",
    "OXE_MODEL_QWEN4",
    "OXE_MODEL_SHA256",
    "OXE_NPU_TEST_GGUF",
    "OXE_NUMERICS_GOLDEN_UNLISTED",
    "OXE_SCHED_EPIPE_CHILD",
    "OXE_SCHED_PANIC_CHILD",
    "OXE_SERVE_FAKE_MEMORY",
    "OXE_SKIP_PLAIN",
    "OXE_TEST_CPUS",
    "OXE_TEST_CTX",
    "OXE_TEST_DSPARK_GGUF",
    "OXE_TEST_DRAFT",
    "OXE_TEST_MODEL",
    "OXE_TEST_MTP",
    "OXE_TEST_NGEN",
    "OXE_TEST_N_GEN",
    "OXE_TEST_TARGET_GGUF",
    "OXE_TEST_THREADS",
    "OXE_TOKENIZER_GGUF",
    "OXI_NOISE_DUMPS",
    "OXI_PE_HANDOFFS",
    "OXI_VAE_FIXTURE_1024",
    "OXI_DIT_TOKENS",
    "OXI_DIT_TUNE",
];

/// The launcher inherits only these exact names, never arbitrary prefixes.
pub fn runtime_keys() -> impl Iterator<Item = &'static str> {
    KNOWN.iter().map(|&(key, _)| key)
}

fn check_mtp_stage1_k(v: &str) -> Result<(), String> {
    let trimmed = v.trim();
    if trimmed.eq_ignore_ascii_case("off") {
        return Ok(());
    }
    match trimmed.parse::<usize>() {
        Ok(k) if (32..=3040).contains(&k) && k.is_multiple_of(32) => Ok(()),
        _ => Err("expected off or a multiple of 32 in 32..=3040".into()),
    }
}

fn check_mtp_tree(v: &str) -> Result<(), String> {
    match v.trim().parse::<usize>() {
        Ok(0 | 6..=16) => Ok(()),
        _ => Err("expected 0 (disable) or 6..=16 (resident Linux arm64 greedy default 10)".into()),
    }
}

/// `OXE_MTP_GUARD` form check (see `mtp_guard::parse`).
fn check_mtp_guard(v: &str) -> Result<(), String> {
    crate::mtp_guard::parse(v).map(|_| ())
}

fn check_turbo_pyramid_mass(v: &str) -> Result<(), String> {
    crate::generate::parse_turbo_pyramid_mass(v).map(|_| ())
}

/// `OXE_TURBO_SKIP_MOE` form check (see `generate::parse_turbo_skip_moe`).
fn check_turbo_skip_moe(v: &str) -> Result<(), String> {
    crate::generate::parse_turbo_skip_moe(v).map(|_| ())
}

/// `OXE_BATCH_MAX_SEQS` form check (see `batch::parse_batch_max_seqs`).
fn check_batch_max_seqs(v: &str) -> Result<(), String> {
    crate::batch::parse_batch_max_seqs(v).map(|_| ())
}

/// Parse an unsigned integer the way a user writes a mask or a count: decimal, or 0x-hex.
fn parse_u64(s: &str) -> Option<u64> {
    let t = s.trim();
    match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => t.parse().ok(),
    }
}

/// Validate one value; Ok(effective) or Err(why).
fn check_one(name: &str, kind: Kind, v: &str) -> Result<serde_json::Value, String> {
    use serde_json::Value as J;
    // The Metal step encoder reads the raw value, including whitespace.
    if name == "OXE_METAL_MOE_TILES" {
        return match v {
            "1" => Ok(J::Bool(true)),
            "0" | "off" | "false" => Ok(J::Bool(false)),
            _ => Err(format!("{name}={v:?}: 0, off, false or 1")),
        };
    }
    if name == "OXE_METAL_PLE_ASYNC_L0" {
        return match v {
            "1" => Ok(J::Bool(true)),
            "0" | "off" => Ok(J::Bool(false)),
            _ => Err(format!("{name}={v:?}: 0, off or 1")),
        };
    }
    if name == "OXE_NEMO_PACK_CACHE" && v.is_empty() {
        return Err(format!("{name} must name a cache file"));
    }
    // File validation belongs to the first :fast request, even for an
    // explicit override. Strict startup does not access the sidecar.
    if name == "OXE_NEMO_STQ_PATH" && v.trim().is_empty() {
        return Err(format!("{name} must name an STQ file"));
    }
    if name == "OXE_NEMO_EAGLE3" {
        return if v.trim().is_empty() {
            Err(format!("{name} must name an EAGLE-3 safetensors file"))
        } else {
            Ok(J::String(v.to_string()))
        };
    }
    // Nano parses the raw CPU list, including empty values and whitespace.
    #[cfg(target_os = "linux")]
    if name == "OXE_NEMO_DECODE_CORES" {
        return nemoexp::validate_cpu_list(v)
            .map(|()| J::String(v.to_string()))
            .map_err(|e| format!("{name}={v:?}: {e}"));
    }
    // Match metal_option in flash_graph.cpp, including vertical tabs.
    let t = match name {
        "OXE_QWEN4_OXQ2H"
        | "OXE_QWEN4_STQ_PATH"
        | "OXE_QWEN4_STQ_SIDECAR"
        | "OXE_NEMO_STQ_PATH"
        | "OXE_QWEN4_VTCM_DRAFTER"
        | "OXE_QWEN4_ONLINE_DISTILL_SAVE"
        | "OXE_QWEN4_ONLINE_DISTILL"
        | "OXE_NEMO_ONLINE_DISTILL"
        | "OXE_NEMO_VTCM_DRAFTER"
        | "OXE_NEMO_ONLINE_DISTILL_SAVE"
        | "OXE_NEMO_HMX_DSA" => v,
        "OXE_METAL" | "OXE_METAL_RESIDENT" | "OXE_METAL_QWEN_PREFILL" | "OXE_METAL_QWEN_STEP" => {
            v.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b')
        }
        _ => v.trim(),
    };
    // an empty value is read as unset (the default) by the number and word readers; not by the 0/1 switches
    // (`v != "0"`: empty = ON, which is not the default of OXE_PF_GROUP_UNALIGNED): those must say 0 or 1
    if t.is_empty()
        && !matches!(
            name,
            "OXE_NEMO_VTCM_DRAFTER"
                | "OXE_NEMO_MTP_COARSE2"
                | "OXE_QUANTUM_FORK"
                | "OXE_QWEN4_VTCM_DRAFTER"
                | "OXE_NEMO_ONLINE_DISTILL"
                | "OXE_QWEN4_ONLINE_DISTILL"
        )
        && !matches!(kind, Kind::Any | Kind::Bool01 | Kind::BoolDefaultOn)
    {
        return Ok(J::String("default".into()));
    }
    match kind {
        Kind::Uint(lo, hi) => {
            // decimal only: the engine's readers use str::parse (0x... would be read as the default)
            match t.parse::<u64>() {
                Ok(n) if (lo..=hi).contains(&n) => Ok(J::from(n)),
                Ok(n) => Err(format!("{name}={v:?}: {n} is outside {lo}..={hi}")),
                Err(_) => Err(format!("{name}={v:?}: not a decimal integer")),
            }
        }
        Kind::Mask(known) => {
            let n = match t.parse::<u64>() {
                Ok(n) => n,
                Err(_) if parse_u64(t).is_some() => {
                    return Err(format!(
                        "{name}={v:?}: write the mask in decimal (the engine reads decimal; {} here)",
                        parse_u64(t).unwrap()
                    ));
                }
                Err(_) => return Err(format!("{name}={v:?}: not a decimal bit mask")),
            };
            if n > u32::MAX as u64 || (n as u32) & !known != 0 {
                return Err(format!(
                    "{name}={v:?}: unknown bits 0x{:x} (known mask 0x{known:x}); they would be ignored",
                    n & !(known as u64)
                ));
            }
            Ok(J::from(n))
        }
        Kind::Bool01 => match t {
            "0" => Ok(J::Bool(false)),
            "1" => Ok(J::Bool(true)),
            _ => Err(format!("{name}={v:?}: 0 or 1")),
        },
        Kind::BoolDefaultOn => crate::tool_sam::switch(t)
            .map(J::Bool)
            .ok_or_else(|| format!("{name}={v:?}: expected 0, 1, off, on, false or true")),
        Kind::Word(ws) => {
            let l = t.to_ascii_lowercase();
            if ws.contains(&l.as_str()) {
                Ok(J::String(l))
            } else {
                Err(format!("{name}={v:?}: one of {}", ws.join("|")))
            }
        }
        Kind::Check(f) => f(t)
            .map(|()| J::String(t.to_string()))
            .map_err(|e| format!("{name}={v:?}: {e}")),
        Kind::NonnegativeF32 => match t.parse::<f32>() {
            Ok(x) if x.is_finite() && x >= 0. => Ok(J::from(x)),
            _ => Err(format!("{name}={v:?}: expected finite nonnegative f32")),
        },
        Kind::PosFloat => match t.parse::<f64>() {
            Ok(x) if x.is_finite() && x > 0.0 => Ok(J::from(x)),
            _ => Err(format!("{name}={v:?}: a positive number")),
        },
        Kind::Any => Ok(J::String(v.to_string())),
    }
}

/// Validate the `OXE_*` variables of `env` (name, value).
pub fn check_env(env: &[(String, String)]) -> EnvReport {
    let mut r = EnvReport::default();
    let mut env: Vec<&(String, String)> = env
        .iter()
        .filter(|(k, _)| {
            k.starts_with("OXE_")
                || ((k.starts_with("OXN_") || k.starts_with("OXI_"))
                    && KNOWN.iter().any(|(n, _)| n == k))
        })
        .collect();
    env.sort();
    for (k, v) in env {
        if LOCAL.contains(&k.as_str()) {
            continue;
        }
        match KNOWN.iter().find(|(n, _)| n == k) {
            Some((_, kind)) => match check_one(k, *kind, v) {
                Ok(eff) => {
                    r.effective.insert(
                        k.clone(),
                        serde_json::json!({ "value": v, "effective": eff }),
                    );
                }
                Err(e) => r.errors.push(e),
            },
            None => r.warnings.push(format!(
                "unknown environment variable {k} (not read by this build; a typo?)"
            )),
        }
        if k == "OXE_KV_TYPE" && !matches!(v.trim().to_ascii_lowercase().as_str(), "f16" | "") {
            r.warnings.push(format!("OXE_KV_TYPE={v} is inherited from the environment: --cache-type-k/-v f16 does not clear it (oxe engine KV type)"));
        }
    }
    r
}

#[test]
fn recognizes_runtime_overlay_and_companion_ttl() {
    let check = |name: &str, value: &str| check_env(&[(name.into(), value.into())]);
    let overlay = "OXE_NEMO_EAGLE3";
    let report = check(overlay, "overlays/three taps.safetensors");
    assert!(report.warnings.is_empty() && report.errors.is_empty());
    assert_eq!(
        report.effective[overlay]["effective"],
        "overlays/three taps.safetensors"
    );
    assert_eq!(check(overlay, "").errors.len(), 1);
    let ttl = "OXE_COMPANION_TTL_SECS";
    assert_eq!(check(ttl, "0").effective[ttl]["effective"], 0);
    assert_eq!(check(ttl, "300").effective[ttl]["effective"], 300);
    assert_eq!(check(ttl, "-1").errors.len(), 1);
}

/// Flag names (`-x`, `--name`) that appear in `usage`.
pub fn usage_flags(usage: &str) -> std::collections::BTreeSet<String> {
    usage
        .split(|c: char| c.is_whitespace() || "[](),|=\"".contains(c))
        .filter(|w| {
            w.starts_with('-') && w.len() > 1 && w.as_bytes()[1].is_ascii_alphabetic()
                || w.starts_with("--") && w.len() > 2
        })
        .map(|w| {
            w.trim_end_matches(|c: char| !c.is_ascii_alphanumeric())
                .to_string()
        })
        .filter(|w| w.len() > 1)
        .collect()
}

/// Flags of `args` whose name is not in `usage` (values after a flag are skipped by shape only:
/// anything not starting with '-' is a value; negative numbers are values).
pub fn flags_not_in_usage(args: &[String], usage: &str) -> Vec<String> {
    let known = usage_flags(usage);
    let mut out = Vec::new();
    for a in args {
        let is_flag = a.starts_with('-')
            && a.len() > 1
            && !a[1..].starts_with(|c: char| c.is_ascii_digit() || c == '.');
        if is_flag && a != "--check-args" && !known.contains(a.as_str()) && !out.contains(a) {
            out.push(a.clone());
        }
    }
    out
}

#[test]
fn m1_baseline_is_sufficient_only_on_macos() {
    let missing = missing_cpu_features(&|f| matches!(f, "dotprod" | "fp16"));
    #[cfg(target_os = "macos")]
    assert!(missing.is_empty());
    #[cfg(not(target_os = "macos"))]
    assert_eq!(missing, ["i8mm", "bf16"]);
    for required in ["dotprod", "fp16"] {
        assert_eq!(missing_cpu_features(&|f| f != required), [required]);
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
#[test]
fn metal_policy_normalizes_case_and_padding() {
    let check = |key: &str, v: &str| check_env(&[(key.into(), v.into())]);
    for v in ["on", "off", "0", "1", "true", "false"] {
        assert!(check("OXE_METAL", v).errors.is_empty());
    }
    for v in ["AUTO", "  AuTo\t"] {
        let report = check("OXE_METAL", v);
        assert!(report.errors.is_empty() && report.warnings.is_empty());
        assert_eq!(report.effective["OXE_METAL"]["effective"], "auto");
    }
    for key in [
        "OXE_METAL_QWEN_STEP",
        "OXE_METAL_QWEN_PREFILL",
        "OXE_METAL_RESIDENT",
    ] {
        for (v, enabled) in [("0", false), ("1", true), (" 1 ", true), ("\t0\n", false)] {
            let report = check(key, v);
            assert!(report.errors.is_empty() && report.warnings.is_empty());
            assert_eq!(report.effective[key]["effective"], enabled);
        }
        for v in ["", "auto", "2", "1 0"] {
            assert_eq!(check(key, v).errors.len(), 1);
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn nano_decode_cores_uses_affinity_parser() {
    let check = |v: &str| check_env(&[("OXE_NEMO_DECODE_CORES".into(), v.into())]);
    let report = check("0,2-4");
    assert!(report.errors.is_empty() && report.warnings.is_empty());
    for v in ["", "4-2", "0,x", " 0"] {
        assert_eq!(check(v).errors.len(), 1);
    }
}

#[test]
fn nano_pack_cache_accepts_file_paths() {
    let key = "OXE_NEMO_PACK_CACHE";
    let check = |v: &str| check_env(&[(key.into(), v.into())]);
    for path in ["/models/nano.pack", "local cache"] {
        let report = check(path);
        assert!(report.errors.is_empty() && report.warnings.is_empty());
        assert_eq!(report.effective[key]["effective"], path);
    }
    assert_eq!(check("").errors.len(), 1);
}

#[test]
fn nano_thread_overrides() {
    for key in ["OXE_NEMO_THREADS", "OXE_NEMO_DECODE_THREADS"] {
        let check = |v: &str| check_env(&[(key.into(), v.into())]);
        for v in ["1", "10", "64"] {
            let report = check(v);
            assert!(report.errors.is_empty() && report.warnings.is_empty());
        }
        for v in ["0", "65", "auto"] {
            assert_eq!(check(v).errors.len(), 1);
        }
    }
}

#[test]
fn nano_accelerator_settings() {
    let check = |key: &str, v: &str| check_env(&[(key.into(), v.into())]).errors.len();
    assert_eq!(check("OXE_NEMO_DENSE_QUANT", "kl_arbitrage"), 0);
    for mode in ["off", "on"] {
        assert_eq!(check("OXE_NEMO_METAL_ASYNC", mode), 0);
    }
    for mode in ["off", "auto", "on", "experimental"] {
        assert_eq!(check("OXE_NEMO_METAL", mode), 0);
    }
    for v in ["1", "0", "on", "off"] {
        assert_eq!(check("OXE_HYPIC_STITCH", v), 0);
    }
    assert_eq!(check("OXE_HYPIC_STITCH", "auto"), 1);
    assert_eq!(check("OXE_NEMO_METAL", "enabled"), 1);
    for rank in ["0", "8", "16"] {
        assert_eq!(check("OXE_NEMO_METAL_SPECTRAL_W1", rank), 0);
    }
    assert_eq!(check("OXE_NEMO_METAL_SPECTRAL_W1", "1"), 1);
    assert_eq!(check("OXE_NEMO_METAL_OXMX4Z", "on"), 1);
    for v in ["0", "1"] {
        assert_eq!(check("OXE_NEMO_METAL_OXMX4Z", v), 0);
        assert_eq!(check("OXE_NEMO_HMX_DSA", v), 0)
    }
    for v in ["", "2", "true", " 1"] {
        assert_eq!(check("OXE_NEMO_HMX_DSA", v), 1)
    }
    for v in ["", "off", "auto", "on"] {
        assert_eq!(check("OXN_NEMO_MXFP4_HMX", v), 0)
    }
    for v in ["0", "1", "true", "invalid"] {
        assert_eq!(check("OXN_NEMO_MXFP4_HMX", v), 1)
    }
    for v in ["off", "auto", "on"] {
        assert_eq!(check("OXN_NEMO_GDP_HVX", v), 0)
    }
    for v in ["1", "true", "bogus"] {
        assert_eq!(check("OXN_NEMO_GDP_HVX", v), 1)
    }
    for v in ["0", "65537", "bad"] {
        assert_eq!(check("OXE_NEMO_ONLINE_DISTILL_INTERVAL", v), 1);
    }
    for v in ["1", "256", "65536"] {
        assert_eq!(check("OXE_NEMO_ONLINE_DISTILL_INTERVAL", v), 0);
    }
    assert_eq!(check("OXE_NEMO_STQ_PATH", ""), 1);
    assert_eq!(check("OXE_NEMO_STQ_PATH", "model.oxqstq"), 1);
    assert_eq!(check("OXE_NEMO_STQ_PATH", "/models/custom.oxstq"), 0);
    assert_eq!(check("OXE_NEMO_STQ_PATH", "/models/custom.oxq2h"), 0);
    assert_eq!(check("OXE_NEMO_DENSE_QUANT", "all_q4_head_q5"), 0);
    assert_eq!(check("OXE_NEMO_ONLINE_DISTILL_SAVE", "relative"), 1);
    assert_eq!(check("OXE_NEMO_ONLINE_DISTILL", "true"), 1);
    assert_eq!(check("OXE_QWEN4_ONLINE_DISTILL", "auto"), 0);
    assert_eq!(check("OXE_QWEN4_ONLINE_DISTILL", "true"), 1);
    assert_eq!(check("OXE_QWEN4_ONLINE_DISTILL_INTERVAL", "0"), 1);
    assert_eq!(check("OXE_QWEN4_ONLINE_DISTILL_SAVE", "relative"), 1);
    assert_eq!(check("OXE_QWEN4_VTCM_DRAFTER", ""), 1);
    let short = tempfile::NamedTempFile::new().unwrap();
    for v in ["", ".", short.path().to_str().unwrap()] {
        assert_eq!(check("OXE_NEMO_VTCM_DRAFTER", v), 1)
    }
}

#[cfg(test)]
#[test]
fn nano_spec_ahead_and_tool_switches() {
    for key in [
        "OXE_MESH_WAVEFRONT",
        "OXE_MESH_THUNDERBOLT_PREF",
        "OXE_NEMO_KV_FP8",
        "OXE_SNAPSHOT_DELTA_ZSTD",
        "OXE_NEMO_FLEET_SPEC_AHEAD",
    ] {
        let check = |v: &str| check_env(&[(key.into(), v.into())]);
        for (value, enabled) in [("0", false), ("1", true), (" 1 ", true)] {
            assert_eq!(check(value).effective[key]["effective"], enabled);
        }
        for value in ["", "2", "true"] {
            assert_eq!(check(value).errors.len(), 1);
        }
    }
    for key in ["OXE_TOOL_ESCAPE_SAM", "OXE_TOOL_SCHEMA_SPEC"] {
        let check = |v: &str| check_env(&[(key.into(), v.into())]);
        for (value, enabled) in [
            ("", true),
            (" 1 ", true),
            ("on", true),
            ("true", true),
            ("0", false),
            (" OFF ", false),
            ("false", false),
        ] {
            assert_eq!(check(value).effective[key]["effective"], enabled);
        }
        assert_eq!(check("2").errors.len(), 1);
    }
    for (v, want) in [
        ("off", "off"),
        ("on", "on"),
        ("0", "0"),
        ("1", "1"),
        (" ON ", "on"),
    ] {
        let rep = check_env(&[("OXE_KV_TQ4".into(), v.into())]);
        assert!(rep.errors.is_empty(), "{:?}", rep.errors);
        assert_eq!(rep.effective["OXE_KV_TQ4"]["effective"], want);
    }
    let empty = check_env(&[("OXE_KV_TQ4".into(), "".into())]);
    assert!(empty.errors.is_empty());
    assert_eq!(empty.effective["OXE_KV_TQ4"]["effective"], "default");
    for v in ["2", "true", "auto"] {
        assert_eq!(
            check_env(&[("OXE_KV_TQ4".into(), v.into())]).errors.len(),
            1
        );
    }
}

#[test]
fn metal_moe_tiles_overrides() {
    let key = "OXE_METAL_MOE_TILES";
    let check = |v: &str| check_env(&[(key.into(), v.into())]);
    for (v, enabled) in [("0", false), ("off", false), ("false", false), ("1", true)] {
        assert_eq!(check(v).effective[key]["effective"], enabled);
    }
    for v in ["", " 1 ", "10"] {
        assert_eq!(check(v).errors.len(), 1);
    }
}

#[test]
fn metal_ple_async_overrides() {
    let key = "OXE_METAL_PLE_ASYNC_L0";
    let check = |v: &str| check_env(&[(key.into(), v.into())]);
    for (v, enabled) in [("0", false), ("off", false), ("1", true)] {
        assert_eq!(check(v).effective[key]["effective"], enabled);
    }
    for v in ["", " 1 ", "10"] {
        assert_eq!(check(v).errors.len(), 1);
    }
}

#[test]
fn qwen4_oxq2h_mode() {
    let skip = |s: &str| check_env(&[("OXE_QWEN4_OXQ2H_SKIP_R4".into(), s.into())]);
    for mode in ["0", "1", "auto"] {
        assert!(skip(mode).errors.is_empty());
    }
    assert_eq!(skip("invalid").errors.len(), 1);
    let check = |s: &str| check_env(&[("OXE_QWEN4_OXQ2H".into(), s.into())]);
    for value in ["", "off", "auto", "model.qwen4.oxq2h", "./custom"] {
        assert!(check(value).errors.is_empty());
    }
    assert_eq!(check("on").errors.len(), 1);
}

#[test]
fn qwen4_stq_mode() {
    let check = |s: &str| check_env(&[("OXE_QWEN4_STQ".to_owned(), s.to_owned())]);
    for mode in ["", "auto", "on", "off", "  AuTo ", " ON ", " Off "] {
        let report = check(mode);
        assert!(report.errors.is_empty() && report.warnings.is_empty());
    }
    assert_eq!(check("yes").errors.len(), 1);
}

#[test]
fn nano_oracle_prefetch_settings() {
    for mode in ["", "off", "auto", "on", " AUTO ", " On "] {
        let report = check_env(&[("OXE_NEMO_ORACLE_PREFETCH".into(), mode.into())]);
        assert!(report.errors.is_empty() && report.warnings.is_empty());
    }
    assert_eq!(
        check_env(&[("OXE_NEMO_ORACLE_PREFETCH".into(), "maybe".into())])
            .errors
            .len(),
        1
    );
    for horizon in ["", "1", "2", "3", "4", " 2 "] {
        let report = check_env(&[("OXE_NEMO_ORACLE_HORIZON".into(), horizon.into())]);
        assert!(report.errors.is_empty() && report.warnings.is_empty());
    }
    for bad in ["0", "5", "abc", "0x2"] {
        assert_eq!(
            check_env(&[("OXE_NEMO_ORACLE_HORIZON".into(), bad.into())])
                .errors
                .len(),
            1
        );
    }
}

#[test]
fn stq_path_is_syntax_checked_without_opening_weights() {
    for key in ["OXE_QWEN4_STQ_PATH", "OXE_QWEN4_STQ_SIDECAR"] {
        let check = |s: &str| check_env(&[(key.to_owned(), s.to_owned())]);
        for path in ["", "/missing/model.oxstq", "/missing/model.oxqstq"] {
            assert!(check(path).errors.is_empty());
        }
        for path in ["model.gguf", "model.bin", "model.OXQSTQ"] {
            assert!(check(path).errors[0].contains("expected a .oxqstq or .oxstq path"));
        }
    }
}

#[test]
fn nano_accelerator_modes() {
    let valid = |k: &str, v: &str| check_env(&[(k.into(), v.into())]).errors.is_empty();
    assert!(valid("OXN_NEMO_GDP_HVX", "prefill"));
    assert!(!valid("OXN_NEMO_GDP_HVX", "slabs:1"));
    for prefix in ["slabs", "accum", "SLABS"] {
        for n in ["0", "1", "32", "33", "", "-1", "1:2"] {
            assert_eq!(
                valid("OXN_NEMO_MXFP4_HMX", &format!("{prefix}:{n}")),
                matches!(n, "1" | "32")
            );
        }
    }
}
#[test]
fn nano_registered_io_mode() {
    let check = |v: &str| check_env(&[("OXE_NEMO_REGISTERED_IO".into(), v.into())]);
    for mode in ["auto", "1", "0"] {
        assert!(check(mode).errors.is_empty());
    }
    assert_eq!(check("2").errors.len(), 1);
}

#[test]
fn nano_coarse2_and_quantum_fork_modes() {
    for key in ["OXE_NEMO_MTP_COARSE2", "OXE_QUANTUM_FORK"] {
        let check = |v: &str| check_env(&[(key.into(), v.into())]);
        for mode in ["auto", "on", "off", " ON "] {
            let report = check(mode);
            assert!(report.errors.is_empty() && report.warnings.is_empty());
            assert_eq!(
                report.effective[key]["effective"],
                mode.trim().to_ascii_lowercase()
            );
        }
        for mode in ["", "1", "true", "yes"] {
            assert_eq!(check(mode).errors.len(), 1);
        }
    }
}

#[test]
fn astra_proposal_flags() {
    let env = [
        ("OXE_FUTURE_TURN".into(), "1".into()),
        ("OXE_COMPILER_ORACLE".into(), "0".into()),
        ("OXE_FUTURE_TURN_ROOT".into(), "/tmp/project".into()),
    ];
    let report = check_env(&env);
    assert!(report.errors.is_empty() && report.warnings.is_empty());
    for (key, _) in &env[..2] {
        assert_eq!(check_env(&[(key.clone(), "2".into())]).errors.len(), 1);
    }
}

#[test]
fn m2_qualification_settings() {
    let env = [
        ("OXE_THERMAL_PACE".into(), "auto".into()),
        ("OXE_THERMAL_PI_TARGET_C".into(), "78".into()),
        ("OXE_BATCH_MAX_SEQS".into(), "1".into()),
        ("OXE_FORBID_FALLBACK".into(), "1".into()),
        ("OXE_PF_GROUP".into(), "1".into()),
        ("OXE_M2_REPLAY_K14".into(), "1".into()),
        ("OXE_EV_DEPTH".into(), "1".into()),
    ];
    let report = check_env(&env);
    assert!(report.errors.is_empty() && report.warnings.is_empty());
    for (target, ok) in [("54", false), ("55", true), ("79", false)] {
        let check = check_env(&[("OXE_THERMAL_PI_TARGET_C".into(), target.into())]);
        assert_eq!(check.errors.is_empty(), ok);
    }
}

#[test]
fn adaptive_and_rewind_settings() {
    let valid = |key: &str, value: &str| check_env(&[(key.into(), value.into())]).errors.is_empty();
    for key in [
        "OXE_ADAPTIVE_DRAFTER",
        "OXE_HOT_REWIND_RING",
        "OXE_THERMAL_PACE",
    ] {
        for mode in ["off", "auto", "on", " AUTO "] {
            assert!(valid(key, mode));
        }
        assert!(!valid(key, "maybe"));
    }
    for (n, ok) in [("0", true), ("2048", true), ("2049", false), ("-1", false)] {
        assert_eq!(valid("OXE_HOT_REWIND_RING_MB", n), ok);
    }
}

#[test]
fn boolean_switches() {
    for key in [
        "OXE_SPEC_SERIES",
        "OXE_NEMO_CURATED",
        "OXE_NPU_FULL_HOT",
        "OXE_NPU_MOE_VERIFY",
        "OXE_NEMO_EXPERT_RENDEZVOUS",
        "OXE_QWEN4_HYBRID_COHORT",
        "OXE_EXPERT_RENDEZVOUS",
        "OXE_COHORT_KV_HYBRID",
    ] {
        for value in ["0", "1"] {
            let report = check_env(&[(key.into(), value.into())]);
            assert!(report.errors.is_empty() && report.warnings.is_empty());
        }
        assert_eq!(check_env(&[(key.into(), "auto".into())]).errors.len(), 1);
    }
}

#[test]
fn vk_attn_f16_opt_in() {
    for value in ["0", "1"] {
        let report = check_env(&[("OXE_VK_ATTN_F16".into(), value.into())]);
        assert!(report.errors.is_empty() && report.warnings.is_empty());
    }
}

#[test]
fn launch_policy_values_pass_startup_validation() {
    for (key, values) in [
        (
            "OXE_TURBO_PYRAMID_MASS",
            &["off", "auto", "0.80", "0.88", "0.95"][..],
        ),
        ("OXE_CPU_AVOID_IRQ0", &["0", "off"][..]),
        ("OXE_ALLOW_CPU0", &["0", "1"][..]),
        ("OXE_NEMO_HMX_PREFILL", &["auto"][..]),
        ("OXE_DFLASH2_MAX_CTX", &["0", "8192", "unlimited"][..]),
        ("OXE_DFLASH2_CONF_THRESH", &["0", "0.5", "1"][..]),
        ("OXE_SPEC_2BLOCK", &["on", "OFF", "yes", "0"][..]),
        ("OXE_QWEN4_EXPERT_LIMIT_MIB", &["16384"][..]),
        ("OXE_KLEIN_SELECTIVE", &["0", "1"][..]),
        (
            "OXE_VAE_HMX",
            &["0", "off", "1", "resnet", "hvx", "fused", "graph"][..],
        ),
    ] {
        for &value in values {
            let report = check_env(&[(key.into(), value.into())]);
            assert!(report.errors.is_empty() && report.warnings.is_empty());
        }
        assert!(!check_env(&[(key.into(), "bad".into())]).errors.is_empty());
    }
    for v in ["0.79", "0.96", "NaN", "inf", "on"] {
        assert!(!check_env(&[("OXE_TURBO_PYRAMID_MASS".into(), v.into())])
            .errors
            .is_empty());
    }
    for v in ["-1", "NaN", "1.1"] {
        assert!(!check_env(&[("OXE_DFLASH2_CONF_THRESH".into(), v.into())])
            .errors
            .is_empty());
    }
}

#[test]
fn klein_attention_precision() {
    for value in ["0", "1", "f16", "f32"] {
        let report = check_env(&[("OXE_KLEIN_ATTN".into(), value.into())]);
        assert_eq!(report.errors.is_empty(), value != "f32");
    }
}

#[test]
fn overlap_and_metal_profile_modes() {
    for (key, valid) in [
        (
            "OXE_METAL_RESIDENT_PROFILE",
            &["0", "1", "wall", "decode"][..],
        ),
        ("OXE_METAL_CHAIN", &["off", "auto", "on"]),
        ("OXE_MINI_METAL_PRUNE", &["on", "off"]),
        ("OXE_METAL_QWEN_FIXED_K", &["on", "off"]),
        ("OXE_COHORT_KV", &["0", "1", "auto"]),
        ("OXE_NEMO_EARLY_SLAB_IO", &["0", "1", "auto"]),
    ] {
        for v in valid {
            let report = check_env(&[(key.into(), (*v).into())]);
            assert!(
                report.errors.is_empty() && report.warnings.is_empty(),
                "{key}={v}"
            );
        }
        assert!(!check_env(&[(key.into(), "invalid".into())])
            .errors
            .is_empty());
    }
}

#[test]
fn known_environment_keys_are_unique() {
    let mut keys = std::collections::HashSet::new();
    for &(key, _) in KNOWN {
        assert!(keys.insert(key), "duplicate setting {key}");
    }
    for &key in LOCAL {
        assert!(keys.insert(key), "duplicate setting {key}");
        let report = check_env(&[(key.into(), "test".into())]);
        assert!(
            report.warnings.is_empty() && report.errors.is_empty(),
            "{key}"
        );
    }
    for key in [
        "OXE_HYDRA_CALIBRATE",
        "OXE_MINI_METAL_PRUNE",
        "OXE_METAL_QWEN_FIXED_K",
        "OXE_FORGE_KERNELS",
    ] {
        for raw in [" on ", " ON "] {
            assert!(
                check_env(&[(key.into(), raw.into())]).errors.is_empty(),
                "{key}"
            );
        }
    }
    for (key, bad) in [
        ("OXE_QWEN4_MAX_SLOTS", "9"),
        ("OXE_QWEN4_TURBO_GAP_LOCK", "NaN"),
        ("OXE_QWEN4_TURBO_GAP_LOCK", "4.5"),
    ] {
        assert!(!check_env(&[(key.into(), bad.into())]).errors.is_empty());
    }
    for value in ["auto", "0", "1"] {
        assert!(check_env(&[("OXE_NPU_MOE_YCOL".into(), value.into())])
            .errors
            .is_empty());
    }
    for value in ["on", "off", "0", "1"] {
        assert!(
            check_env(&[("OXE_MINI_METAL_DECODE".into(), value.into())])
                .errors
                .is_empty(),
            "OXE_MINI_METAL_DECODE={value}"
        );
    }
    assert!(
        !check_env(&[("OXE_MINI_METAL_DECODE".into(), "invalid".into())])
            .errors
            .is_empty()
    );
    let runtime: std::collections::HashSet<&str> = runtime_keys().collect();
    for key in ["OXE_QSA_UNION", "OXE_ADAPTIVE_MOE_SPEC"] {
        assert!(runtime.contains(key), "{key} missing from runtime_keys");
    }
    for key in [
        "OXE_ASM_KERNELS",
        "OXN_Q4K_HMX",
        "OXN_W13A_CHECK_REF",
        "OXN_W13A_DUMP_REF",
    ] {
        assert!(LOCAL.contains(&key), "{key} missing from LOCAL");
        assert!(
            !runtime.contains(key),
            "{key} must not overlap KNOWN/runtime_keys"
        );
    }
}
