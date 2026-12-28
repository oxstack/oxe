//! oxe-server CLI. Flags mirror llama-server's where they mean the same thing; llama-only
//! flags that the controller passes are accepted and ignored (listed in IGNORED).

mod prepare_flags;

use serde_json::{Map, Value as Json};
use server::engine::{Engine, StubEngine};
use server::generate::Worker;
use server::service::{Config, State};
use std::sync::Arc;

const USAGE: &str = "usage: oxe-server --model PATH [--alias NAME] [--image-strict-default] [--no-image-turbo] [--fast-alias NAME | --no-fast-alias] [--turbo-alias NAME] [--host 127.0.0.1 (non-loopback needs an API key)] [--port 8080]
  Layer worker: --layers A..B --listen ADDR --precision a8 --transport tcp|quic --session N --epoch N --taint N --backend N --kv-layout N --arithmetic N [--key FILE --pin ID]
  [--fitq-preverified (immutable FITQ2 folders with externally verified payloads only)] [--streamed-experts [--hot-experts-bytes N]]
  [--ctx-size N] [--kv-grow (Linux oxe GGUF 4096-pos chunks; Nano 8192-pos chunks)] [--ctx-checkpoints N (12)] [--chat-template-kwargs JSON] [--reasoning-format none|auto|deepseek]
  [--reasoning on|off] [--slots] [--idle-reprefill [on|off] | --no-idle-reprefill (SX-2, on by default)] [--engine oxe|stub|flash|qwen4|fitq2|nemochonk|image (default oxe: HF/MLX checkpoint directory or GGUF (Llama/Mistral/Mixtral/Qwen2/3/3.5/Gemma2/3/Phi3/MiniCPM5/Nanbeige) and, with feature flash, Qwen4-35B-A3B; stub: tokenizer + template only, no weights, explicit only)] [--stub-reply TEXT] [--stub-prefill-us N (stub only, test aid: wall time per prefilled token, default 0)] [--stub-decode-us N (stub only, test aid: wall time per decoded token, default 0)] [--echo on|off (CACHE-PERFECT ECHO, default on)] [--echo-max-tokens 4194304] [--echo-ttl-secs 604800] [--oxe-cpus 0-7]
  [--oxe-prefill-cpus LIST (default: --oxe-cpus)] [--ubatch-size N (oxe prefill defaults to 256 on CPU, 1024 on eligible Apple M2 Linux, 1024 on NPU)]
  [--oxe-w4a8-moe off|auto|on] [--oxe-w8a8 off|auto|on|2pass|3pass|nofwht]
  [--oxe-npu-attn auto|hybrid|only|off] [--oxe-placement auto|quiet|all]
  [--oxe-npu-prefill auto|device|emu|none|off --oxe-npu-go-file PATH (auto probes CDSP + skel; falls back to CPU cleanly on init/CMA error unless OXE_NPU_STRICT=1; off by default)]
  [--oxe-gpu-prefill vulkan|auto (zero-copy Vulkan 1.2 FP16 dense prefill offload; off by default)]
  [--oxe-kv-quant f16|q8_0|q4_0 (Nano: f16, FP8 or TQ4 respectively. oxe: all three, q4_0 uses Q8_0 K + Q4_0 V. Qwen4 with flash: q8_0 or q4_0. Both compressed formats are lossy)]
  [--oxe-idle-release-secs N (drop anonymous Qwen4 expert arena pages via MADV_DONTNEED after N idle seconds; 0 = off)]
  [--spec-type mtp|draft-mtp|draft-dspark|draft-dflash2|none] [--spec-draft-n-max N (1-3 mtp, up to 5 Qwen4 MTP, up to 8 FITQ2 Qwen4 MTP, 1-7 dspark, up to 15 Qwen4 dflash2 with chaining)] [--draft-model|-md|--oxe-dspark PATH] [--mtp] [--draft N] [--mtp-guard off|RATIO[:WINDOW:COOLDOWN] (MTP acceptance guard, default off)]
  [--threads N] [--threads-batch N] (oxe or qwen4 decode, qwen4 verification/prefill, 1–64)
  [--flash-threads 4] [--flash-threads-batch 6] [--flash-cache-gib 16|auto (auto: 20 / 18 / 16 / 14 GiB, the largest tier MemAvailable covers, else refuse = exit 74; W5-C, F122, O-27)] [--flash-cache-pref auto|20|18|16|14 (preferred tier; falls back to the largest that fits with a NOTE; implies auto; 20 / 18 use the swap-tolerant MemTotal rule)] [--flash-desktop-floor-gib 3.0] [--flash-psi-some 10 --flash-psi-full 2 (percent avg10; default 0 = off on release main, 064 proposes 10 / 2)] [--flash-admit-harness-gib 0.80 (F118 growth)] [--flash-admit-dry-run] [--flash-pf-admit 0|1 (long-prompt guard, default 1)] [--flash-fuse N (S-c fused phases, 63 = all, default 0)] [--flash-pf-order 0|1|2 (default 1; 2 = F123 residents then misses, each by last use in the prompt)] [--flash-pf-readahead N|auto (default 0)] [--flash-pf-max-pass N|auto (default 0)] [--flash-io-cpu-prefill LIST] [--flash-io-cpu N] [--flash-sidecar PATH] [--flash-lookahead TABLE.lat [--flash-la-max 2] [--flash-la-pending 2]] [--flash-cache-policy lfu|clock] [--flash-quota-weights builtin|equal|FILE] [--flash-exact] (--engine flash: needs the `flash` feature)
  [--prompt-cache on|off (off disables prompt reuse and disk stores)]
  [--prefix-cache DIR|default (off unless given; default = ~/.cache/local-ai/snapdragon-engine/prefix)]
  [--prefix-cache-max-bytes N (4 GiB)] [--prefix-cache-min-tokens N (1024)] [--prefix-cache-save-floor-mib N (qwen4/flash 1024, else 0: save an entry only while MemAvailable >= N MiB + 2 x the entry)] [--prefix-cache-ttl-h N (0 = off; at start, delete this store's entries and the same model's older-build orphans unused for N hours)]
  [--turn-checkpoints N (8; only checkpoint slots beyond 4 are used for them)]
  [--session-ram-bytes N (0 = off, default 0/256/512 MiB by host RAM)] [--park-min-tokens N (512)]
  [--park-disk-min-bytes N (0 = off; LONG-CTX: a session whose state is >= N bytes parks to the --session-cache,
   streamed, instead of a RAM copy; e.g. 536870912 for 128K contexts)]
  [--session-cache DIR (off; whole conversations on disk, written on RAM eviction and on SIGTERM unless --state-cache)]
  [--session-cache-max-bytes N (8 GiB)] [--session-cache-ttl-hours N (24)]
  [--session-cache-writes auto|on|off (auto: off while --state-cache and --state-park-write are on;
   the legacy session cache is then read only, the state store holds every session at least as deep)]
  [--state-cache DIR|default (CACHE-PERFECT P2 disk state store, off unless given; DIR is the root shared by
   all models, inside the home; default = ~/.cache/local-ai/snapdragon-engine/state)] [--state-budget-bytes N
   (64000000000; one budget over every model under DIR; 0 = off)] [--state-ttl-secs N (604800)]
   [--state-min-tokens N (1024)] [--state-cache-strict-build (the binary's sha in the identity: gates)]
  v0.1.3 cache-deep (each on by default; off restores the v0.1.2 behaviour of that part):
   [--pre-think-snapshots N (2; RAM checkpoints just before a thinking turn's <think>; 0 = off)]
   [--turn-user-window N (16384; user-message starts in the last N tokens come first among turn checkpoints; 0 = off)]
   [--user-snapshots N (0 = v0.1.3 turn points, the default until its hardware gate; v0.1.4, 2 proposed: the newest N user-message starts of that window keep a checkpoint class of their own, where a compaction cuts)]
   [--state-snaps N (12; disk snapshots per session)] [--state-park-write on|off (on; a session being left
   is written to the state store first)] [--state-write-offlock on|off (on; post-reply head + blocks written
   without the worker lock)] [--state-budget-scope global|own (global: evict across every model under DIR)]
   [--echo-compact-bytes N (4194304; rewrite a session's echo file with its live records; 0 = never)]
  [--flash-pf-protect-hot 0|1 (F123: protect hot residents inside one batched Flash op; default 0)]
  capabilities: oxe-capability state-preload-v1 (POST /state-cache/preload; the controller's read-only
   binary probe looks for this literal: route strings need not survive LTO as one string)
  capabilities: oxe-capability thinking-budget-v1 (optional chat request thinking_budget)
  [--ledger PATH (off; one JSON line of numbers per generation, appended, mode 0600)]
  [--api-key-file PATH (or env OXE_API_KEY_FILE; one key per line; every route, /health included, then needs
   \"Authorization: Bearer KEY\")] [--api-key KEY (visible in argv: prefer the file)]
  [--allow-host NAME (extra accepted Host name; default only 127.0.0.1 / localhost / [::1] with the port)]
  [--stream-stall-timeout SECS (30: a streaming client that takes no data this long is dropped, its generation cancelled)]
  [--default-max-tokens N (env OXE_DEFAULT_MAX_TOKENS; default min(16384, ctx/4); 0 = none: the output limit of a request
   that sends no max_tokens / max_completion_tokens / n_predict; published in /v1/models and /props)]
  [--sse-keepalive SECS (15; env OXE_SSE_KEEPALIVE_SECS; 0 = off: a streamed request that waits or prefills sends an SSE
   comment \": prefill DONE/TOTAL Ns\" this often until its first token; SSE parsers ignore comments)]
  [--repeat-watchdog N (stop a generation that ends in a token loop within the last N tokens; 0 = off)]
  [--fair-quantum-ms N (env OXE_FAIR_QUANTUM_MS; default 250, 0 = off: concurrent generations take turns of at least N ms
   of decoding, the waiting ones held whole in RAM within the park budget; output identical; prefill is not sliced)]
  [--mtp-head GGUF (MTP block from a sidecar; default <model>.mtp-head.gguf if present)]
  [--mtp-tune FILE (measured MTP depth per context bucket; default <model>.mtp-tune.json if present)]
  [--pf-group-t1 N (100) --pf-group-t2 N (0 = never): prefill calls of >= T1 new tokens run 2 ubatches per pass,
   >= T2 run 4; same state at every setting. OXE_PF_GROUP=1|2|4 fixes the group, OXE_PF_TILES=<mask> the kernels]
  [--pf-attn auto|tiled|fa2|fa2x|pfg (env OXE_PF_ATTN; default auto) --pf-attn-auto-min-kv N|legacy (env
   OXE_PF_ATTN_AUTO_MIN_KV; auto runs the fa2-class kernel for prefill units beyond n_kv N, clamped to
   8192..131072, tiled below; default legacy = fa2 only when --ctx-size > 131072, until AP-1 measures the
   crossover) --pf-attn-auto-kernel fa2|fa2x|pfg (env OXE_PF_ATTN_AUTO_KERNEL; default fa2)]
  [--pf-pfg-fold 16|32|QK:PV (16:32) --pf-pfg-ch N (128; 32..256, multiple of 32) --pf-pfg-tb 8|16|32 (16)
   --pf-pfg-mk ld1r|elem (ld1r): pfg kernel parameters (env OXE_PF_PFG_FOLD / _CH / _TB / _MK)]
  [--mtp-max-ctx N (no MTP speculation at or beyond context position N; decided per verify)]
  [--mtp-sampled | --no-mtp-sampled (sampled speculation, default on for supported engines including Nano)]
  [--attn-out legacy|pb (env OXE_ATTN_OUT; default legacy): V^T . p kernel of the tiled decode / verify
   attention; pb = position-blocked oxe_dot_f16_tile_pb, bit-identical, not in the state identity]
  (per request: \"speculative\": false turns speculation off, \"spec_draft_n_max\": n sets the depth)
  [--oxe-weights file|anon (anon: weights copied in chunks into a huge-page anonymous arena)] [--mlock (lock weights or fail)]
  [--prefill-split grid|messages (FITQ2 defaults to grid, other engines split at message starts by default)]
  [--flash-hotset FILE|default (Nano profiles on by default, off disables; Flash off unless given; default = ~/.cache/local-ai/snapdragon-engine/flash/hotset.bin: expert ids, written after requests and at shutdown)]
  [--flash-warmup 0|1 (0: the hot-set file is written but never read back; 1: re-read the expert hot set at start and on state resume)]
  [--flash-attn-tile 0|1] [--flash-dense-gemm 0|1] [--flash-expert-tile 0|1] (flash prefill compute, fast path; default 1 each)
  (MTP default per model: Qwen3.6 depth 2 and Qwen4 depth 3 when built-in head is present;
   Ornith depth 2 only with a sidecar head (Qwen3.6's, tools/extract_mtp_head.py), else off; flags override)";

/// llama-server flags accepted for drop-in argv compatibility (flag, takes a value)
const IGNORED: &[(&str, bool)] = &[
    ("-t", true),
    ("-tb", true),
    ("--n-gpu-layers", true),
    ("-ngl", true),
    ("--jinja", false),
    ("--parallel", true),
    ("-np", true),
    ("--batch-size", true),
    ("-b", true),
    ("--flash-attn", true),
    ("-fa", true),
    ("--cache-ram", true),
    ("--reasoning-budget", true),
    ("--slot-save-path", true),
    ("--no-webui", false),
    ("--metrics", false),
    ("--no-mmap", false),
    ("--no-warmup", false),
    ("--log-verbosity", true),
    ("--perf", false),
    ("--cont-batching", false),
    ("--no-cache-prompt", false),
];

/// The release stamp (`OX_BUILD_VERSION`, set only by packaging/release/build.sh) or the
/// package version. The engine fingerprint stays on `CARGO_PKG_VERSION`.
fn build_version() -> &'static str {
    match option_env!("OX_BUILD_VERSION") {
        Some(stamp) if !stamp.is_empty() => stamp,
        _ => env!("CARGO_PKG_VERSION"),
    }
}

#[cfg(test)]
use server::cpu_pools::default_oxe_cpu_pools_from;

/// Choose Qwen4 decode, verification and prefill workers for the detected topology.
#[cfg(test)]
fn default_qwen4_thread_tiers_from(
    total_cpus: usize,
    sysfs_cpu_root: &std::path::Path,
) -> (usize, usize, usize) {
    let all: Vec<usize> = (0..total_cpus).collect();
    qwen4_thread_tiers_for_mask(&all, total_cpus, sysfs_cpu_root, false)
}

#[cfg(any(test, feature = "flash"))]
fn qwen4_thread_tiers_for_mask(
    allowed: &[usize],
    total_cpus: usize,
    sysfs_cpu_root: &std::path::Path,
    elite: bool,
) -> (usize, usize, usize) {
    if let Ok(data) = sched::placement::read_cpu_tree(sysfs_cpu_root) {
        if let Ok(placed) =
            sched::placement::select_with_stride(&data, None, Some(allowed), total_cpus, false)
        {
            if placed.cpus.len() < total_cpus {
                let prime_n = placed.cpus.len();
                let dec = prime_n.clamp(1, 8);
                let batch = prime_n.min(16);
                return (dec, batch, batch);
            }
        }
    }
    // Reserve CPU 0 (IRQs/OS) and one spare core for `oxe-npu-rpc` while
    // widening `threads_batch = 10` on 12-core X Elite so wide `T >= 12`
    // SAM/Burst-24 verification scales cleanly without 11/12-core preemption
    // stalls; `threads_prompt` keeps device NPU prefill on the 8-core team.
    match total_cpus {
        8 => return (6, 6, 7),
        10 => return (8, 8, 9),
        12 if elite && allowed.len() == 12 => return (8, 8, 10),
        12 => return (8, 8, 11),
        _ => {}
    }
    let batch = total_cpus.clamp(1, 64);
    let dec = if batch > 8 {
        8
    } else {
        batch.saturating_sub(2).max(4).min(batch)
    };
    (dec, batch, batch)
}

#[cfg(test)]
fn default_qwen4_threads_from(
    total_cpus: usize,
    sysfs_cpu_root: &std::path::Path,
) -> (usize, usize) {
    let (dec, _verify, prefill) = default_qwen4_thread_tiers_from(total_cpus, sysfs_cpu_root);
    (dec, prefill)
}

fn qwen4_thread_count(value: &str) -> Option<usize> {
    value.parse().ok().filter(|n| (1..=64).contains(n))
}

#[cfg(any(test, feature = "flash"))]
fn qwen4_thread_settings(
    defaults: (usize, usize),
    profile_width: Option<usize>,
    cli_decode: Option<usize>,
    cli_batch: Option<usize>,
    env: impl Fn(&str) -> Option<usize>,
) -> (usize, usize) {
    let pin = env("OXE_QWEN4_THREADS").or_else(|| env("OXE_THREADS"));
    let decode_pin = env("OXE_QWEN4_DECODE_THREADS");
    // Only a placement profile without thread pins sets both widths.
    if let (Some(n), None, None, None, None) =
        (profile_width, cli_decode, cli_batch, pin, decode_pin)
    {
        return (n, n);
    }
    let wide = cli_batch.or(pin).unwrap_or(defaults.1);
    let decode = cli_decode
        .or(pin)
        .unwrap_or_else(|| decode_pin.unwrap_or(defaults.0).min(wide));
    (decode, wide)
}

/// Set NPU runtime environment defaults only when the user has not overridden them.
/// Called single-threaded during server startup before opening the engine.
fn apply_npu_env_defaults(info: &model::dflash::NpuDeviceInfo) {
    if std::env::var_os("OXN_ATTENDED").is_none() {
        std::env::set_var("OXN_ATTENDED", "1");
    }
    if std::env::var_os("FASTRPC_LIB").is_none() {
        std::env::set_var("FASTRPC_LIB", &info.fastrpc_lib);
    }
    if std::env::var_os("DSP_LIBRARY_PATH").is_none() {
        std::env::set_var("DSP_LIBRARY_PATH", &info.dsp_library_path);
    }
}

// Explicit device requests still reach the device opener on a probe miss.
// Only auto may silently select the CPU at this point.
#[cfg(any(test, feature = "flash"))]
fn resolve_qwen4_npu(
    mode: Option<&str>,
    enabled: bool,
    probe: impl FnOnce() -> Option<model::dflash::NpuDeviceInfo>,
) -> Option<&str> {
    let mode = mode?;
    let auto = mode.eq_ignore_ascii_case("auto");
    if enabled && (auto || mode.eq_ignore_ascii_case("device")) {
        if let Some(info) = probe() {
            apply_npu_env_defaults(&info);
            return Some("device");
        }
    }
    (!auto).then_some(mode)
}

// Only the native MTP driver conflicts with Hexagon. DSpark and both
// self-speculation drivers can prefill independently of draft depth.
fn resolve_oxe_npu(
    mode: &str,
    auto_compatible: bool,
    explicit_ubatch: Option<usize>,
    probe: impl FnOnce() -> bool,
) -> Option<(&str, usize)> {
    let backend = if mode.eq_ignore_ascii_case("auto") {
        if !auto_compatible || !probe() {
            return None;
        }
        "device"
    } else {
        mode
    };
    Some((
        backend,
        explicit_ubatch.unwrap_or(server::defaults::OXE_NPU_UBATCH),
    ))
}

fn flash_cache_policy(engine: &str, auto: bool, floor_mib: Option<u64>) -> (bool, u64) {
    let flash = matches!(engine, "qwen4" | "flash");
    (
        flash && auto,
        floor_mib.unwrap_or(if flash { 1024 } else { 0 }),
    )
}

#[cfg(any(test, feature = "flash"))]
fn qwen4_cache_limit_mib(gib: f64, existing: Option<&str>) -> Result<u64, &'static str> {
    let mib = (gib * 1024.0) as u64;
    if mib == 0 || mib.checked_mul(1 << 20).is_none() {
        return Err("Qwen4 cache must fit in bytes and be at least 1 MiB");
    }
    let Some(value) = existing else {
        return Ok(mib);
    };
    let limit = value
        .parse::<u64>()
        .ok()
        .filter(|n| n.checked_mul(1 << 20).is_some())
        .ok_or("invalid OXE_QWEN4_EXPERT_LIMIT_MIB")?;
    Ok(mib.min(limit))
}

fn sampled_speculation(enabled: Option<bool>) -> bool {
    enabled.unwrap_or(true)
}

/// Default `--ctx-checkpoints` (v0.5.5: raised from 4 to 12 so 8 turn checkpoints survive cleanly
/// beyond the 4 slots reserved for anchor/query/tail).
const DEFAULT_CTX_CHECKPOINTS: usize = 12;

/// Default `--turn-checkpoints` (v0.5.5: up to 8 turn checkpoints in the 12-slot default budget).
const DEFAULT_TURN_CHECKPOINTS: usize = 8;

/// Resolve effective turn checkpoints from `--ctx-checkpoints` and `--turn-checkpoints`.
fn resolved_turn_checkpoints(checkpoints: usize, turn_checkpoints: usize) -> usize {
    turn_checkpoints.min(checkpoints.saturating_sub(4))
}

/// FITQ2 uses a stable grid for strict prompt arithmetic and snapshot reuse.
fn resolved_msg_split(prefill_split: Option<bool>, engine: &str) -> bool {
    prefill_split.unwrap_or(engine != "fitq2")
}

/// Parse `--idle-reprefill [on|off|true|false|1|0]` or `--no-idle-reprefill`.
/// Returns `(enabled, args_consumed)` when recognized.
fn parse_idle_reprefill_flag(flag: &str, next: Option<&str>) -> Option<(bool, usize)> {
    match flag {
        "--idle-reprefill" => match next {
            Some("off" | "0" | "false") => Some((false, 2)),
            Some("on" | "1" | "true") => Some((true, 2)),
            _ => Some((true, 1)),
        },
        "--no-idle-reprefill" => Some((false, 1)),
        _ => None,
    }
}

fn session_ram_bytes(explicit: Option<usize>) -> usize {
    explicit.unwrap_or_else(|| {
        server::cache::default_session_ram_bytes(server::cache::meminfo().0) as usize
    })
}

fn nano_kv_flags(quant: &str) -> (&'static str, &'static str) {
    match quant {
        "q8_0" => ("1", "off"),
        "q4_0" => ("0", "on"),
        _ => ("0", "off"),
    }
}

#[test]
fn nano_kv_overrides_reset_both_formats() {
    assert_eq!(nano_kv_flags("f16"), ("0", "off"));
    assert_eq!(nano_kv_flags("q8_0"), ("1", "off"));
    assert_eq!(nano_kv_flags("q4_0"), ("0", "on"));
}

fn nano_prefill(mode: Option<&str>) -> Result<&'static str, String> {
    match mode {
        None | Some("none" | "off") => Ok("off"),
        Some("device") => Ok("on"),
        Some("auto") => Ok("auto"),
        Some("emu") => Ok("emu"),
        _ => Err("invalid Nano prefill backend".into()),
    }
}
fn nano_prefill_override(
    flag: Option<&str>,
    inherited: bool,
) -> Result<Option<&'static str>, String> {
    if inherited && !matches!(flag, Some("none" | "off")) {
        return Ok(None);
    }
    nano_prefill(flag).map(Some)
}
#[test]
fn nano_prefill_modes() {
    for (flag, value) in [
        ("none", "off"),
        ("device", "on"),
        ("auto", "auto"),
        ("emu", "emu"),
    ] {
        assert_eq!(nano_prefill(Some(flag)).unwrap(), value);
    }
    assert_eq!(nano_prefill_override(None, true).unwrap(), None);
    for flag in ["off", "none"] {
        assert_eq!(
            nano_prefill_override(Some(flag), true).unwrap(),
            Some("off")
        );
    }
    assert!(nano_prefill(Some("bad")).is_err());
}
fn main() {
    // Still single-threaded. Configure libomp before any ggml call can initialize it.
    #[cfg(target_os = "macos")]
    {
        let env = std::env::vars_os().collect();
        for (key, value) in server::defaults::darwin_omp_defaults(&env, sched::performance_cpus()) {
            std::env::set_var(key, value);
        }
    }
    if std::env::args().skip(1).collect::<Vec<_>>() == ["--version"] {
        // Before any CPU, model or port work: a release check must work on any machine.
        println!("oxe-server {}", build_version());
        return;
    }
    server::startup_check::run(USAGE); // lane G (v0.1.3): CPU features, OXE_* env, --help / --check-args, EPIPE
    let args = server::upgrade::first_launch(std::env::args().skip(1).collect());
    if args.iter().any(|a| a == "--layers") {
        return oxe_mesh::peer::prefill::cli::worker(&args).unwrap_or_else(|e| {
            eprintln!("mesh worker error {e}");
            std::process::exit(2)
        });
    }
    let mut model = None;
    let mut alias = None;
    let mut image_fast = true;
    let mut image_turbo = true;
    let mut fast_alias: Option<String> = None;
    let mut no_fast_alias = false;
    let mut turbo_alias: Option<String> = None;
    let mut host = "127.0.0.1".to_string();
    let mut api_key_file: Option<String> = None;
    let mut api_keys: Vec<Vec<u8>> = Vec::new();
    let mut allow_hosts: Vec<String> = Vec::new();
    let mut port: u16 = 8080;
    let mut n_ctx: usize = 16384;
    let mut context_explicit = false;
    let mut kv_grow = false;
    let mut checkpoints: usize = DEFAULT_CTX_CHECKPOINTS;
    let mut kwargs = Map::new();
    let mut reasoning_format = chat::ReasoningFormat::Deepseek;
    let mut enable_thinking = true;
    let mut slots = false;
    let mut idle_reprefill = true;
    // #23: the stub is a protocol fixture, never a silent default. Without --engine, the native
    // engine is selected and an absent or unsupported architecture refuses before any weights
    // are mapped.
    let mut multimodal = false;
    let mut fitq_streamed = false;
    let mut fitq_hot = None;
    let mut fitq_preverified = false;
    let mut engine = "oxe".to_string();
    let mut stub_reply = "Hello from the oxe stub engine.".to_string();
    let mut stub_prefill_us: u64 = 0;
    let mut stub_decode_us: u64 = 0;
    let mut oxe_cpus: Option<String> = None;
    let mut oxe_prefill_cpus: Option<String> = None;
    let mut prepare = prepare_flags::Flags::default();
    let mut prefill_flag: Option<String> = None;
    #[cfg(feature = "npu-prefill")]
    let mut oxe_npu_go_file: Option<String> = None;
    let mut oxe_gpu_prefill: Option<String> = None;
    let mut kv_quant = None;
    let mut oxe_idle_release_secs: u64 = 0;
    let mut ubatch = model::engine::UBATCH;
    let mut ubatch_set = false;
    // --engine flash (cargo feature `flash`): Qwen3.8-Flash-Next, graph port + streaming experts
    let mut qwen4_decode = None;
    let mut qwen4_batch = None;
    let mut flash_threads: usize = 4;
    let mut flash_threads_set = false;
    let mut flash_threads_batch: usize = 6;
    let mut flash_threads_batch_set = false;
    let mut flash_cache_gib: f64 = 16.0;
    let mut flash_cache_gib_set = false;
    let mut flash_exact = false;
    let mut flash_io_cpu: Option<usize> = None;
    // G4 prefill compute switches (default on, fast path) and the warm-up read gate (default off)
    let mut flash_sw = server::flash_switches::FlashSwitches::default();
    // W4-I prefill policy: order (default on), read-ahead (auto | N), FP-8 pass size (0 = off | N | auto = 8192),
    // IO CPUs during a batched prefill (comma list; empty = same as --flash-io-cpu)
    let mut flash_pf_order = true;
    let mut flash_pf_order_last = false; // F123: --flash-pf-order 2
                                         // G4' (2026-11-11): order on, read-ahead off, FP-8 off, no per-phase IO core
    let mut flash_pf_readahead: Option<usize> = Some(0);
    let mut flash_cache_auto = false;
    let mut flash_admit_harness: Option<f64> = None;
    // O-27: preferred tier (`--flash-cache-pref auto|20|18|16|14`); implies `--flash-cache-gib auto`
    #[allow(unused_mut)]
    let mut flash_cache_pref: Option<f64> = None;
    let mut flash_cache_pref_set = false;
    // O-27: active-desktop resident floor of the swap-tolerant rule (explicit 20 / 18 preference only)
    let mut flash_desktop_floor: f64 = 3.0;
    // O-27 PSI guard thresholds, percent avg10 (0 = off)
    // release main: off by default like installed Flash 4b6ab92 until ticket 064 qualifies ae55e0c
    let mut flash_psi_some: f64 = 0.0;
    let mut flash_psi_full: f64 = 0.0;
    let mut flash_admit_dry_run = false;
    let mut flash_pf_admit = true;
    let mut flash_fuse: i32 = 0;
    let mut flash_pf_max_pass: usize = 0;
    let mut flash_io_cpu_prefill: Vec<usize> = Vec::new();
    // F-IO: the expert sidecar to read (default ~/.cache/local-ai/snapdragon-engine/flash/experts-r4.bin), e.g. the
    // unencrypted copy /var/lib/local-ai-models/flash/experts-r4.bin (its .json manifest must sit next to it)
    let mut flash_sidecar: Option<std::path::PathBuf> = None;
    // F-LOOKAHEAD: expert lookahead table (LAT2); off unless given
    let mut flash_lookahead: Option<std::path::PathBuf> = None;
    let mut flash_la_max: usize = 2;
    let mut flash_la_pending: usize = 2;
    let mut flash_cache_lfu = true; // LFU + built-in quota weights: the Flash default since ticket 035 (lossless)
    let mut flash_quota_weights: Option<String> = None;
    // M3.1 speculative decoding: llama-server's --spec-type draft-mtp / --spec-draft-n-max.
    // None = the model's default (server::oxe_engine::default_mtp_depth)
    #[cfg(feature = "flash")]
    let mut force_dflash2 = false;
    let mut spec_mtp: Option<bool> = None;
    let mut draft_n_max: Option<usize> = None;
    let mut repeat_watchdog: usize = 0;
    let mut cache_k = "f16".to_string();
    let mut cache_v = "f16".to_string();
    // --mtp-head GGUF: the MTP block from a sidecar GGUF (tools/extract_mtp_head.py), e.g. Qwen3.6's
    // head for Ornith; default: `<model>.mtp-head.gguf` next to the model if it exists
    let mut mtp_head: Option<String> = None;
    // --draft-model / -md / --oxe-dspark GGUF: external DFlash/DSpark draft model (auto-detected via
    // general.architecture == "dflash")
    let mut draft_model: Option<String> = None;
    // --mtp-tune FILE: measured MTP depth per context bucket (tools/mtp_tune.py); default:
    // `<model>.mtp-tune.json` next to the model if present
    let mut mtp_tune: Option<String> = None;
    // F82: no MTP speculation at or beyond this context position (--mtp-max-ctx N; unset = no cap)
    let mut mtp_max_ctx: Option<usize> = None;
    // v0.5.11: exact Leviathan rejection sampling (T > 0) enabled by default (`--no-mtp-sampled` disables)
    let mut mtp_sampled = None;
    let mut prompt_cache = true;
    let mut prefix_dir: Option<String> = None;
    let mut prefix_max: u64 = 4 << 30;
    let mut prefix_min: usize = 1024;
    let mut prefix_ttl_h: u64 = 0;
    let mut prefix_save_floor_mib: Option<u64> = None;
    let mut turn_checkpoints: usize = DEFAULT_TURN_CHECKPOINTS;
    let mut session_ram: Option<usize> = None;
    let mut park_min: usize = 512;
    let mut park_disk_min: usize = 0;
    let mut session_dir: Option<String> = None;
    let mut session_max: u64 = 8 << 30;
    let mut session_ttl_h: u64 = 24;
    let mut prefill_split: Option<bool> = None;
    let mut hotset: Option<String> = None;
    let mut ledger: Option<String> = None;
    let mut state_dir: Option<String> = None;
    let mut state_budget: u64 = 64_000_000_000;
    let mut state_ttl: u64 = 7 * 24 * 3600;
    let mut state_min: usize = 1024;
    let mut state_strict = false;
    // v0.1.3 cache-deep switches (see USAGE)
    let mut pre_think: usize = 2;
    let mut user_snaps: usize = 0;
    let mut user_window: usize = 16 << 10;
    let mut state_snaps: usize = server::state_store::MAX_SNAPS;
    let mut park_write = true;
    let mut session_writes = String::from("auto");
    let mut offlock = true;
    let mut budget_global = true;
    let mut i = 0;
    let need = |i: usize| -> String {
        args.get(i + 1).cloned().unwrap_or_else(|| {
            eprintln!("missing value for {}\n{USAGE}", args[i]);
            std::process::exit(2)
        })
    };
    while i < args.len() {
        let a = args[i].as_str();
        let mut used = 2;
        match a {
            "--model" | "-m" => model = Some(need(i)),
            "--streamed-experts" => {
                fitq_streamed = true;
                used = 1;
            }
            "--fitq-preverified" => {
                fitq_preverified = true;
                used = 1;
            }
            "--hot-experts-bytes" => {
                fitq_hot = Some(need(i).parse::<u64>().unwrap_or_else(|_| {
                    eprintln!("invalid FITQ cache size");
                    std::process::exit(2)
                }))
            }
            "--multimodal" => {
                multimodal = true;
                used = 1;
            }
            "--alias" | "-a" => alias = Some(need(i)),
            "--image-strict-default" => {
                image_fast = false;
                used = 1;
            }
            "--no-image-turbo" => {
                image_turbo = false;
                used = 1;
            }
            "--fast-alias" => {
                let v = need(i);
                if v.trim().is_empty() {
                    eprintln!("oxe-server: --fast-alias must be non-empty");
                    std::process::exit(2);
                }
                fast_alias = Some(v);
                no_fast_alias = false;
            }
            "--no-fast-alias" => {
                no_fast_alias = true;
                fast_alias = None;
                used = 1;
            }
            "--turbo-alias" => {
                let v = need(i);
                if v.trim().is_empty() {
                    eprintln!("oxe-server: --turbo-alias must be non-empty");
                    std::process::exit(2);
                }
                turbo_alias = Some(v);
            }
            "--host" => host = need(i),
            "--port" => port = need(i).parse().expect("--port"),
            "--kv-grow" => {
                kv_grow = true;
                used = 1;
            }
            "--ctx-size" | "-c" => {
                context_explicit = true;
                n_ctx = need(i).parse().expect("--ctx-size")
            }
            "--ctx-checkpoints" => checkpoints = need(i).parse().expect("--ctx-checkpoints"),
            "--chat-template-kwargs" => match serde_json::from_str::<Json>(&need(i)) {
                Ok(Json::Object(m)) => kwargs = m,
                _ => {
                    eprintln!("--chat-template-kwargs must be a JSON object");
                    std::process::exit(2)
                }
            },
            "--reasoning-format" => {
                reasoning_format = match need(i).as_str() {
                    "none" => chat::ReasoningFormat::None,
                    "auto" => chat::ReasoningFormat::Auto,
                    "deepseek" => chat::ReasoningFormat::Deepseek,
                    "deepseek-legacy" => chat::ReasoningFormat::DeepseekLegacy,
                    x => {
                        eprintln!("unknown reasoning format {x}");
                        std::process::exit(2)
                    }
                }
            }
            "--reasoning" => enable_thinking = !matches!(need(i).as_str(), "off" | "0" | "false"),
            "--slots" => {
                slots = true;
                used = 1
            }
            "--idle-reprefill" | "--no-idle-reprefill" => {
                let (on, n) =
                    parse_idle_reprefill_flag(a, args.get(i + 1).map(String::as_str)).unwrap();
                idle_reprefill = on;
                used = n;
            }
            "--engine" => engine = need(i),
            "--prompt-cache" => {
                prompt_cache = match need(i).as_str() {
                    "on" => true,
                    "off" => false,
                    _ => {
                        eprintln!("--prompt-cache expects on or off");
                        std::process::exit(2)
                    }
                }
            }
            "--prefix-cache" => prefix_dir = Some(need(i)),
            "--prefix-cache-max-bytes" => {
                prefix_max = need(i).parse().expect("--prefix-cache-max-bytes")
            }
            "--prefix-cache-min-tokens" => {
                prefix_min = need(i).parse().expect("--prefix-cache-min-tokens")
            }
            "--prefix-cache-ttl-h" => prefix_ttl_h = need(i).parse().expect("--prefix-cache-ttl-h"),
            "--prefix-cache-save-floor-mib" => {
                prefix_save_floor_mib =
                    Some(need(i).parse().expect("--prefix-cache-save-floor-mib"))
            }
            "--turn-checkpoints" => turn_checkpoints = need(i).parse().expect("--turn-checkpoints"),
            "--session-ram-bytes" => {
                session_ram = Some(need(i).parse().expect("--session-ram-bytes"))
            }
            "--park-min-tokens" => park_min = need(i).parse().expect("--park-min-tokens"),
            "--park-disk-min-bytes" => {
                park_disk_min = need(i).parse().expect("--park-disk-min-bytes")
            }
            "--session-cache" => session_dir = Some(need(i)),
            "--session-cache-writes" => {
                session_writes = need(i);
                if server::generate::legacy_session_writes(&session_writes, false, false).is_none()
                {
                    eprintln!("--session-cache-writes {session_writes}: auto|on|off");
                    std::process::exit(2)
                }
            }
            "--state-cache" => state_dir = Some(need(i)),
            "--state-budget-bytes" => state_budget = need(i).parse().expect("--state-budget-bytes"),
            "--state-ttl-secs" => state_ttl = need(i).parse().expect("--state-ttl-secs"),
            "--state-min-tokens" => state_min = need(i).parse().expect("--state-min-tokens"),
            "--state-cache-strict-build" => {
                state_strict = true;
                used = 1;
            }
            "--pre-think-snapshots" => pre_think = need(i).parse().expect("--pre-think-snapshots"),
            "--turn-user-window" => user_window = need(i).parse().expect("--turn-user-window"),
            "--user-snapshots" => user_snaps = need(i).parse().expect("--user-snapshots"),
            "--state-snaps" => {
                state_snaps = need(i)
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .expect("--state-snaps: a number >= 1")
            }
            "--state-park-write" | "--state-write-offlock" => {
                let on = match need(i).as_str() {
                    "on" | "1" | "true" => true,
                    "off" | "0" | "false" => false,
                    x => {
                        eprintln!("{a} {x}: on|off");
                        std::process::exit(2)
                    }
                };
                match a {
                    "--state-park-write" => park_write = on,
                    _ => offlock = on,
                }
            }
            "--state-budget-scope" => {
                budget_global = match need(i).as_str() {
                    "global" => true,
                    "own" => false,
                    x => {
                        eprintln!("--state-budget-scope {x}: global|own");
                        std::process::exit(2)
                    }
                };
                // read by StateStore::open, whose start-up pass already applies the budget (single-threaded here)
                std::env::set_var(
                    "OXE_STATE_BUDGET_SCOPE",
                    if budget_global { "global" } else { "own" },
                );
            }
            // F123 (lane G): protect hot residents in a batched Flash op; the flag sets the engine's switch
            "--flash-pf-protect-hot" => std::env::set_var(
                "OXE_FLASH_PF_PROTECT_HOT",
                match need(i).as_str() {
                    "1" | "on" => "1",
                    "0" | "off" => "0",
                    x => {
                        eprintln!("--flash-pf-protect-hot {x}: 0|1");
                        std::process::exit(2)
                    }
                },
            ),
            "--echo-compact-bytes" => std::env::set_var(
                "OXE_ECHO_COMPACT_BYTES",
                need(i)
                    .parse::<u64>()
                    .expect("--echo-compact-bytes")
                    .to_string(),
            ),
            "--ledger" => ledger = Some(need(i)),
            "--api-key-file" => api_key_file = Some(need(i)),
            "--api-key" => {
                eprintln!("oxe-server: --api-key is visible to other local users in the process list; prefer --api-key-file");
                api_keys.push(need(i).trim().as_bytes().to_vec())
            }
            "--allow-host" => allow_hosts.push(need(i).trim().to_ascii_lowercase()),
            // S8: read by State::new (single-threaded here)
            "--default-max-tokens" => std::env::set_var(
                "OXE_DEFAULT_MAX_TOKENS",
                need(i)
                    .parse::<u32>()
                    .expect("--default-max-tokens")
                    .to_string(),
            ),
            "--sse-keepalive" => std::env::set_var(
                "OXE_SSE_KEEPALIVE_SECS",
                need(i)
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .expect("--sse-keepalive")
                    .to_string(),
            ),
            "--stream-stall-timeout" => std::env::set_var(
                "OXE_STREAM_STALL_SECS",
                need(i)
                    .parse::<f64>()
                    .ok()
                    .filter(|v| *v > 0.0)
                    .expect("--stream-stall-timeout")
                    .to_string(),
            ),
            "--session-cache-max-bytes" => {
                session_max = need(i).parse().expect("--session-cache-max-bytes")
            }
            "--session-cache-ttl-hours" => {
                session_ttl_h = need(i).parse().expect("--session-cache-ttl-hours")
            }
            "--prefill-split" => {
                prefill_split = Some(match need(i).as_str() {
                    "messages" => true,
                    "grid" => false,
                    x => {
                        eprintln!("--prefill-split {x}: grid|messages");
                        std::process::exit(2)
                    }
                })
            }
            "--flash-hotset" => hotset = Some(need(i)),
            "--flash-attn-tile"
            | "--flash-dense-gemm"
            | "--flash-expert-tile"
            | "--flash-warmup" => {
                if let Err(e) = flash_sw.parse_flag(a, &need(i)) {
                    eprintln!("oxe-server: {e}");
                    std::process::exit(2)
                }
            }
            "--stub-reply" => stub_reply = need(i),
            // test aid for client contract jobs (stub engine only): a slow prefill, so keepalive
            // comments and queueing can be observed over HTTP without a model
            "--stub-prefill-us" => {
                stub_prefill_us = need(i).parse::<u64>().expect("--stub-prefill-us")
            }
            // test aid (stub engine only): a slow decode, so fair slicing can be observed over HTTP
            "--stub-decode-us" => {
                stub_decode_us = need(i).parse::<u64>().expect("--stub-decode-us")
            }
            // fair time-slicing between generations (fair.rs); read by State::new
            "--fair-quantum-ms" => std::env::set_var(
                "OXE_FAIR_QUANTUM_MS",
                need(i)
                    .parse::<u32>()
                    .ok()
                    .filter(|&v| v <= 600_000)
                    .expect("--fair-quantum-ms (0..=600000)")
                    .to_string(),
            ),
            // CACHE-PERFECT ECHO (echo.rs): on by default; read by State::new from the environment
            "--echo" => std::env::set_var(
                "OXE_ECHO",
                if matches!(need(i).as_str(), "off" | "0" | "false") {
                    "0"
                } else {
                    "1"
                },
            ),
            // MTP acceptance guard (mtp_guard.rs): validated here, since the start-up check ran before the flags
            "--mtp-guard" => {
                let v = need(i);
                if let Err(e) = server::mtp_guard::parse(&v) {
                    eprintln!("--mtp-guard {v}: {e}");
                    std::process::exit(2)
                }
                std::env::set_var("OXE_MTP_GUARD", v)
            }
            "--echo-max-tokens" => std::env::set_var(
                "OXE_ECHO_MAX_TOKENS",
                need(i)
                    .parse::<usize>()
                    .expect("--echo-max-tokens")
                    .to_string(),
            ),
            "--echo-ttl-secs" => std::env::set_var(
                "OXE_ECHO_TTL_SECS",
                need(i).parse::<u64>().expect("--echo-ttl-secs").to_string(),
            ),
            "--oxe-cpus" => oxe_cpus = Some(need(i)),
            "--oxe-prefill-cpus" => oxe_prefill_cpus = Some(need(i)),
            "--threads" => qwen4_decode = qwen4_thread_count(&need(i)),
            "--threads-batch" => qwen4_batch = qwen4_thread_count(&need(i)),
            "--flash-threads" => {
                flash_threads_set = true;
                flash_threads = need(i).parse().unwrap_or(4);
            }
            "--flash-threads-batch" => {
                flash_threads_batch_set = true;
                flash_threads_batch = need(i).parse().unwrap_or(6);
            }
            "--flash-cache-gib" | "--flash-cache" => {
                // fail loudly: a typo must never silently become another cache size (admission is sized for the flag)
                let v = need(i);
                flash_cache_gib_set = true;
                flash_cache_auto = v == "auto";
                flash_cache_gib = match v.parse::<f64>() {
                    _ if v == "auto" => flash_cache_gib,
                    Ok(g) if g.is_finite() && g > 0.0 => g,
                    _ => {
                        eprintln!(
                            "oxe-server: --flash-cache-gib {v:?}: not a positive number of GiB"
                        );
                        std::process::exit(2);
                    }
                };
            }
            "--flash-io-cpu" => flash_io_cpu = need(i).parse().ok(),
            "--flash-admit-harness-gib" => {
                let v = need(i);
                flash_admit_harness = match v.parse::<f64>() {
                    Ok(g) if g.is_finite() && g >= 0.0 => Some(g),
                    _ => {
                        eprintln!(
                            "oxe-server: --flash-admit-harness-gib {v:?}: not a number of GiB >= 0"
                        );
                        std::process::exit(2);
                    }
                };
            }
            "--flash-cache-pref" => {
                let v = need(i);
                #[cfg(feature = "flash")]
                {
                    flash_cache_pref =
                        qwen4exp::pf_plan::parse_cache_pref(&v).unwrap_or_else(|e| {
                            eprintln!("oxe-server: {e}");
                            std::process::exit(2)
                        });
                }
                #[cfg(not(feature = "flash"))]
                let _ = v;
                flash_cache_pref_set = true;
            }
            "--oxe-w4a8-moe" | "--oxe-w8a8" | "--oxe-npu-attn" | "--oxe-placement" => {
                prepare
                    .parse(a, &need(i))
                    .unwrap_or_else(prepare_flags::invalid);
            }
            "--oxe-npu-prefill" => {
                prefill_flag = Some(need(i).trim().to_ascii_lowercase());
            }
            "--oxe-npu-go-file" => {
                let path = need(i);
                #[cfg(feature = "npu-prefill")]
                {
                    oxe_npu_go_file = Some(path);
                }
                #[cfg(not(feature = "npu-prefill"))]
                let _ = path;
            }
            "--oxe-gpu-prefill" => oxe_gpu_prefill = Some(need(i)),
            "--oxe-kv-quant" => {
                let v = need(i);
                if !matches!(v.as_str(), "f16" | "q8_0" | "q4_0") {
                    eprintln!("oxe-server: --oxe-kv-quant {v:?}: expected f16, q8_0 or q4_0");
                    std::process::exit(2);
                }
                kv_quant = Some(v);
            }
            "--oxe-idle-release-secs" => {
                let v = need(i);
                oxe_idle_release_secs = match v.parse::<u64>() {
                    Ok(n) => n,
                    Err(_) => {
                        eprintln!("oxe-server: --oxe-idle-release-secs {v:?}: non-negative integer seconds");
                        std::process::exit(2);
                    }
                };
            }
            "--flash-desktop-floor-gib" | "--flash-psi-some" | "--flash-psi-full" => {
                let v = need(i);
                let g = match v.parse::<f64>() {
                    Ok(g) if g.is_finite() && g >= 0.0 => g,
                    _ => {
                        eprintln!("oxe-server: {a} {v:?}: a number >= 0");
                        std::process::exit(2);
                    }
                };
                match a {
                    "--flash-desktop-floor-gib" => flash_desktop_floor = g,
                    "--flash-psi-some" => flash_psi_some = g,
                    _ => flash_psi_full = g,
                }
            }
            "--flash-admit-dry-run" => {
                flash_admit_dry_run = true;
                used = 1
            }
            "--flash-pf-admit" => flash_pf_admit = need(i) != "0",
            "--flash-fuse" => {
                let v = need(i);
                flash_fuse = match v.parse::<i32>() {
                    Ok(f) if (0..=63).contains(&f) => f,
                    _ => {
                        eprintln!("oxe-server: --flash-fuse {v:?}: a bitmask 0..63");
                        std::process::exit(2);
                    }
                };
            }
            "--flash-pf-order" => {
                let v = need(i);
                flash_pf_order = v != "0";
                flash_pf_order_last = v == "2";
            }
            "--flash-pf-readahead" => flash_pf_readahead = need(i).parse().ok(), // "auto" (or anything not a number) = auto
            "--flash-pf-max-pass" => {
                flash_pf_max_pass = if need(i) == "auto" {
                    8192
                } else {
                    need(i).parse().unwrap_or(0)
                }
            }
            "--flash-io-cpu-prefill" => {
                flash_io_cpu_prefill = need(i).split(',').filter_map(|x| x.parse().ok()).collect()
            }
            "--flash-sidecar" => flash_sidecar = Some(std::path::PathBuf::from(need(i))),
            "--flash-lookahead" => flash_lookahead = Some(std::path::PathBuf::from(need(i))),
            "--flash-la-max" => {
                flash_la_max = need(i).parse().unwrap_or_else(|_| {
                    eprintln!("--flash-la-max: not a number");
                    std::process::exit(2)
                })
            }
            "--flash-la-pending" => {
                flash_la_pending = need(i).parse().unwrap_or_else(|_| {
                    eprintln!("--flash-la-pending: not a number");
                    std::process::exit(2)
                })
            }
            "--flash-cache-policy" => flash_cache_lfu = need(i) != "clock",
            "--flash-quota-weights" => flash_quota_weights = Some(need(i)),
            "--flash-exact" => {
                flash_exact = true;
                used = 1
            }
            "--ubatch-size" | "-ub" => {
                ubatch_set = true;
                ubatch = need(i).parse().unwrap_or_else(|_| {
                    eprintln!("--ubatch-size: not a number");
                    std::process::exit(2)
                })
            }
            "--spec-type" => {
                for t in need(i).split(',') {
                    #[cfg(feature = "flash")]
                    {
                        force_dflash2 = matches!(t, "draft-dflash" | "draft-dflash2");
                    }
                    match t {
                        "mtp" => {
                            spec_mtp = Some(true);
                            // Explicit native selection suppresses companion discovery only.
                            draft_model.get_or_insert_with(|| "none".to_string());
                        }
                        "draft-mtp" | "draft-dspark" | "draft-dflash" | "draft-dflash2" => {
                            spec_mtp = Some(true)
                        }
                        "none" => spec_mtp = Some(false),
                        // prompt-lookup drafting (WP-D2) was removed in v0.2.0 (dead code: <= +3.4%)
                        "lookup" | "ngram-simple" => {
                            eprintln!("--spec-type {t}: prompt-lookup drafting was removed in v0.2.0; use draft-mtp, draft-dspark, draft-dflash2, or none");
                            std::process::exit(2)
                        }
                        x => eprintln!("--spec-type {x}: not supported by oxe-server (draft-mtp, draft-dspark, draft-dflash2, none); ignored"),
                    }
                }
            }
            "--draft-model" | "-md" | "--oxe-dspark" => {
                let v = need(i);
                if v.trim().eq_ignore_ascii_case("none") {
                    draft_model = Some("none".to_string());
                } else {
                    draft_model = Some(v);
                    if spec_mtp.is_none() {
                        spec_mtp = Some(true);
                    }
                }
            }
            "--spec-draft-n-max" => {
                draft_n_max = Some(need(i).parse().expect("--spec-draft-n-max"))
            }
            "--draft" | "--draft-max" | "--draft-n" => {
                draft_n_max = Some(need(i).parse().expect("--draft"));
                spec_mtp = Some(true);
            }
            // llama-server's KV cache types (were ignored): f16 (default) or q8_0 per K and V
            "--cache-type-k" | "-ctk" => cache_k = need(i),
            "--cache-type-v" | "-ctv" => cache_v = need(i),
            "--mtp-sampled" => {
                mtp_sampled = Some(true);
                used = 1
            }
            "--no-mtp-sampled" => {
                mtp_sampled = Some(false);
                used = 1
            }
            "--mtp" => {
                spec_mtp = Some(true);
                used = 1
            }
            // weights: file-backed cache mapping (default) or an anonymous THP arena; --mlock locks
            // the weights or the server does not start (set before the engine opens, single-threaded)
            "--oxe-weights" => std::env::set_var("OXE_WEIGHTS", need(i)),
            "--mlock" => {
                std::env::set_var("OXE_MLOCK", "1");
                used = 1
            }
            "--repeat-watchdog" => repeat_watchdog = need(i).parse().expect("--repeat-watchdog"),
            "--mtp-head" => mtp_head = Some(need(i)),
            "--mtp-tune" => mtp_tune = Some(need(i)),
            // set before the engine reads them (single-threaded here)
            "--pf-group-t1" => std::env::set_var(
                "OXE_PF_GROUP_T1",
                need(i).parse::<usize>().expect("--pf-group-t1").to_string(),
            ),
            "--pf-group-t2" => std::env::set_var(
                "OXE_PF_GROUP_T2",
                need(i).parse::<usize>().expect("--pf-group-t2").to_string(),
            ),
            // PREFILL-POLICY (v0.1.3 #2): validated here, read by the engine from the environment
            "--pf-attn" => {
                let v = need(i);
                if model::engine::PfAttn::parse(&v).is_none() {
                    eprintln!("--pf-attn {v}: auto|tiled|fa2|fa2x|pfg");
                    std::process::exit(2)
                }
                std::env::set_var("OXE_PF_ATTN", v.trim().to_ascii_lowercase())
            }
            "--pf-attn-auto-min-kv" => {
                let v = need(i);
                if model::engine::AutoPolicy::parse_min_kv(&v).is_none() {
                    eprintln!("--pf-attn-auto-min-kv {v}: a position count or legacy");
                    std::process::exit(2)
                }
                std::env::set_var("OXE_PF_ATTN_AUTO_MIN_KV", v.trim().to_ascii_lowercase())
            }
            "--pf-attn-auto-kernel" => {
                let v = need(i);
                if model::engine::AutoPolicy::parse_kernel(&v).is_none() {
                    eprintln!("--pf-attn-auto-kernel {v}: fa2|fa2x|pfg");
                    std::process::exit(2)
                }
                std::env::set_var("OXE_PF_ATTN_AUTO_KERNEL", v.trim().to_ascii_lowercase())
            }
            // v0.1.4 PFG kernel parameters: validated here, read by the engine from the environment
            "--pf-pfg-fold" | "--pf-pfg-ch" | "--pf-pfg-tb" | "--pf-pfg-mk" => {
                let v = need(i).trim().to_ascii_lowercase();
                let key = match a {
                    "--pf-pfg-fold" => "OXE_PF_PFG_FOLD",
                    "--pf-pfg-ch" => "OXE_PF_PFG_CH",
                    "--pf-pfg-tb" => "OXE_PF_PFG_TB",
                    _ => "OXE_PF_PFG_MK",
                };
                if model::engine::GParams::try_from_lookup(|k| (k == key).then(|| v.clone()))
                    .is_none()
                {
                    let flag = a;
                    eprintln!("{flag} {v}: fold 16|32|QK:PV, ch 32..256 (multiple of 32), tb 8|16|32, mk ld1r|elem");
                    std::process::exit(2)
                }
                std::env::set_var(key, v)
            }
            // v0.1.4 DEC-PB: V^T . p kernel of the tiled decode / verify attention; bit-identical,
            // so outside the state identity (read by the engine from the environment)
            "--attn-out" => {
                let v = need(i);
                if model::engine::AttnOut::parse(&v).is_none() {
                    eprintln!("--attn-out {v}: legacy|pb (pb<N>: block of N positions, multiple of 32 in [32, 4096])");
                    std::process::exit(2)
                }
                std::env::set_var("OXE_ATTN_OUT", v.trim().to_ascii_lowercase())
            }
            "--mtp-max-ctx" => mtp_max_ctx = Some(need(i).parse().expect("--mtp-max-ctx")),
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            _ => match IGNORED.iter().find(|(f, _)| *f == a) {
                Some((_, takes)) => used = if *takes { 2 } else { 1 },
                None => {
                    eprintln!("unknown argument {a}\n{USAGE}");
                    std::process::exit(2)
                }
            },
        }
        i += used;
    }
    // Claim a FITQ directory before generic directory or GGUF discovery.
    if matches!(engine.as_str(), "oxe" | "qwen4" | "fitq2") {
        if let Some(path) = model.as_deref() {
            match oxe_control::checkpoint::locate(path.as_ref()) {
                Ok(None) if engine == "fitq2" => {
                    prepare_flags::invalid("FITQ2 directory required".into())
                }
                Ok(None) => (),
                Ok(Some(folder))
                    if folder.is_dir()
                        && cfg!(all(
                            feature = "flash",
                            target_arch = "aarch64",
                            any(target_os = "linux", target_os = "macos")
                        )) =>
                {
                    engine = "fitq2".into();

                    if multimodal
                        || mtp_head.is_some()
                        || kv_quant.as_deref().is_some_and(|s| s != "q4_0")
                    {
                        eprintln!("FITQ inference requires text serving and the native KV layout");
                        std::process::exit(2);
                    }
                    kv_quant = None;
                }
                Ok(Some(_)) => {
                    eprintln!("FITQ inference backend requires a FITQ2 directory on Linux ARM64 or Apple Silicon with feature flash");
                    std::process::exit(2)
                }
                Err(e) => {
                    eprintln!("oxe-server: checkpoint discovery failed: {e}");
                    std::process::exit(2)
                }
            }
        }
    }
    if (fitq_hot.is_some() && !fitq_streamed)
        || ((fitq_streamed || fitq_preverified) && engine != "fitq2")
    {
        eprintln!("invalid FITQ launch options");
        std::process::exit(2)
    }
    let oxe_npu_prefill = prefill_flag
        .as_deref()
        .filter(|s| !matches!(*s, "none" | "off"));
    prepare
        .apply(oxe_npu_prefill.is_some(), &mut oxe_cpus)
        .unwrap_or_else(prepare_flags::invalid);
    if let Some(mode) = oxe_npu_prefill {
        if !mode.eq_ignore_ascii_case("auto")
            && !matches!(engine.as_str(), "oxe" | "qwen4" | "nemochonk" | "fitq2")
        {
            eprintln!(
                "oxe-server: --oxe-npu-prefill requires npu-prefill for oxe, nemochonk or FITQ2, or flash-npu for qwen4"
            );
            std::process::exit(2);
        }
    }
    if oxe_gpu_prefill.is_some() && !(engine == "qwen4" && cfg!(feature = "flash")) {
        eprintln!("oxe-server: --oxe-gpu-prefill needs engine=qwen4 (feature flash)");
        std::process::exit(2);
    }
    if let Some(v) = kv_quant.as_deref() {
        if engine == "oxe" {
            cache_k = if v == "f16" { "f16" } else { "q8_0" }.into();
            cache_v = v.into();
        } else if engine != "nemochonk"
            && (engine != "qwen4" || v == "f16" || !cfg!(feature = "flash"))
        {
            eprintln!("oxe-server: unsupported --oxe-kv-quant {v} for engine={engine}");
            std::process::exit(2);
        }
    }
    // B1: API key (fails closed: a named but unusable key file stops the server)
    match oxe_supervisor::client_auth::load_keys(api_key_file, "oxe-server") {
        Ok(keys) => api_keys.extend(keys),
        Err(e) => {
            eprintln!("oxe-server: {e}");
            std::process::exit(2)
        }
    }
    if api_keys.iter().any(|k| k.is_empty()) {
        eprintln!("oxe-server: empty API key");
        std::process::exit(2)
    }
    // S12: no LAN bind without a key (the Host check is a rebinding guard, not authentication)
    if let Err(e) = server::http::check_bind(&host, !api_keys.is_empty()) {
        eprintln!("oxe-server: {e}");
        std::process::exit(2)
    }
    // a specific non-loopback bind address is a Host name its clients use
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        if !ip.is_loopback() && !ip.is_unspecified() {
            allow_hosts.push(match ip {
                std::net::IpAddr::V6(v6) => format!("[{v6}]"),
                v4 => v4.to_string(),
            });
        }
    }
    let access = server::http::Access {
        port: 0,
        extra_hosts: allow_hosts,
        keys: api_keys,
    };
    if !access.keys.is_empty() {
        eprintln!("oxe-server: API key required on every route");
    }
    // O-27: a preference selects among the auto tiers; a fixed --flash-cache-gib N together with a preference is a
    // contradiction (which one would the user mean?)
    if flash_cache_pref_set {
        if flash_cache_gib_set && !flash_cache_auto {
            eprintln!("oxe-server: --flash-cache-pref needs --flash-cache-gib auto (or no --flash-cache-gib)");
            std::process::exit(2)
        }
        flash_cache_auto = true;
    }
    // All builds parse and validate Flash options. Only the Flash engine consumes them.
    #[cfg(not(feature = "flash"))]
    let _ = (
        &flash_admit_harness,
        &flash_cache_auto,
        &flash_cache_lfu,
        &flash_cache_pref,
        &flash_desktop_floor,
        &flash_exact,
        &flash_fuse,
        &flash_io_cpu,
        &flash_io_cpu_prefill,
        &flash_la_max,
        &flash_la_pending,
        &flash_lookahead,
        &flash_pf_admit,
        &flash_pf_max_pass,
        &flash_pf_order,
        &flash_pf_order_last,
        &flash_pf_readahead,
        &flash_psi_full,
        &flash_psi_some,
        &flash_quota_weights,
        &flash_sidecar,
        &qwen4_decode,
        &qwen4_batch,
        &flash_threads,
        &flash_threads_batch,
        &flash_threads_batch_set,
        &flash_threads_set,
    );
    // W5-C: print the `--flash-cache-gib auto` decision for this host now and exit (no model, QC-ADM)
    if flash_admit_dry_run {
        #[cfg(feature = "flash")]
        {
            let (d, line) = server::flash_engine::cache_decide_now(
                n_ctx,
                flash_admit_harness,
                flash_cache_pref,
                flash_desktop_floor,
            );
            println!("{line}");
            println!("{}", d.status_json());
            return;
        }
        #[cfg(not(feature = "flash"))]
        {
            eprintln!("--flash-admit-dry-run needs the `flash` feature");
            std::process::exit(2)
        }
    }
    let Some(model) = model else {
        eprintln!("{USAGE}");
        std::process::exit(2)
    };
    if engine == "image" && !kv_grow {
        let id = alias.unwrap_or_else(|| "image".into());
        let routes = image_flow::images::routes(
            &id,
            image_fast,
            fast_alias.or_else(|| image_fast.then(|| format!("{id}:fast"))),
            turbo_alias.or_else(|| image_turbo.then(|| format!("{id}:turbo"))),
        );
        if let Err(e) = server::images::serve(host, port, access, model, routes) {
            eprintln!("image engine: {e}");
            std::process::exit(1)
        }
        return;
    }
    let requested_model = model;
    let model = model::load::source_path(std::path::Path::new(&requested_model));
    let model = model.to_string_lossy().into_owned();
    // #23: refuse an absent/unsupported architecture here, from the GGUF header alone, before
    // the tokenizer, the engine or any weight mapping. The stub stays available only when the
    // caller asks for it with --engine stub.
    if engine == "oxe" && std::path::Path::new(&model).is_dir() {
        engine = if nemoexp::is_directory(model.as_ref()) {
            "nemochonk"
        } else {
            "mlx"
        }
        .into();
    }
    let mut model_arch = None;
    let mut is_nanbeige_looped = false;
    let mut transformer_sam = false;
    let mut tight_mini = None;
    #[cfg(feature = "npu-device")]
    let mut mini_npu = false;
    if engine == "oxe" {
        match gguf::Gguf::open(&model) {
            Ok(gguf) => {
                if gguf.header.architecture() == Some("nemochonk") {
                    engine = "nemochonk".into()
                } else if gguf::qwen4::is_35b(&gguf.header) {
                    engine = "qwen4".to_owned();
                } else {
                    match model::desc::ModelDesc::from_header(&gguf.header) {
                        Ok(desc) => {
                            server::routing::configure(
                                &gguf,
                                Some(&desc),
                                n_ctx,
                                Default::default(),
                            );
                            #[cfg(feature = "npu-device")]
                            {
                                mini_npu = model::npu_prefill::native_multi_pd_eligible(&desc);
                            }
                            model_arch = Some(desc.arch_kind());
                            tight_mini = model::weights::TightMiniCpm5::detect(&desc, &gguf);
                            transformer_sam = desc.transformer.is_some();
                            is_nanbeige_looped = desc.arch_kind() == model::desc::Arch::Nanbeige
                                && desc.num_loops >= 2;
                        }
                        Err(error) => {
                            let mut supported = model::desc::ARCHES.join(", ");
                            if cfg!(feature = "flash") {
                                supported.push_str(", Qwen4-35B-A3B");
                            }
                            eprintln!(
                                "oxe-server: {error}\n\
                                 oxe-server: this build runs {supported} weights only; {model} cannot be served.\n\
                                 oxe-server: pass --engine stub (protocol/template tests only, no weights) to serve without a model."
                            );
                            std::process::exit(1)
                        }
                    }
                }
            }
            Err(error) => {
                eprintln!(
                    "oxe-server: cannot read the model header of {model}: {error}\n\
                     oxe-server: pass --engine stub (protocol/template tests only, no weights) to serve without a model."
                );
                std::process::exit(1)
            }
        }
    }
    if matches!(engine.as_str(), "qwen4" | "nemochonk") {
        if let Ok(g) = gguf::Gguf::open(&model) {
            server::routing::configure(&g, None, n_ctx, Default::default());
        } else if engine == "nemochonk" {
            if let Ok(bytes) = nemoexp::inspect(model.as_ref()) {
                server::routing::configure_weights(
                    bytes,
                    bytes,
                    true,
                    None,
                    n_ctx,
                    Default::default(),
                );
            }
        }
    }
    if kv_grow && engine != "nemochonk" && (engine != "oxe" || !cfg!(target_os = "linux")) {
        eprintln!("--kv-grow requires the Linux oxe GGUF or nemochonk engine");
        std::process::exit(1);
    }
    #[cfg(not(feature = "flash"))]
    if engine == "qwen4" {
        eprintln!("Qwen4-35B-A3B needs oxe-server built with --features flash");
        std::process::exit(1);
    }
    if let Some(mode) = oxe_npu_prefill {
        if !mode.eq_ignore_ascii_case("auto") {
            let ok = (matches!(engine.as_str(), "oxe" | "nemochonk" | "fitq2")
                && cfg!(feature = "npu-prefill"))
                || (engine == "qwen4" && cfg!(feature = "flash-npu"));
            if !ok {
                eprintln!(
                    "oxe-server: --oxe-npu-prefill requires npu-prefill for oxe, nemochonk or FITQ2, or flash-npu for qwen4"
                );
                std::process::exit(2);
            }
        }
    }
    let route = server::routing::policy();
    let oxe_npu_prefill = oxe_npu_prefill.or_else(|| {
        (engine == "oxe"
            && cfg!(feature = "npu-device")
            && prefill_flag.is_none()
            && route.is_some_and(|r| r.prefill == oxe_ir::plan::BackendKind::Npu))
        .then_some("auto")
    });
    // O-27 / F122: the Flash cache tier is decided here, before anything of the model (tokenizer included) is read;
    // the engine then opens the chosen size, and /props reports the decision as engine_status.flash_cache
    #[allow(unused_mut)]
    let mut engine_status: Option<Json> = None;
    let (tier_cache, save_floor_mib) =
        flash_cache_policy(&engine, flash_cache_auto, prefix_save_floor_mib);
    #[cfg(not(feature = "flash"))]
    let _ = tier_cache;
    #[cfg(feature = "flash")]
    if tier_cache {
        let (d, line) = server::flash_engine::cache_decide_now(
            n_ctx,
            flash_admit_harness,
            flash_cache_pref,
            flash_desktop_floor,
        );
        eprintln!("oxe-server: {line}");
        let st = d.status_json();
        eprintln!("oxe-server: flash cache status {st}");
        engine_status = serde_json::from_str::<Json>(&st)
            .ok()
            .map(|v| serde_json::json!({ "flash_cache": v }));
        match d.cache_gib {
            Some(c) => {
                flash_cache_gib = c;
                flash_cache_auto = false;
            }
            None => {
                eprintln!("oxe-server: flash: ADMISSION REFUSED (--flash-cache-gib auto: not even 14 GiB fits)");
                std::process::exit(74)
            }
        }
    }
    // Qwen4 admits its own arena from live headroom. Apply the requested
    // ceiling before starting workers, preserving any tighter operator cap.
    #[cfg(feature = "flash")]
    if engine == "qwen4" && (tier_cache || flash_cache_gib_set) {
        let key = "OXE_QWEN4_EXPERT_LIMIT_MIB";
        let limit = qwen4_cache_limit_mib(flash_cache_gib, std::env::var(key).ok().as_deref())
            .unwrap_or_else(|e| {
                eprintln!("oxe-server: {e}");
                std::process::exit(2)
            });
        std::env::set_var(key, limit.to_string());
    }
    if let Some(Json::Bool(b)) = kwargs.get("enable_thinking") {
        enable_thinking = *b;
    }
    let mut tok = if engine == "fitq2" {
        #[cfg(all(
            feature = "flash",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        ))]
        {
            let (tok, _) = server::fitq_engine::tokenizer(model.as_ref()).unwrap_or_else(|e| {
                eprintln!("FITQ inference backend tokenizer: {e}");
                std::process::exit(1)
            });
            tok
        }
        #[cfg(not(all(
            feature = "flash",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        )))]
        {
            eprintln!(
                "FITQ inference backend requires Linux ARM64 or Apple Silicon with feature flash"
            );
            std::process::exit(2)
        }
    } else {
        tokenizer::Tokenizer::from_gguf(&model).unwrap_or_else(|e| {
            eprintln!("tokenizer: {e}");
            std::process::exit(1)
        })
    };
    if engine == "nemochonk" {
        if tok.n_vocab() != nemoexp::descriptor::Descriptor::VOCAB {
            eprintln!("wrong Nano tokenizer size");
            std::process::exit(1)
        }
        tok.chat_template
            .get_or_insert_with(|| chat::template::NEMOCHONK.into());
    }
    let model_name = alias.unwrap_or_else(|| {
        std::path::Path::new(&model)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned()
    });
    if !prompt_cache {
        checkpoints = 0;
        prefix_dir = None;
        session_dir = None;
        state_dir = None;
        session_ram = Some(0);
        idle_reprefill = false;
    }
    let turbo_alias = turbo_alias.or_else(|| {
        (!no_fast_alias
            && !model_name.ends_with(":fast")
            && !model_name.ends_with(":strict")
            && !model_name.ends_with(":turbo"))
        .then(|| format!("{model_name}:turbo"))
    });
    let fast_alias = if no_fast_alias {
        None
    } else {
        fast_alias.or_else(|| {
            (!model_name.ends_with(":fast")
                && !model_name.ends_with(":strict")
                && !model_name.ends_with(":turbo"))
            .then(|| format!("{model_name}:fast"))
        })
    };
    let cfg = Config {
        model_name,
        fast_alias,
        model_path: model.clone(),
        chat_opts: chat::ServerChatOptions {
            chat_template_kwargs: kwargs,
            reasoning_format,
            enable_thinking,
        },
        fingerprint: format!("oxe-{}", env!("CARGO_PKG_VERSION")),
        slots,
        idle_reprefill,
        engine_status,
    };
    let prefix = prefix_dir.map(|d| {
        let dir = if d == "default" {
            std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".cache/local-ai/snapdragon-engine/prefix")
        } else {
            std::path::PathBuf::from(d)
        };
        PrefixOpts {
            dir,
            max_bytes: prefix_max,
            min_tokens: prefix_min,
            ttl_h: prefix_ttl_h,
            save_floor_bytes: save_floor_mib << 20,
            model: std::path::PathBuf::from(&model),
        }
    });
    if engine == "nemochonk" && hotset.as_deref().is_none_or(|h| h == "default") {
        let path = std::path::Path::new(&model);
        let mut identity = server::prefix_store::model_id(path);
        if path.is_dir() {
            for i in 1..=4 {
                let shard = path.join(format!("consolidated-{i:05}-of-00004.safetensors"));
                if let Ok(m) = shard.metadata() {
                    identity.push_str(&format!(" shard={i},{}:{:?}", m.len(), m.modified()));
                }
            }
        }
        let key = server::prefix_store::sha256_hex(identity.as_bytes());
        hotset = std::env::var("HOME")
            .ok()
            .filter(|home| !home.is_empty())
            .map(|home| {
                format!("{home}/.cache/local-ai/snapdragon-engine/nemochonk/{key}/hotset.bin")
            });
    }
    let warm = hotset.filter(|h| h != "off").map(|h| {
        if h == "default" {
            std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join(".cache/local-ai/snapdragon-engine/flash/hotset.bin")
        } else {
            std::path::PathBuf::from(h)
        }
    });
    let sess = SessionOpts {
        prompt_cache,
        checkpoints,
        turn_checkpoints,
        session_ram: session_ram_bytes(session_ram),
        park_min,
        park_disk_min,
        dir: session_dir.map(std::path::PathBuf::from),
        max_bytes: session_max,
        ttl_h: session_ttl_h,
        model: std::path::PathBuf::from(&model),
        msg_split: resolved_msg_split(prefill_split, &engine),
        warm,
        ledger: ledger.map(std::path::PathBuf::from),
        state_dir: state_dir.map(|d| {
            if d == "default" {
                std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
                    .join(".cache/local-ai/snapdragon-engine/state")
            } else {
                std::path::PathBuf::from(d)
            }
        }),
        state_budget,
        state_ttl,
        state_min,
        state_strict,
        pre_think,
        user_snaps,
        user_window,
        state_snaps,
        park_write,
        offlock,
        budget_global,
        session_writes,
        idle_release_secs: oxe_idle_release_secs,
        turbo_alias,
    };
    match engine.as_str() {
        #[cfg(all(
            feature = "flash",
            any(target_os = "linux", target_os = "macos"),
            target_arch = "aarch64"
        ))]
        "fitq2" => {
            use qwen4exp::fitq_admission::FitqExpertResidency::*;
            let mode = if fitq_streamed {
                Streamed {
                    hot_bytes: fitq_hot.unwrap_or(4 << 30),
                }
            } else {
                Resident
            };
            let npu = match oxe_npu_prefill.or_else(|| prefill_flag.is_none().then_some("auto")) {
                Some("auto") => {
                    if cfg!(feature = "npu-device")
                        && model::dflash::probe_npu_device().is_some_and(|info| {
                            apply_npu_env_defaults(&info);
                            true
                        })
                    {
                        Some("auto")
                    } else {
                        None
                    }
                }
                Some("device") => {
                    if let Some(info) = model::dflash::probe_npu_device() {
                        apply_npu_env_defaults(&info);
                    }
                    Some("device")
                }
                Some("emu") => Some("emu"),
                None => None,
                _ => prepare_flags::invalid("invalid FITQ prefill backend".into()),
            };
            let info = oxe_control::checkpoint::inspect(model.as_ref())
                .unwrap_or_else(|e| prepare_flags::invalid(e.to_string()))
                .unwrap_or_else(|| prepare_flags::invalid("missing FITQ2 manifest".into()));
            let draft = draft_model
                .as_deref()
                .filter(|s| *s != "none")
                .map(std::path::Path::new);
            if force_dflash2 && draft.is_none() {
                prepare_flags::invalid::<()>("FITQ DFlash2 requires --draft-model".into());
            }
            let depth = if spec_mtp == Some(false)
                || (spec_mtp.is_none() && draft.is_none() && info.mtp_bytes == 0)
            {
                0
            } else if let Some(d) = draft {
                let limits = fitq::dflash::admission(d, n_ctx)
                    .unwrap_or_else(|e| prepare_flags::invalid(e.to_string()));
                draft_n_max
                    .unwrap_or(server::fitq_engine::DEFAULT_DRAFT_DEPTH.min(limits.max_depth))
            } else {
                draft_n_max.unwrap_or(server::fitq_engine::DEFAULT_DRAFT_DEPTH)
            };
            let eng = server::fitq_engine::Native::open_with_draft(
                model.as_ref(),
                n_ctx,
                prepare.fitq_threads(qwen4_decode, qwen4_batch),
                mode,
                fitq_preverified,
                (depth, draft),
                npu,
            )
            .unwrap_or_else(|e| {
                eprintln!("FITQ inference backend: {e}");
                std::process::exit(1)
            });
            let mut cfg = cfg;
            cfg.engine_status = Some(eng.engine_status(fitq_streamed));
            serve(
                cfg,
                tok,
                eng,
                sess,
                if ubatch_set {
                    ubatch.clamp(1, 2048)
                } else {
                    2048
                },
                None,
                host,
                port,
                engine,
                n_ctx,
                repeat_watchdog,
                None,
                None,
                sampled_speculation(mtp_sampled),
                access,
            )
        }
        "nemochonk" => {
            if let Some(q) = kv_quant.as_deref() {
                let (fp8, tq4) = nano_kv_flags(q);
                std::env::set_var("OXE_NEMO_KV_FP8", fp8);
                std::env::set_var("OXE_KV_TQ4", tq4);
            }
            if let Some(value) = nano_prefill_override(
                prefill_flag.as_deref(),
                std::env::var_os("OXE_NEMO_HMX_PREFILL").is_some(),
            )
            .unwrap_or_else(prepare_flags::invalid)
            {
                std::env::set_var("OXE_NEMO_HMX_PREFILL", value);
            }
            // Resolve auto before loading or budgeting any HMX weights. The
            // shared probe checks the device, host library and DSP artifacts.
            let selected = std::env::var("OXE_NEMO_HMX_PREFILL")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if matches!(selected.as_str(), "auto" | "on" | "1" | "true") {
                if let Some(info) = model::dflash::probe_npu_device() {
                    apply_npu_env_defaults(&info);
                } else if selected == "auto" {
                    std::env::set_var("OXE_NEMO_HMX_PREFILL", "off");
                }
            }
            let n_ctx = if context_explicit { n_ctx } else { 8192 };
            let depth = if spec_mtp == Some(false) {
                0
            } else {
                let cap = std::env::var("OXE_NEMO_SAM_MAX_DRAFT")
                    .map_or(15, |value| {
                        value.parse::<usize>().expect("OXE_NEMO_SAM_MAX_DRAFT")
                    })
                    .min(nemoexp::MAX_VERIFY_ROWS - 1);
                draft_n_max.unwrap_or(cap).min(cap)
            };
            let mut cpus = Vec::new();
            if let Some(spec) = oxe_cpus.as_deref() {
                let parsed = sched::parse_cpu_list(spec).unwrap_or_else(|e| {
                    eprintln!("--oxe-cpus: {e}");
                    std::process::exit(2)
                });
                cpus = sched::clamp_to_allowed(&parsed).0;
                if cpus.is_empty() {
                    eprintln!("--oxe-cpus: no selected CPU available");
                    std::process::exit(2)
                }
            }
            if let Some(width) = qwen4_decode {
                if cpus.is_empty() {
                    cpus = sched::placement::quiet_decode_team(width)
                        .unwrap_or_else(sched::online_allowed_cpus);
                }
                cpus.truncate(width);
            }
            let mut eng =
                server::nemo::Nano::open_with_cpus(model.as_ref(), n_ctx, depth, kv_grow, &cpus)
                    .unwrap_or_else(|e| {
                        eprintln!("Nano: {e}");
                        std::process::exit(1)
                    });
            server::routing::opened(eng.active_backend());
            if std::env::var("OXE_NEMO_CURATED").as_deref() == Ok("1") {
                eng.curate_draft_vocab(&tok);
            }
            serve(
                cfg,
                tok,
                eng,
                sess,
                if ubatch_set {
                    ubatch
                } else {
                    nemoexp::prefill_batch()
                },
                prefix,
                host,
                port,
                engine,
                n_ctx,
                repeat_watchdog,
                None,
                None,
                // Nano proposes point tokens. Draw each target row with the
                // serial sampler and rewind at the first mismatch.
                sampled_speculation(mtp_sampled),
                access,
            )
        }
        "mlx" => {
            let weights =
                model::mlx::Model::open(std::path::Path::new(&model)).unwrap_or_else(|e| {
                    eprintln!("checkpoint: {e}");
                    std::process::exit(1)
                });
            let n_ctx = if context_explicit {
                n_ctx
            } else {
                weights.default_context()
            };
            let eng = server::mlx::MlxEngine::new(weights, n_ctx).unwrap_or_else(|e| {
                eprintln!("checkpoint: {e}");
                std::process::exit(1)
            });
            serve(
                cfg,
                tok,
                eng,
                sess,
                ubatch,
                prefix,
                host,
                port,
                engine,
                n_ctx,
                repeat_watchdog,
                None,
                None,
                false,
                access,
            )
        }
        "stub" => {
            let script = tok.encode(&stub_reply, false, true);
            let mut eng = StubEngine::new(n_ctx, tok.n_vocab(), tok.eos.unwrap_or(0), script);
            eng.prefill_sleep_per_token = std::time::Duration::from_micros(stub_prefill_us);
            eng.decode_sleep = std::time::Duration::from_micros(stub_decode_us);
            serve(
                cfg,
                tok,
                eng,
                sess,
                ubatch,
                prefix,
                host,
                port,
                engine,
                n_ctx,
                repeat_watchdog,
                None,
                None,
                false,
                access,
            )
        }
        "oxe" => {
            // CPUs this host does not have (or this process may not use) are left out, said once:
            // pinning to them failed silently and oversubscribed the spinning pool (CI-TRUTH CT-18)
            let clamp = |flag: &str, list: Vec<usize>| -> Vec<usize> {
                let (kept, dropped) = sched::clamp_to_allowed(&list);
                if kept.is_empty() {
                    eprintln!("{flag}: none of the CPUs {list:?} is available to this process");
                    std::process::exit(2)
                }
                if !dropped.is_empty() {
                    eprintln!("oxe-server: {flag}: CPUs {dropped:?} are not available here; using {} threads on {kept:?}", kept.len());
                }
                kept
            };
            let env_cpus = std::env::var("OXE_DECODE_CPUS").ok();
            let mut tuned_width = None;
            let (cpus, default_pcpus) = match (
                oxe_cpus.as_deref().or(env_cpus.as_deref()),
                qwen4_decode,
                route.map(|r| r.workers),
            ) {
                (Some(spec), _, _) => {
                    let flag = if oxe_cpus.is_some() {
                        "--oxe-cpus"
                    } else {
                        "OXE_DECODE_CPUS"
                    };
                    let parsed = sched::parse_cpu_list(spec).unwrap_or_else(|e| {
                        eprintln!("{flag}: {e}");
                        std::process::exit(2)
                    });
                    (clamp(flag, parsed), None)
                }
                (None, Some(threads), _) => {
                    let all = sched::online_allowed_cpus();
                    let mut cpus = sched::placement::quiet_decode_team(threads)
                        .unwrap_or_else(|| sched::placement::cluster_strided_cpus(&all));
                    cpus.truncate(threads);
                    (cpus, None)
                }
                (None, None, Some(threads)) => {
                    let (mut cpus, pcpus) =
                        server::cpu_pools::default_oxe_cpu_pools_for(model_arch);
                    let all = sched::online_allowed_cpus();
                    let limit = std::thread::available_parallelism()
                        .map_or(all.len(), |n| all.len().min(n.get()));
                    let want = threads.clamp(1, limit.max(1));
                    if let Some(mut team) = sched::placement::quiet_decode_team(want) {
                        team.truncate(want);
                        cpus = team;
                    } else {
                        cpus.truncate(want);
                    }
                    (cpus, pcpus)
                }
                (None, None, None) => {
                    let pools = server::tune::automatic_for(
                        std::path::Path::new(&model),
                        &mut tuned_width,
                        model_arch,
                    );
                    #[cfg(feature = "npu-device")]
                    let pools = if mini_npu
                        && sched::calibrated_x_plus()
                        && oxe_npu_prefill.is_some_and(|m| matches!(m, "auto" | "device"))
                        && tuned_width.is_none()
                        && oxe_prefill_cpus.is_none()
                        && std::env::var_os("OXE_CPU_AVOID_IRQ0").is_none()
                        && std::env::var_os("OXE_ALLOW_CPU0").is_none()
                    {
                        server::cpu_pools::mini_device_pools(
                            pools,
                            &sched::online_allowed_cpus(),
                            std::thread::available_parallelism().map_or(0, usize::from),
                        )
                    } else {
                        pools
                    };
                    pools
                }
            };
            // Reuse the quiet eight-core decode team on 12-core W4A8 MiniCPM5
            // hosts. Explicit prefill placement below still takes priority.
            #[cfg(feature = "npu-device")]
            let default_pcpus = if mini_npu
                && oxn::wfmt::w4a8_moe_env_mode() == oxn::wfmt::W4a8MoeMode::On
                && oxe_npu_prefill.is_some_and(|m| matches!(m, "auto" | "device"))
                && cpus.len() == 8
                && sched::online_allowed_cpus().len() == 12
            {
                None
            } else {
                default_pcpus
            };
            let pcpus = match oxe_prefill_cpus.as_deref() {
                Some(l) => {
                    let parsed = sched::parse_cpu_list(l).unwrap_or_else(|e| {
                        eprintln!("--oxe-prefill-cpus: {e}");
                        std::process::exit(2)
                    });
                    Some(clamp("--oxe-prefill-cpus", parsed))
                }
                None => default_pcpus,
            };
            if !ubatch_set {
                ubatch =
                    server::defaults::oxe_cpu_ubatch(model_arch, &cpus, pcpus.as_deref(), n_ctx);
            }
            if let Some(ref pc) = pcpus {
                eprintln!(
                    "oxe-server: CPU pools: decode {} threads {:?}, prefill {} threads {:?}, ubatch {ubatch}",
                    cpus.len(),
                    cpus,
                    pc.len(),
                    pc
                );
            }
            let target = std::path::Path::new(&model);
            // Each transposed V row spans just 128 KiB at 64K. Faulting a
            // 2 MiB page per group of rows makes all 896 MiB resident even
            // on the first short request. Leave K and the CPU weights alone.
            #[cfg(feature = "npu-device")]
            if mini_npu
                && oxe_npu_prefill.is_some_and(|m| matches!(m, "auto" | "device"))
                && sched::is_snapdragon()
                && n_ctx > 16_384
                && std::env::var_os("OXE_KV_V_THP").is_none()
            {
                model::engine::set_kv_v_thp(false);
            }
            let mut auto_draft =
                if draft_model.is_none() && mtp_head.is_none() && spec_mtp != Some(false) {
                    model::dflash::find_companion_draft(target)
                } else {
                    None
                };
            let mut pressure = None;
            if let (Some(policy), Some(draft)) = (tight_mini, auto_draft.as_deref()) {
                if spec_mtp.is_none()
                    && draft_n_max.is_none()
                    && mtp_tune.is_none()
                    && !target.with_extension("mtp-tune.json").exists()
                    && !target.with_extension("mtp-head.gguf").exists()
                    && std::env::var_os("OXE_DSPARK_MODEL").is_none()
                    && std::env::var_os("OXE_DFLASH2_MODEL").is_none()
                    && std::env::var_os("OXE_MTP_FROM").is_none()
                    && gguf::Gguf::open(draft)
                        .ok()
                        .and_then(|g| model::dflash::draft_kv_bytes(&g.header, n_ctx))
                        .is_some()
                {
                    let pressure_sam = model::dflash::sam_enabled_from_env();
                    if pressure_sam {
                        pressure = Some(policy);
                    }
                    // A transposed V row touches a page even at the first token.
                    // Avoid faulting huge pages for the entire configured context.
                    if std::env::var_os("OXE_KV_V_THP").is_none() {
                        model::engine::set_kv_v_thp(false);
                    }
                    eprintln!(
                        "oxe-server: skipping automatic draft {} under memory pressure (SAM={pressure_sam})",
                        draft.display()
                    );
                    auto_draft = None;
                }
            }
            if let Some(ref p) = auto_draft {
                eprintln!(
                    "oxe-server: auto-discovered companion draft {}",
                    p.display()
                );
            }
            let explicit_draft = draft_model
                .as_deref()
                .filter(|v| !v.trim().eq_ignore_ascii_case("none"));
            let explicit_head_path = explicit_draft
                .map(std::path::Path::new)
                .or_else(|| mtp_head.as_deref().map(std::path::Path::new))
                .or(auto_draft.as_deref());
            let head =
                server::oxe_engine::mtp_head_path(std::path::Path::new(&model), explicit_head_path);
            let is_dspark = head
                .as_deref()
                .map(model::dflash::is_dflash_gguf)
                .unwrap_or(false);
            let is_self_spec = !is_dspark
                && (pressure.is_some()
                    || (is_nanbeige_looped && model::engine::nanbeige_spec_env_enabled())
                    || (transformer_sam && model::dflash::sam_enabled_from_env()));
            let model_default = if is_dspark {
                7
            } else if pressure.is_some() {
                15
            } else if is_self_spec {
                3
            } else {
                server::oxe_engine::default_mtp_depth(std::path::Path::new(&model), head.as_deref())
            };
            let tune_path = mtp_tune.map(std::path::PathBuf::from).or_else(|| {
                let p = std::path::Path::new(&model).with_extension("mtp-tune.json");
                p.exists().then_some(p)
            });
            let table = tune_path.as_ref().map(|p| {
                server::generate::SpecTable::load(p).unwrap_or_else(|e| {
                    eprintln!("--mtp-tune: {e}");
                    std::process::exit(2)
                })
            });
            let mut depth = match spec_mtp {
                Some(false) => 0,
                Some(true) => {
                    draft_n_max.unwrap_or(if model_default > 0 { model_default } else { 2 })
                }
                None if draft_n_max.is_none()
                    && explicit_head_path.is_none()
                    && std::env::var_os("OXE_DSPARK_MODEL").is_none()
                    && std::env::var_os("OXE_DFLASH2_MODEL").is_none()
                    && std::env::var_os("OXE_MTP_FROM").is_none()
                    && pressure.is_none()
                    && std::env::var_os("OXE_NANBEIGE_SPEC").is_none()
                    && table.is_none()
                    && std::env::var_os("OXE_DSPARK_SAM").is_none()
                    && route.is_some_and(|r| !r.verified_speculation) =>
                {
                    0
                }
                None if model_default > 0 => draft_n_max.unwrap_or(model_default),
                None => 0,
            };
            // with a tune table (and MTP not forced off, and a head available) the engine is built
            // for the deepest tuned depth; requests then use their bucket's depth (0 = off)
            if let Some(t) = &table {
                if spec_mtp != Some(false)
                    && (model_default > 0 || head.is_some() || spec_mtp == Some(true))
                {
                    depth = draft_n_max.unwrap_or(t.buckets.iter().map(|b| b.1).max().unwrap_or(0));
                }
                eprintln!(
                    "oxe-server: MTP tune table {}: {:?} (context <= positions -> depth)",
                    tune_path.as_ref().unwrap().display(),
                    t.buckets
                );
            }
            if let Some(width) = tuned_width
                .filter(|_| table.is_none() && draft_n_max.is_none() && spec_mtp.is_none())
            {
                depth = depth.min(width - 1);
            }
            let max_allowed_depth = if is_dspark || is_self_spec {
                model::engine::MAX_LANES - 1
            } else {
                3
            };
            if depth > max_allowed_depth {
                eprintln!(
                    "--spec-draft-n-max must be 1..{max_allowed_depth} for {}",
                    if is_dspark {
                        "draft-dspark"
                    } else if is_self_spec {
                        "SAM self-spec"
                    } else {
                        "draft-mtp"
                    }
                );
                std::process::exit(2)
            }
            if is_self_spec {
                if depth == 0 {
                    eprintln!("oxe-server: self-speculation off");
                }
            } else if !is_dspark {
                eprintln!(
                    "oxe-server: MTP speculative decoding {} (model default {model_default})",
                    if depth > 0 {
                        format!("on, {depth} draft tokens (greedy requests)")
                    } else {
                        "off".into()
                    }
                );
                if depth > 0 {
                    if let Some(h) = &head {
                        eprintln!("oxe-server: MTP head from {}", h.display());
                    }
                }
            } else if depth == 0 {
                eprintln!("oxe-server: DSpark speculative decoding off");
            }
            // O-13 int8 KV: --cache-type-k/-v q8_0 -> the engine's KV type (set before the engine opens)
            let kv = match (cache_k.as_str(), cache_v.as_str()) {
                ("f16", "f16") => "f16",
                ("q8_0", "f16") => "k8",
                ("f16", "q8_0") => "v8",
                ("q8_0", "q8_0") => "kv8",
                ("q8_0", "q4_0") => "k8v4",
                (k, v) => {
                    eprintln!("--cache-type-k {k} / --cache-type-v {v}: oxe supports f16, q8_0 and Q8_0 K with Q4_0 V");
                    std::process::exit(2)
                }
            };
            if kv != "f16" || kv_quant.is_some() {
                std::env::set_var("OXE_KV_TYPE", kv);
                eprintln!("oxe-server: KV cache {kv} (K {cache_k}, V {cache_v})");
            }
            eprintln!(
                "oxe-server: engine switches: {}",
                model::engine::effective_switches()
            );
            let free = server::oxe_engine::OxeEngine::launch_headroom(
                std::path::Path::new(&requested_model),
                n_ctx,
                sess.session_ram,
                cpus.len(),
                pcpus.as_ref().map_or(cpus.len(), Vec::len),
                kv_grow,
            )
            .unwrap_or_else(|e| {
                eprintln!("oxe engine: {e}");
                std::process::exit(1)
            });
            let draft = std::env::var_os("OXE_CPM5_VTCM_DRAFT").map(std::path::PathBuf::from);
            let cpm5_pack = draft.as_deref();
            #[allow(unused_mut)]
            let mut eng = server::oxe_engine::OxeEngine::open_for_server(
                std::path::Path::new(&requested_model),
                head.as_deref(),
                &cpus,
                pcpus.as_deref(),
                ubatch,
                n_ctx,
                depth,
                None,
                // Preserve explicit drafts and require live memory qualification.
                pressure.or_else(|| {
                    tight_mini.filter(|_| {
                        depth == 0
                            && route
                                .is_some_and(|r| r.residency == oxe_ir::router::Residency::DualBank)
                    })
                }),
                cpm5_pack,
                oxe_npu_prefill,
            )
            .unwrap_or_else(|e| {
                eprintln!("oxe engine: {e}");
                std::process::exit(1)
            });
            if kv_grow {
                eng.enable_kv_growth().unwrap_or_else(|e| {
                    eprintln!("oxe engine: {e}");
                    std::process::exit(1)
                });
                eprintln!(
                    "oxe-server: KV growth enabled, {} positions per admission chunk",
                    model::engine::kv_growth::KV_CHUNK
                );
            }
            eng.admit_launch(free, sess.session_ram, head.as_deref())
                .unwrap_or_else(|e| {
                    eprintln!("oxe engine: {e}");
                    std::process::exit(1)
                });
            // CI-TRUTH: draft-mtp asked for on a model without a usable MTP block runs without
            // speculation (the engine warned); no tune table either, /props reports the fallback
            let (depth, table) = if eng.spec_fallback().is_some() {
                (0, None)
            } else {
                (depth, table)
            };
            // PREFILL-POLICY: the resolved prefill attention path (what the state identity keys on)
            eprintln!("oxe-server: {}", eng.pf_attn_summary());
            eprintln!(
                "oxe-server: decode attention output kernel {}",
                eng.attn_out().name()
            );
            #[cfg_attr(not(feature = "npu-prefill"), allow(unused_mut))]
            let mut oxe_ubatch = ubatch;
            if let Some(mode) = oxe_npu_prefill {
                let npu_strict = server::oxe_engine::npu_strict_enabled();
                let resolved = resolve_oxe_npu(
                    mode,
                    cfg!(feature = "npu-device") && eng.npu_prefill_compatible(),
                    ubatch_set.then_some(ubatch),
                    || {
                        model::dflash::probe_npu_device()
                            .inspect(apply_npu_env_defaults)
                            .is_some()
                    },
                );
                if let Some((eff_mode, size)) = resolved {
                    #[cfg(feature = "npu-prefill")]
                    match eng.enable_npu_prefill(
                        std::path::Path::new(&model),
                        eff_mode,
                        oxe_npu_go_file.as_deref().map(std::path::Path::new),
                        pcpus.as_deref().unwrap_or(&cpus),
                    ) {
                        Ok(()) => {
                            let core = eng.core_engine();
                            let size = if !ubatch_set
                                && eff_mode == "device"
                                && model::npu_prefill::native_multi_pd_eligible(&core.plan.desc)
                                && matches!(sched::online_allowed_cpus().len(), 8 | 12)
                                && core.npu_prefill_stats().is_some_and(|s| {
                                    s.moe_hot_slots_per_layer == 161 && s.moe_w4a8_layers == 27
                                }) {
                                2048
                            } else {
                                size
                            };
                            eng.set_prefill_ubatch(size);
                            oxe_ubatch = size;
                        }
                        Err(e) if npu_strict => {
                            let cma = server::oxe_engine::read_proc_cma_meminfo();
                            if let Some(c) = cma {
                                eprintln!(
                                    "oxe-server: NPU prefill initialization failed (OXE_NPU_STRICT=1, mode={eff_mode}, CmaFree={} kB / {} kB): {e}",
                                    c.free_kb, c.total_kb
                                );
                            } else {
                                eprintln!(
                                    "oxe-server: NPU prefill initialization failed (OXE_NPU_STRICT=1, mode={eff_mode}): {e}"
                                );
                            }
                            std::process::exit(1)
                        }
                        Err(e) => {
                            let cma = server::oxe_engine::read_proc_cma_meminfo();
                            eprintln!(
                                "{}",
                                server::oxe_engine::format_npu_fallback_warning(eff_mode, &e, cma)
                            );
                        }
                    }
                    #[cfg(not(feature = "npu-prefill"))]
                    {
                        let _ = (eff_mode, npu_strict, size);
                        eprintln!(
                            "oxe-server: build with npu-prefill/npu-device for this opt-in proof"
                        );
                        std::process::exit(2);
                    }
                }
            }
            // W4-4 a: one stable, machine-checkable MTP line (the T1 gate checks it)
            eprintln!(
                "oxe-server: mtp depth={depth} head={} head_cache={} max_ctx={} table={}",
                if depth == 0 {
                    "none".to_string()
                } else {
                    head.as_ref()
                        .map(|h| h.display().to_string())
                        .unwrap_or_else(|| "own".into())
                },
                eng.mtp_identity().unwrap_or("none"),
                mtp_max_ctx
                    .map(|m| m.to_string())
                    .unwrap_or_else(|| "off".into()),
                tune_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "none".into())
            );
            // LONG-CTX: what the context costs (full context; scratch pages become resident as it fills)
            let m = eng.ctx_mem();
            let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
            eprintln!(
                "oxe-server: context {} positions: KV {:.2} GiB ({} B/position), recurrent {:.2} GiB, decode scratch {:.2} GiB, prefill scratch {:.2} GiB/thread",
                m.n_ctx, gib(m.kv), m.kv_per_pos, gib(m.recurrent), gib(m.decode_scratch), gib(m.prefill_per_thread)
            );
            if mtp_max_ctx.is_some_and(|c| c >= m.n_ctx) {
                eprintln!(
                    "oxe-server: note: --mtp-max-ctx {} >= the context {}: never reached",
                    mtp_max_ctx.unwrap(),
                    m.n_ctx
                );
            }
            serve(
                cfg,
                tok,
                eng,
                sess,
                oxe_ubatch,
                prefix,
                host,
                port,
                engine,
                n_ctx,
                repeat_watchdog,
                table,
                mtp_max_ctx,
                sampled_speculation(mtp_sampled),
                access,
            )
        }
        #[cfg(feature = "flash")]
        "qwen4" => {
            let cpus = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8);
            // available_parallelism also respects CPU quota, but is not a list of CPU IDs.
            let (decode, _, prefill) = qwen4_thread_tiers_for_mask(
                &sched::online_allowed_cpus(),
                cpus,
                std::path::Path::new("/sys/devices/system/cpu"),
                server::cpu_pools::x1_elite(),
            );
            let qwen4_npu_mode = resolve_qwen4_npu(
                oxe_npu_prefill,
                cfg!(feature = "flash-npu"),
                model::dflash::probe_npu_device,
            );
            let qwen4_draft_owned = model::dflash::resolve_qwen4_draft(
                std::path::Path::new(&model),
                draft_model.as_deref(),
                spec_mtp == Some(false),
                force_dflash2,
            )
            .unwrap_or_else(|error| {
                eprintln!("{error}");
                std::process::exit(2)
            });
            if draft_model.is_none() {
                if let Some(ref p) = qwen4_draft_owned {
                    eprintln!(
                        "oxe-server: auto-discovered companion draft {}",
                        p.display()
                    );
                }
            }
            let qwen4_draft_path = qwen4_draft_owned.as_deref();
            let qwen4_is_dflash2 = qwen4_draft_path.is_some_and(model::dflash::is_dflash2_gguf);
            let qwen4_spec_depth = match spec_mtp {
                Some(false) => 0,
                _ if qwen4_is_dflash2 => server::qwen4_engine::dflash2_depth(draft_n_max),
                _ => server::qwen4_engine::native_mtp_depth(draft_n_max),
            };
            let mut extra_vocab_ids = Vec::<i32>::new();
            for name in [
                "<|im_end|>",
                "<|im_start|>",
                "<|endoftext|>",
                "<think>",
                "</think>",
            ] {
                if let Some(id) = tok.token_id(name) {
                    extra_vocab_ids.push(id as i32);
                }
            }
            if let Some(eos) = tok.eos {
                extra_vocab_ids.push(eos as i32);
            }
            let npu_strict = server::oxe_engine::npu_strict_enabled();
            let team = oxe_cpus.as_deref().map(|spec| {
                let mask = sched::parse_cpu_list(spec).unwrap_or_else(|e| {
                    eprintln!("--oxe-cpus: {e}");
                    std::process::exit(2)
                });
                sched::clamp_to_allowed(&mask).0
            });
            let (qwen4_threads, qwen4_threads_batch) = qwen4_thread_settings(
                (decode, prefill),
                team.as_ref()
                    .filter(|_| prepare.placed.is_some())
                    .map(Vec::len),
                flash_threads_set.then_some(flash_threads).or(qwen4_decode),
                flash_threads_batch_set
                    .then_some(flash_threads_batch)
                    .or(qwen4_batch),
                |key| qwen4_thread_count(&std::env::var(key).ok()?),
            );
            let team = team.or_else(|| {
                // Placement follows the resolved widths, including --threads.
                // A full-width request or explicit CPU list keeps CPU 0.
                sched::placement::quiet_decode_team(qwen4_threads.max(qwen4_threads_batch))
            });
            let eng = match server::qwen4_engine::Qwen4Engine::open_placed(
                std::path::Path::new(&model),
                n_ctx,
                qwen4_threads,
                qwen4_threads_batch,
                qwen4_spec_depth,
                &extra_vocab_ids,
                qwen4_npu_mode,
                oxe_gpu_prefill.as_deref(),
                kv_quant.as_deref() == Some("q4_0"),
                qwen4_draft_path,
                team.as_deref(),
            ) {
                Ok(eng) => eng,
                Err(e) if qwen4_npu_mode.is_some() && npu_strict => {
                    let eff_mode = qwen4_npu_mode.unwrap_or("device");
                    let cma = server::oxe_engine::read_proc_cma_meminfo();
                    if let Some(c) = cma {
                        eprintln!(
                            "oxe-server: Qwen4 NPU prefill initialization failed (OXE_NPU_STRICT=1, mode={eff_mode}, CmaFree={} kB / {} kB): {e}",
                            c.free_kb, c.total_kb
                        );
                    } else {
                        eprintln!(
                            "oxe-server: Qwen4 NPU prefill initialization failed (OXE_NPU_STRICT=1, mode={eff_mode}): {e}"
                        );
                    }
                    std::process::exit(1)
                }
                Err(e) => {
                    eprintln!("Qwen4 engine: {e}");
                    std::process::exit(1)
                }
            };
            // Snapshot the opened graph, never infer a backend from launch flags.
            let mut cfg = cfg;
            let status = cfg
                .engine_status
                .get_or_insert_with(|| serde_json::json!({}));
            let arithmetic = eng.arith_id();
            let backend = if eng.npu_active() {
                Some("Hexagon NPU prefill")
            } else if arithmetic
                .split_whitespace()
                .any(|s| s.starts_with("prefill=metal-"))
            {
                Some("Metal prefill")
            } else if arithmetic.split_whitespace().any(|s| s == "gpu=none") {
                Some("CPU")
            } else {
                None
            };
            let backend = backend.unwrap_or_else(|| server::routing::backend("qwen4", &arithmetic));
            server::routing::opened(backend);
            status["active_backend"] = serde_json::json!(backend);
            if let Some((slots, total)) = eng.expert_residency() {
                status["expert_slots_per_layer"] = serde_json::json!(slots);
                status["experts_per_layer"] = serde_json::json!(total);
            }
            let qwen4_ubatch = if ubatch_set {
                ubatch
            } else {
                server::defaults::default_qwen4_ubatch(
                    eng.npu_active(),
                    cfg!(all(target_os = "macos", target_arch = "aarch64")),
                )
            };
            serve(
                cfg,
                tok,
                eng,
                sess,
                qwen4_ubatch,
                prefix,
                host,
                port,
                engine,
                n_ctx,
                repeat_watchdog,
                None,
                mtp_max_ctx,
                sampled_speculation(mtp_sampled),
                access,
            )
        }
        #[cfg(feature = "flash")]
        "flash" => {
            // O-21: prompt prefixes stay off the unencrypted weights partition (the sidecar's directory tree)
            let prefix = prefix.filter(|p| match server::prefix_store::inside_dir_of(&p.dir, flash_sidecar.as_deref()) {
                Some(side) => {
                    eprintln!("oxe-server: prefix store disabled: {} is inside the expert sidecar's directory {} (O-21: prompts stay on the encrypted home)", p.dir.display(), side.display());
                    false
                }
                None => true,
            });
            let o = server::flash_engine::FlashOptions {
                mtp_depth: if spec_mtp == Some(false) {
                    0
                } else {
                    draft_n_max.unwrap_or(4).clamp(1, 4)
                },
                mtp_head: draft_model
                    .as_deref()
                    .filter(|p| !p.eq_ignore_ascii_case("none"))
                    .or(mtp_head.as_deref())
                    .map(std::path::PathBuf::from),
                threads: flash_threads,
                threads_batch: flash_threads_batch,
                ubatch: if ubatch_set { ubatch } else { 4096 },
                n_ctx,
                cache_gib: flash_cache_gib,
                sidecar: flash_sidecar.clone(),
                lookahead: flash_lookahead.clone(),
                la_max: flash_la_max,
                la_pending: flash_la_pending,
                io_cpu: flash_io_cpu,
                cache_lfu: flash_cache_lfu,
                quota_weights: match flash_quota_weights.as_deref() {
                    None | Some("builtin") => Some(qwen4exp::stream::FLASH_QUOTA_WEIGHTS.to_vec()),
                    Some("equal") => None,
                    Some(p) => Some({
                        let t = std::fs::read_to_string(p)
                            .unwrap_or_else(|e| panic!("--flash-quota-weights {p}: {e}"));
                        t.lines()
                            .filter(|l| !l.trim_start().starts_with('#'))
                            .flat_map(|l| l.split_whitespace())
                            .map(|x| {
                                x.parse::<f64>().unwrap_or_else(|_| {
                                    panic!("--flash-quota-weights: bad value {x}")
                                })
                            })
                            .collect()
                    }),
                },
                exact: flash_exact,
                attn_tile: flash_sw.attn_tile,
                dense_gemm: flash_sw.dense_gemm,
                expert_tile: flash_sw.expert_tile,
                warmup: flash_sw.warmup,
                pf_order: flash_pf_order,
                pf_order_last: flash_pf_order_last,
                pf_readahead: flash_pf_readahead,
                pf_max_pass: flash_pf_max_pass,
                io_cpu_prefill: flash_io_cpu_prefill.clone(),
                cache_auto: flash_cache_auto,
                admit_harness_gib: flash_admit_harness,
                pf_admit: flash_pf_admit,
                fuse: flash_fuse,
                psi_some: flash_psi_some,
                psi_full: flash_psi_full,
            };
            let eng = server::flash_engine::FlashEngine::open(std::path::Path::new(&model), &o)
                .unwrap_or_else(|e| {
                    eprintln!("flash engine: {e}");
                    std::process::exit(1)
                });
            serve(
                cfg,
                tok,
                eng,
                sess,
                if ubatch_set { ubatch } else { 4096 },
                prefix,
                host,
                port,
                engine,
                n_ctx,
                repeat_watchdog,
                None,
                None,
                sampled_speculation(mtp_sampled),
                access,
            )
        }
        x => {
            eprintln!(
                "unknown engine {x} (stub|oxe{})",
                if cfg!(feature = "flash") {
                    "|flash|qwen4"
                } else {
                    ""
                }
            );
            std::process::exit(2)
        }
    }
}

struct SessionOpts {
    prompt_cache: bool,
    checkpoints: usize,
    turn_checkpoints: usize,
    session_ram: usize,
    park_min: usize,
    park_disk_min: usize,
    dir: Option<std::path::PathBuf>,
    max_bytes: u64,
    ttl_h: u64,
    model: std::path::PathBuf,
    /// message-boundary prefill schedule (generate.rs `plan_messages`)
    msg_split: bool,
    /// warm-up hint file (`--flash-hotset`)
    warm: Option<std::path::PathBuf>,
    ledger: Option<std::path::PathBuf>,
    /// CACHE-PERFECT P2 state store (`--state-cache*`)
    state_dir: Option<std::path::PathBuf>,
    state_budget: u64,
    state_ttl: u64,
    state_min: usize,
    state_strict: bool,
    /// v0.1.3 cache-deep switches (`--pre-think-snapshots` .. `--state-budget-scope`)
    pre_think: usize,
    /// v0.1.4 `--user-snapshots`
    user_snaps: usize,
    user_window: usize,
    state_snaps: usize,
    park_write: bool,
    offlock: bool,
    budget_global: bool,
    /// `--session-cache-writes auto|on|off` (v0.1.3 store-depth)
    session_writes: String,
    /// `--oxe-idle-release-secs N` (0 = off)
    idle_release_secs: u64,
    /// `--turbo-alias NAME`
    turbo_alias: Option<String>,
}

static TERM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static TERM_PIPE_WR: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

extern "C" fn on_term(_sig: libc::c_int) {
    TERM.store(true, std::sync::atomic::Ordering::SeqCst);
    let fd = TERM_PIPE_WR.load(std::sync::atomic::Ordering::Relaxed);
    if fd >= 0 {
        let b = 1u8;
        // SAFETY: `write` on a non-blocking pipe fd is POSIX async-signal-safe.
        unsafe {
            let _ = libc::write(fd, &b as *const u8 as *const libc::c_void, 1);
        }
    }
}

/// Wait for [`TERM`] using an event-driven POSIX self-pipe (zero 50 ms polling wakeups).
fn wait_for_term(read_fd: libc::c_int) {
    if read_fd < 0 {
        while !TERM.load(std::sync::atomic::Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        return;
    }
    let mut buf = [0u8; 16];
    while !TERM.load(std::sync::atomic::Ordering::SeqCst) {
        // SAFETY: `read_fd` is the valid read end of the shutdown self-pipe.
        let n = unsafe { libc::read(read_fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if n > 0 {
            break;
        }
        if n == 0 {
            break;
        }
        // EINTR or spurious wakeup: loop and recheck TERM.
    }
    // SAFETY: close our read end once awakened.
    unsafe {
        libc::close(read_fd);
    }
}

struct PrefixOpts {
    dir: std::path::PathBuf,
    max_bytes: u64,
    min_tokens: usize,
    /// `--prefix-cache-ttl-h` (0 = off)
    ttl_h: u64,
    /// `--prefix-cache-save-floor-mib` in bytes (0 = off)
    save_floor_bytes: u64,
    model: std::path::PathBuf,
}

// Only persistence has a deadline. Device owners must finish unwinding
// before teardown, including when the worker panicked while holding the lock.
fn shutdown_worker<W>(
    worker: &std::sync::Mutex<W>,
    deadline: std::time::Instant,
    persist: impl FnOnce(&mut W),
    release: impl FnOnce(&mut W),
) -> std::sync::MutexGuard<'_, W> {
    let lock = worker.lock();
    let clean = lock.is_ok();
    let mut w = lock.unwrap_or_else(|p| p.into_inner());
    if clean && std::time::Instant::now() < deadline {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| persist(&mut w)));
    }
    release(&mut w);
    w
}

#[test]
fn shutdown_waits_for_busy_worker_after_write_deadline() {
    let worker = std::sync::Mutex::new(0);
    std::thread::scope(|scope| {
        let mut busy = worker.lock().unwrap();
        let shutdown = scope.spawn(|| {
            let w = shutdown_worker(
                &worker,
                std::time::Instant::now(),
                |_| panic!("late write"),
                |n| *n += 1,
            );
            assert_eq!(*w, 2);
            assert!(worker.try_lock().is_err());
        });
        *busy = 1;
        drop(busy);
        shutdown.join().unwrap();
    });
    assert_eq!(worker.into_inner().unwrap(), 2);
}

#[allow(clippy::too_many_arguments)]
fn serve<E: Engine>(
    cfg: Config,
    tok: tokenizer::Tokenizer,
    eng: E,
    sess: SessionOpts,
    ubatch: usize,
    prefix: Option<PrefixOpts>,
    host: String,
    port: u16,
    engine: String,
    n_ctx: usize,
    repeat_watchdog: usize,
    spec_table: Option<server::generate::SpecTable>,
    mtp_max_ctx: Option<usize>,
    mtp_sampled: bool,
    mut access: server::http::Access,
) {
    let backend_id = match eng.state_id() {
        Some(state) => format!("{} {state}", eng.arith_id()),
        None => eng.arith_id(),
    };
    server::routing::opened(server::routing::backend(&engine, &backend_id));
    let mut w = Worker::new(eng, sess.checkpoints);
    w.ubatch = ubatch;
    w.spec_table = spec_table;
    w.mtp_max_ctx = mtp_max_ctx;
    w.mtp_sampled = mtp_sampled;
    w.mtp_guard = server::mtp_guard::MtpGuard::from_env();
    if w.mtp_guard.is_some() {
        eprintln!(
            "oxe-server: MTP acceptance guard on (OXE_MTP_GUARD={})",
            std::env::var("OXE_MTP_GUARD").unwrap_or_default()
        );
    }
    w.repeat_watchdog = repeat_watchdog;
    if repeat_watchdog > 0 {
        eprintln!("oxe-server: repetition watchdog on (window {repeat_watchdog} tokens)");
    }
    // turn checkpoints only use slots beyond the 4 the anchor/query/tail checkpoints need
    let turns = resolved_turn_checkpoints(sess.checkpoints, sess.turn_checkpoints);
    w.turn_checkpoints = turns;
    w.cache.max_turn = turns;
    w.cache.park_budget = sess.session_ram;
    w.cache.park_min = sess.park_min;
    w.cache.park_disk_min = sess.park_disk_min;
    w.cache.max_pre = sess.pre_think;
    w.cache.max_user = sess.user_snaps;
    w.user_window = sess.user_window;
    w.park_write = sess.park_write;
    w.offlock = sess.offlock;
    w.msg_split = sess.msg_split;
    // stored states are only valid for the schedule that computed them
    let sched = if sess.msg_split {
        " sched=messages"
    } else {
        ""
    };
    if let Some(path) = &sess.warm {
        // the hint names cache contents of this model; any server build may use it
        let id = server::prefix_store::identity(&sess.model, "warm", 0);
        let id = id.split(" server=").next().unwrap_or("").to_string();
        w.warm = Some(server::generate::WarmFile::new(path.clone(), id));
        match w.load_warm() {
            Some(line) => eprintln!("oxe-server: {} ({line})", path.display()),
            None => eprintln!("oxe-server: {}: no usable warm file yet", path.display()),
        }
    }
    let warm_file = w.warm.is_some();
    if let Some(p) = &sess.ledger {
        use std::os::unix::fs::OpenOptionsExt;
        match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(p)
        {
            Ok(f) => w.ledger = Some(f),
            Err(e) => eprintln!("oxe-server: ledger {} disabled: {e}", p.display()),
        }
    }
    let mut session_cache = false;
    if let Some(dir) = &sess.dir {
        match w.engine.state_id() {
            Some(sid) => {
                let id = server::prefix_store::engine_identity(
                    &sess.model,
                    &format!("{sid}{sched}"),
                    ubatch,
                    &w.engine.arith_id(),
                );
                match server::prefix_store::PrefixStore::open(
                    dir,
                    id,
                    sess.max_bytes,
                    sess.park_min.max(1),
                ) {
                    Ok(mut s) => {
                        // TTL: only this identity's sessions (W4-4 c: a shared directory is safe)
                        let gone =
                            s.prune_older_than(std::time::Duration::from_secs(sess.ttl_h * 3600));
                        if gone > 0 {
                            eprintln!("oxe-server: session cache: {gone} sessions older than {} h removed", sess.ttl_h);
                        }
                        eprintln!(
                            "oxe-server: session cache {} ({} usable sessions)",
                            dir.display(),
                            s.n_entries()
                        );
                        w.sessions = Some(s);
                        w.cache.spill = true;
                        session_cache = true;
                    }
                    Err(e) => eprintln!("oxe-server: session cache disabled: {e}"),
                }
            }
            None => eprintln!("oxe-server: session cache disabled: engine has no persistent state"),
        }
    }
    eprintln!(
        "oxe-server: {} checkpoints ({turns} for turns), parked sessions {}",
        sess.checkpoints,
        if sess.session_ram > 0 {
            format!("up to {} MiB", sess.session_ram >> 20)
        } else {
            "off".into()
        }
    );
    if sess.park_disk_min > 0 {
        if session_cache {
            eprintln!(
                "oxe-server: sessions of >= {} MiB park to the session cache (streamed)",
                sess.park_disk_min >> 20
            );
        } else {
            eprintln!("oxe-server: --park-disk-min-bytes needs --session-cache: large sessions park in RAM");
        }
    }
    if let Some(p) = prefix {
        match w.engine.state_id() {
            Some(sid) => {
                let id = server::prefix_store::engine_identity(
                    &p.model,
                    &format!("{sid}{sched}"),
                    ubatch,
                    &w.engine.arith_id(),
                );
                match server::prefix_store::PrefixStore::open(&p.dir, id, p.max_bytes, p.min_tokens)
                {
                    Ok(mut s) => {
                        s.save_floor_bytes = p.save_floor_bytes;
                        if p.ttl_h > 0 {
                            // own entries + the same model's orphans of older builds (W4-4 c rules)
                            let gone =
                                s.prune_older_than(std::time::Duration::from_secs(p.ttl_h * 3600));
                            if gone > 0 {
                                eprintln!("oxe-server: prefix store: {gone} entries unused for {} h removed", p.ttl_h);
                            }
                        }
                        eprintln!(
                            "oxe-server: prefix store {} ({} usable entries, cap {} MiB, min {} tokens)",
                            p.dir.display(),
                            s.n_entries(),
                            p.max_bytes >> 20,
                            p.min_tokens
                        );
                        w.store = Some(s);
                    }
                    Err(e) => eprintln!("oxe-server: prefix store disabled: {e}"),
                }
            }
            None => eprintln!("oxe-server: prefix store disabled: engine has no persistent state"),
        }
    }
    if let Some(dir) = &sess.state_dir {
        match (w.engine.state_id(), w.engine.kv_row_bytes()) {
            (Some(sid), rb) if rb > 0 => {
                let model_id = server::prefix_store::model_id(&sess.model);
                let build = std::env::current_exe().ok().and_then(|p| server::prefix_store::sha256_file(&p).ok()).unwrap_or_else(|| "unknown".into());
                let ident = server::state_store::Identity::new(&model_id, &format!("{sid}{sched}"), ubatch, &w.engine.arith_id(), &build, sess.state_strict);
                match server::state_store::StateStore::open(dir, ident, sess.state_budget, sess.state_ttl, false) {
                    Ok(mut s) => {
                        s.min_tokens = sess.state_min;
                        s.max_snaps = sess.state_snaps;
                        s.global_budget = sess.budget_global;
                        eprintln!(
                            "oxe-server: state cache {} (model {}, {} sessions, {} MiB of {} MiB budget, numerics epoch {})",
                            dir.display(),
                            s.ident.model_key(),
                            s.manifests.len(),
                            s.used_bytes() >> 20,
                            s.budget >> 20,
                            server::state_store::NUMERICS_EPOCH
                        );
                        w.states = Some(s);
                    }
                    Err(e) => eprintln!("oxe-server: state cache disabled: {e}"),
                }
            }
            _ => eprintln!("oxe-server: state cache disabled: engine has no segmented state (Flash keeps its prefix store)"),
        }
    }
    let state_cache = w.states.is_some();
    // v0.1.3 store-depth: the legacy session cache is read-only while the state store holds the state
    w.legacy_writes = server::generate::legacy_session_writes(
        &sess.session_writes,
        state_cache && w.states.as_ref().is_some_and(|s| s.budget > 0),
        sess.park_write,
    )
    .unwrap_or(true);
    if session_cache && !w.legacy_writes {
        w.cache.spill = false;
        eprintln!("oxe-server: session cache: read only (--session-cache-writes {}: the state cache holds the sessions)", sess.session_writes);
    }
    let echo_dir = w
        .states
        .as_ref()
        .map(|s| (s.dir.join("echo"), s.ident.text.clone()));
    // a disk budget of 0: no conversation state on disk at all (Codex P2/P3 review 2): the echo
    // files and the legacy prefix / session stores are off too until the budget rises
    let budget_off = w.states.as_ref().is_some_and(|s| s.budget == 0);
    if budget_off && (w.store.is_some() || w.sessions.is_some()) {
        eprintln!(
            "oxe-server: state cache budget 0: the prefix store and session cache are off too"
        );
        w.legacy_off = Some((w.store.take(), w.sessions.take()));
    }
    let mut st = State::new(cfg, tok, w).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    st.prompt_cache = sess.prompt_cache;
    if let Some(alias) = &sess.turbo_alias {
        st.set_turbo_alias(Some(alias.clone()));
    }
    if let Some((d, id)) = echo_dir {
        // M3: echo records next to the state cache, under the same identity (M4)
        let mut es = st.echo.lock().unwrap();
        es.set_identity(&id);
        match es.attach(&d) {
            Ok(n) => eprintln!("oxe-server: echo records: {n} read back"),
            Err(e) => eprintln!("oxe-server: echo records stay in RAM: {e}"),
        }
        if budget_off {
            *st.echo_dir_off.lock().unwrap() = es.set_disk(None);
        }
    }
    let st = Arc::new(st);
    if sess.idle_release_secs > 0 {
        let st_idle = st.clone();
        let wait = std::time::Duration::from_secs(sess.idle_release_secs);
        eprintln!(
            "oxe-server: idle memory release armed ({}s)",
            sess.idle_release_secs
        );
        std::thread::spawn(move || {
            let mut last_reqs = st_idle.reqs.load(std::sync::atomic::Ordering::Relaxed);
            let mut last_active = std::time::Instant::now();
            let mut released = false;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                if TERM.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                let busy = st_idle.work.load(std::sync::atomic::Ordering::Acquire) > 0;
                let reqs = st_idle.reqs.load(std::sync::atomic::Ordering::Acquire);
                if busy || reqs != last_reqs {
                    last_reqs = reqs;
                    last_active = std::time::Instant::now();
                    released = false;
                } else if !released && last_active.elapsed() >= wait {
                    if let Ok(mut w) = st_idle.worker.try_lock() {
                        if st_idle.work.load(std::sync::atomic::Ordering::Acquire) == 0
                            && st_idle.reqs.load(std::sync::atomic::Ordering::Acquire) == last_reqs
                        {
                            w.engine.on_idle();
                            released = true;
                        }
                    }
                }
            }
        });
    }
    // SIGTERM/SIGINT (controller unload, model switch): event-driven self-pipe wakeup -> cancel
    // in-flight work, persist sessions, and cleanly release accelerators (FastRPC/DSP) before exit.
    let mut term_fds = [-1 as libc::c_int; 2];
    let term_rd = unsafe {
        if libc::pipe(term_fds.as_mut_ptr()) == 0 {
            // Make write end non-blocking so `on_term` never blocks in signal context.
            let flags = libc::fcntl(term_fds[1], libc::F_GETFL);
            if flags >= 0 {
                let _ = libc::fcntl(term_fds[1], libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
            TERM_PIPE_WR.store(term_fds[1], std::sync::atomic::Ordering::SeqCst);
            term_fds[0]
        } else {
            -1
        }
    };
    unsafe {
        libc::signal(
            libc::SIGTERM,
            on_term as extern "C" fn(libc::c_int) as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGINT,
            on_term as extern "C" fn(libc::c_int) as libc::sighandler_t,
        );
    }
    let packer =
        server::bg_pack::BgOxfPacker::start(st.cfg.model_path.clone(), st.work.clone()).ok();
    let st_term = st.clone();
    std::thread::spawn(move || {
        wait_for_term(term_rd);
        if let Some(p) = &packer {
            p.cancel();
        }
        // P2b M2: a guard trip allows 3 s (unload 10 s). Cancel the running generation (it stops
        // within one prefill chunk or one token, leaving a consistent prefix), acquire the worker
        // cleanly, flush state/session/warm files within deadline, and ALWAYS release accelerators
        // (FastRPC/DSP/Vulkan) before exiting.
        let t0 = std::time::Instant::now();
        let deadline = t0 + std::time::Duration::from_millis(2500);
        st_term
            .shutting_down
            .store(true, std::sync::atomic::Ordering::SeqCst);
        st_term.interrupt_future_turn(true);
        for f in [
            &st_term.running,
            &st_term.idle,
            &st_term.persist,
            &st_term.preload,
        ] {
            if let Some(f) = f.lock().unwrap_or_else(|p| p.into_inner()).take() {
                f.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
        // fair slicing + continuous batching: cancel queued and active generations before
        // acquiring the worker so shutdown flushes state and releases accelerators cleanly.
        st_term.fair.cancel_all();
        st_term.batch.cancel_all();
        // Hold the worker through exit so a queued request cannot reopen a device.
        let _worker = shutdown_worker(
            &st_term.worker,
            deadline,
            |w| {
                if session_cache || warm_file || state_cache {
                    for l in w.shutdown_writes(state_cache, session_cache, t0, deadline, &mut |w| {
                        w.persist_sessions()
                    }) {
                        eprintln!("oxe-server: {l}");
                    }
                }
            },
            |w| {
                let _ = w.engine.release_accelerators();
            },
        );
        if let Some(p) = packer {
            p.shutdown();
        }
        std::process::exit(0);
    });
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async move {
        let l = tokio::net::TcpListener::bind((host.as_str(), port))
            .await
            .unwrap_or_else(|e| {
                eprintln!("bind {host}:{port}: {e}");
                std::process::exit(1)
            });
        access.port = l.local_addr().map(|a| a.port()).unwrap_or(port);
        eprintln!(
            "oxe-server listening on http://{host}:{} (engine {engine}, n_ctx {n_ctx})",
            access.port
        );
        // Model loaded and health listener bound. Keep migration I/O off the accept loop.
        tokio::task::spawn_blocking(|| {
            if let Err(e) = server::upgrade::ready() {
                eprintln!("oxe: managed migration: {e}");
            }
        });
        server::http::serve_with(st, l, access).await.unwrap();
    });
}

#[cfg(test)]
mod default_pool_tests {
    use super::default_oxe_cpu_pools_from;

    #[test]
    fn qwen4_npu_probe_miss_preserves_explicit_mode() {
        use super::resolve_qwen4_npu;
        for enabled in [true, false] {
            assert_eq!(resolve_qwen4_npu(Some("auto"), enabled, || None), None);
            assert_eq!(
                resolve_qwen4_npu(Some("device"), enabled, || None),
                Some("device")
            );
            for mode in [None, Some("emu")] {
                assert_eq!(resolve_qwen4_npu(mode, enabled, || unreachable!()), mode);
            }
        }
        assert_eq!(
            resolve_qwen4_npu(Some("auto"), false, || unreachable!()),
            None
        );
    }

    #[test]
    fn qwen4_device_env_defaults() {
        // Exercise the real startup writes in an isolated process, even with parallel tests.
        if std::env::var_os("TEST_QWEN4_CHILD").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "default_pool_tests::qwen4_device_env_defaults"])
                .env("TEST_QWEN4_CHILD", "1")
                .env_remove("DSP_LIBRARY_PATH")
                .env_remove("FASTRPC_LIB")
                .env_remove("OXN_ATTENDED")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        for mode in ["device", "auto"] {
            let info = || {
                Some(model::dflash::NpuDeviceInfo {
                    fastrpc_lib: "runtime.so".into(),
                    dsp_library_path: "bundled".into(),
                })
            };
            assert_eq!(
                super::resolve_qwen4_npu(Some(mode), true, info),
                Some("device")
            );
            for (key, expected) in [
                ("DSP_LIBRARY_PATH", "bundled"),
                ("FASTRPC_LIB", "runtime.so"),
                ("OXN_ATTENDED", "1"),
            ] {
                assert_eq!(std::env::var(key).unwrap(), expected);
                std::env::set_var(key, "explicit");
            }
            assert_eq!(
                super::resolve_qwen4_npu(Some(mode), true, info),
                Some("device")
            );
            for key in ["DSP_LIBRARY_PATH", "FASTRPC_LIB", "OXN_ATTENDED"] {
                assert_eq!(std::env::var(key).unwrap(), "explicit");
                std::env::remove_var(key);
            }
        }
    }

    #[test]
    fn auto_prefill_allows_self_spec_and_keeps_dualpipe_batches() {
        use super::resolve_oxe_npu;
        for mode in [
            "auto",
            "device",
            "device:w8",
            "device:fp16",
            "emu",
            "emu:w8",
            "emu:fp16",
        ] {
            let expected = if mode == "auto" { "device" } else { mode };
            assert_eq!(
                resolve_oxe_npu(mode, true, None, || true),
                Some((expected, 1024))
            );
            assert_eq!(
                resolve_oxe_npu(mode, true, Some(256), || true),
                Some((expected, 256))
            );
        }
        assert_eq!(
            resolve_oxe_npu("auto", false, None, || panic!("incompatible MTP")),
            None
        );
        assert_eq!(resolve_oxe_npu("auto", true, None, || false), None);
    }

    #[test]
    fn qwen4_shares_flash_cache_tiering_and_prefix_floor() {
        for engine in ["qwen4", "flash"] {
            assert_eq!(super::flash_cache_policy(engine, true, None), (true, 1024));
            assert_eq!(
                super::flash_cache_policy(engine, false, None),
                (false, 1024)
            );
            assert_eq!(super::flash_cache_policy(engine, true, Some(0)), (true, 0));
        }
        assert_eq!(super::flash_cache_policy("oxe", true, None), (false, 0));
        assert_eq!(super::qwen4_cache_limit_mib(14., None), Ok(14336));
        assert_eq!(super::qwen4_cache_limit_mib(16., Some("4096")), Ok(4096));
        assert_eq!(super::qwen4_cache_limit_mib(14., Some("20480")), Ok(14336));
        assert!(super::qwen4_cache_limit_mib(14., Some("bad")).is_err());
        assert!(super::qwen4_cache_limit_mib(f64::MAX, None).is_err());
    }

    #[test]
    fn nemo_sampled_speculation_defaults_on_and_respects_opt_out() {
        assert!(super::sampled_speculation(None));
        assert!(super::sampled_speculation(Some(true)));
        assert!(!super::sampled_speculation(Some(false)));
    }

    #[test]
    fn explicit_parking_budget_wins() {
        assert_eq!(super::session_ram_bytes(Some(0)), 0);
        assert_eq!(super::session_ram_bytes(Some(12345)), 12345);
        assert_eq!(
            super::session_ram_bytes(None) as u64,
            server::cache::default_session_ram_bytes(server::cache::meminfo().0)
        );
    }

    #[test]
    fn splits_12core_3x4_into_8_cluster_strided_decode_and_10_prefill() {
        let dir = std::env::temp_dir().join(format!("oxe-v051-cpu-pools-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for (cluster, range) in [(0, 0..4), (4, 4..8), (8, 8..12)] {
            let list = format!("{}-{}", cluster, cluster + 3);
            for cpu in range {
                let p = dir.join(format!("cpu{cpu}/cache/index2"));
                std::fs::create_dir_all(&p).unwrap();
                std::fs::write(p.join("shared_cpu_list"), &list).unwrap();
            }
        }
        let all12: Vec<usize> = (0..12).collect();
        let (dec, pf) = default_oxe_cpu_pools_from(&all12, &dir, true, false);
        assert_eq!(dec, vec![0, 4, 8, 1, 5, 9, 2, 6]);
        assert_eq!(pf, Some(all12[..10].to_vec()));

        // Cluster-stride disabled falls back to 0..8 decode + 0..10 prefill
        let (dec_off, pf_off) = default_oxe_cpu_pools_from(&all12, &dir, false, false);
        assert_eq!(dec_off, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(pf_off, Some(all12[..10].to_vec()));

        // 8-core host keeps 0..8 decode and no separate prefill pool
        let all8: Vec<usize> = (0..8).collect();
        let (dec8, pf8) = default_oxe_cpu_pools_from(&all8, &dir, true, false);
        assert_eq!(dec8, all8);
        assert_eq!(pf8, None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v055_ttft_defaults_keep_8_turn_checkpoints_msg_split_and_idle_reprefill() {
        use super::{
            parse_idle_reprefill_flag, resolved_msg_split, resolved_turn_checkpoints,
            DEFAULT_CTX_CHECKPOINTS, DEFAULT_TURN_CHECKPOINTS,
        };
        assert_eq!(DEFAULT_CTX_CHECKPOINTS, 12);
        assert_eq!(DEFAULT_TURN_CHECKPOINTS, 8);
        assert_eq!(
            resolved_turn_checkpoints(DEFAULT_CTX_CHECKPOINTS, DEFAULT_TURN_CHECKPOINTS),
            8
        );
        // Explicit user --ctx-checkpoints N is respected and still clamped beyond the 4 reserved slots.
        assert_eq!(resolved_turn_checkpoints(4, DEFAULT_TURN_CHECKPOINTS), 0);
        assert_eq!(resolved_turn_checkpoints(8, DEFAULT_TURN_CHECKPOINTS), 4);
        assert_eq!(resolved_turn_checkpoints(16, 10), 10);

        // Explicit split settings take precedence on every engine.
        assert!(resolved_msg_split(None, "oxe"));
        assert!(!resolved_msg_split(Some(false), "oxe"));
        assert!(resolved_msg_split(Some(true), "oxe"));
        assert!(!resolved_msg_split(None, "fitq2"));
        assert!(resolved_msg_split(Some(true), "fitq2"));

        // --idle-reprefill defaults ON and supports bare flag, explicit bool, and --no-idle-reprefill.
        assert_eq!(
            parse_idle_reprefill_flag("--idle-reprefill", None),
            Some((true, 1))
        );
        assert_eq!(
            parse_idle_reprefill_flag("--idle-reprefill", Some("--slots")),
            Some((true, 1))
        );
        assert_eq!(
            parse_idle_reprefill_flag("--idle-reprefill", Some("false")),
            Some((false, 2))
        );
        assert_eq!(
            parse_idle_reprefill_flag("--idle-reprefill", Some("off")),
            Some((false, 2))
        );
        assert_eq!(
            parse_idle_reprefill_flag("--idle-reprefill", Some("0")),
            Some((false, 2))
        );
        assert_eq!(
            parse_idle_reprefill_flag("--idle-reprefill", Some("on")),
            Some((true, 2))
        );
        assert_eq!(
            parse_idle_reprefill_flag("--no-idle-reprefill", Some("--slots")),
            Some((false, 1))
        );
    }

    #[test]
    fn apple_m2_respects_allowed_cpu_ids() {
        let dir = std::env::temp_dir().join(format!("oxe-apple-pools-{}", std::process::id()));
        for cpu in 0..8 {
            let path = dir.join(format!("cpu{cpu}"));
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(
                path.join("cpu_capacity"),
                if cpu < 4 { "522" } else { "1024" },
            )
            .unwrap();
        }
        let all: Vec<_> = (0..8).collect();
        assert_eq!(
            default_oxe_cpu_pools_from(&all, &dir, false, true),
            (vec![4, 5, 6, 7], Some(all))
        );
        assert_eq!(
            default_oxe_cpu_pools_from(&[1, 4, 6], &dir, false, true),
            (vec![4, 6], Some(vec![1, 4, 6]))
        );
        assert_eq!(
            default_oxe_cpu_pools_from(&[4, 6], &dir, false, true),
            (vec![4, 6], None)
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn x2_elite_heterogeneous_prime_core_placement_filters_perf_cores() {
        use super::{default_oxe_cpu_pools_from, default_qwen4_threads_from};

        let dir =
            std::env::temp_dir().join(format!("oxe-v0511-x2-prime-pools-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // Synthetic 18-core X2 Elite: 6 Perf cores (0..6, cap=750) + 12 Prime cores (6..18,
        // cap=1024) arranged in three 4-core L2 clusters ({6..9}, {10..13}, {14..17}).
        for cpu in 0..6 {
            let p = dir.join(format!("cpu{cpu}/cache/index2"));
            std::fs::create_dir_all(&p).unwrap();
            std::fs::write(dir.join(format!("cpu{cpu}/cpu_capacity")), "750\n").unwrap();
            std::fs::write(p.join("shared_cpu_list"), "0-5\n").unwrap();
        }
        for (start, list) in [(6, "6-9\n"), (10, "10-13\n"), (14, "14-17\n")] {
            for cpu in start..start + 4 {
                let p = dir.join(format!("cpu{cpu}/cache/index2"));
                std::fs::create_dir_all(&p).unwrap();
                std::fs::write(dir.join(format!("cpu{cpu}/cpu_capacity")), "1024\n").unwrap();
                std::fs::write(p.join("shared_cpu_list"), list).unwrap();
            }
        }
        let all18: Vec<usize> = (0..18).collect();
        let (dec, pf) = default_oxe_cpu_pools_from(&all18, &dir, true, false);
        // Decode gets 8 cluster-strided Prime cores; Perf cores 0..6 are completely excluded!
        assert_eq!(dec, vec![6, 10, 14, 7, 11, 15, 8, 12]);
        assert!(dec.iter().all(|&c| c >= 6));
        // Prefill gets all 12 Prime cores (cluster-strided).
        let pf = pf.expect("separate prefill pool on 12 Prime cores");
        assert_eq!(pf.len(), 12);
        assert!(pf.iter().all(|&c| c >= 6));

        // Qwen4 default threads size from the 12 Prime cores -> (dec=8, verify=12 [T>=12], prefill=12).
        assert_eq!(default_qwen4_threads_from(18, &dir), (8, 12));
        assert_eq!(
            super::default_qwen4_thread_tiers_from(18, &dir),
            (8, 12, 12)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4_thread_tiers_and_pins() {
        use super::default_qwen4_thread_tiers_from;

        let empty =
            std::env::temp_dir().join(format!("oxe-v0515-qwen4-tiers-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&empty);
        // Preserve generic widths unless the full X Elite team is available.
        assert_eq!(default_qwen4_thread_tiers_from(8, &empty), (6, 6, 7));
        assert_eq!(default_qwen4_thread_tiers_from(12, &empty), (8, 8, 11));
        let all: Vec<_> = (0..12).collect();
        assert_eq!(
            super::qwen4_thread_tiers_for_mask(&all, 12, &empty, true),
            (8, 8, 10)
        );
        assert_eq!(
            super::qwen4_thread_tiers_for_mask(&all[..8], 8, &empty, true),
            (6, 6, 7)
        );
        let defaults = super::default_qwen4_threads_from(12, &empty);
        let settings = |decode, batch, env: &[(&str, usize)]| {
            super::qwen4_thread_settings(defaults, None, decode, batch, |key| {
                env.iter().find(|e| e.0 == key).map(|e| e.1)
            })
        };
        let pins = [
            ("OXE_QWEN4_DECODE_THREADS", 5),
            ("OXE_THREADS", 9),
            ("OXE_QWEN4_THREADS", 10),
        ];
        assert_eq!(settings(None, None, &[]), (8, 11));
        assert_eq!(
            settings(None, super::qwen4_thread_count("12"), &[]),
            (8, 12)
        );
        assert_eq!(settings(Some(6), None, &[]), (6, 11));
        assert_eq!(settings(None, None, &pins[..1]), (5, 11));
        assert_eq!(settings(None, None, &pins[..2]), (9, 9));
        assert_eq!(settings(None, None, &pins), (10, 10));
        assert_eq!(settings(Some(3), Some(7), &pins), (3, 7));
        assert_eq!(settings(None, Some(4), &pins[..1]), (4, 4));
    }

    #[test]
    fn qwen4_placement_profiles_respect_thread_pins() {
        let settings = |width, decode, batch, pin: Option<(&str, usize)>| {
            super::qwen4_thread_settings((8, 8), Some(width), decode, batch, |key| {
                pin.filter(|(k, _)| *k == key).map(|(_, n)| n)
            })
        };
        assert_eq!(settings(11, None, None, None), (11, 11));
        assert_eq!(settings(12, None, None, None), (12, 12));
        assert_eq!(settings(11, Some(6), None, None), (6, 8));
        assert_eq!(settings(12, None, Some(10), None), (8, 10));
        assert_eq!(settings(11, None, None, Some(("OXE_THREADS", 7))), (7, 7));
        assert_eq!(
            settings(12, None, None, Some(("OXE_QWEN4_DECODE_THREADS", 5))),
            (5, 8)
        );
    }
}
