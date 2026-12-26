//! `oxe admission --model M [--ctx N] [oxe-server launch arguments] [--margin-bytes B] --json`
//!
//! Prints, as JSON, the allocation bounds oxa's native local admission needs for one model and
//! launch profile. GGUF uses header-only inspection. FITQ uses native container validation
//! (including payload verification for v1); no device session is created.
//!
//! The launch arguments are the oxe-server names (`--ctx-size`/`-c`, `--oxe-cpus`,
//! `--oxe-prefill-cpus`, `--spec-type`, `--spec-draft-n-max`/`--draft-max`, `--cache-type-k/-v`,
//! `--mtp-head`, `--engine oxe`) resolved by the same rules as oxe-server (default depth per model,
//! sidecar head, KV type mapping). An option this command does not understand is an error: it
//! never guesses whether an option changes allocations. `arguments` in the output is the complete
//! resolved list the budget is valid for.

#[path = "fitq_admission.rs"]
mod fitq_admission;
pub(crate) use fitq_admission::inspect as inspect_fitq;
use model::admission::{self, HeadSource, Request, DEFAULT_MARGIN_BYTES, MARGIN_RULE, SCHEMA};
use model::engine::KvType;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const HELP: &str = "\
Usage: oxe admission --model M [--ctx N] [oxe-server launch options] [--margin-bytes B] --json

Print JSON allocation bounds. FITQ 1 verifies payloads; FITQ 2 reads the manifest and shard sizes.
  --model, -m M                   Read GGUF, FITQ 1/2 or HF/MLX checkpoints
  --streamed-experts               Stream FITQ experts (default: resident)
  --hot-experts-bytes N            Bound the hot cache (maximum 6 GiB)
  --multimodal                     Include FITQ vision weights
  --ctx, --ctx-size, -c N         Size allocations for N context positions
  --oxe-cpus LIST                  Set the decode CPU list
  --oxe-prefill-cpus LIST          Set the prefill CPU list
  --engine oxe|qwen4|nemochonk|fitq2  Select an engine (default: detect from checkpoint)
  --spec-type TYPE                 Select mtp, draft-mtp, draft-dspark, draft-dflash2, or none
  --spec-draft-n-max N             Set the draft depth
  --draft, --draft-max, --draft-n N  Enable speculation and set its draft depth
  --draft-model, -md PATH|none     Select a companion draft GGUF or FITQ DFlash2 (or none to disable auto-discovery)
  --oxe-npu-prefill MODE           NPU prefill offload (auto, device, emu, none)
  --oxe-kv-quant TYPE              Select f16 (oxe only), q8_0 or mixed q4_0
  --cache-type-k, -ctk TYPE         Set the key cache format (f16 or q8_0)
  --cache-type-v, -ctv TYPE         Set the value cache format (f16, q8_0 or q4_0 with q8_0 keys)
  --mtp-head PATH                  Select a separate MTP head
  --mtp-tune PATH                  Accept a server MTP tuning file
  --margin-bytes B                 Set the extra allocation margin in bytes
  --session-ram-bytes N            RAM for parked sessions (default: 0/256/512 MiB by host RAM; 0 turns it off)
  --state-cache DIR|default        Disk state store (default: on, `default` directory)
  --prefix-cache DIR|default       Disk prefix cache (default: on, `default` directory)
  --ctx-checkpoints N              Context checkpoints kept per session (default 12, Qwen4 2)
  --json                           Request JSON output (the default)
  -h, --help                       Show this help

The cache options are part of the product launch: when none is given the report adds
--state-cache default, --session-ram-bytes (counted in the budget), --prefix-cache default and
--ctx-checkpoints 12 for oxe, so a second request (a subagent child, a worker) does not wipe the first
session. A value you pass wins.

Also accepted from server launch arguments: --alias/-a, --host, --port,
--ubatch-size/-ub, --oxe-weights, --mtp-max-ctx, --mlock, and --mtp-sampled.
";

/// Options that change nothing the report computes (value arity 1), accepted so that a real
/// oxe-server argument list can be passed through unchanged.
const NEUTRAL_WITH_VALUE: &[&str] = &[
    "--alias",
    "-a",
    "--host",
    "--port",
    "--oxe-weights",
    "--mtp-max-ctx",
    "--oxe-npu-go-file",
];
const NEUTRAL_FLAGS: &[&str] = &["--mlock", "--mtp-sampled", "--json"];

/// On models with an MTP head, DFlash2 skips loading `blk.40` MTP (`-593 MiB`) and adds DFlash2 (`+160 MiB`)
/// for a net `-433 MiB` RSS savings in `allocation_budget`.
pub const QWEN4_MTP_SKIP_BYTES: u64 = 593 << 20;
pub const QWEN4_DFLASH2_RSS_BYTES: u64 = 160 << 20;
pub const QWEN4_DFLASH2_NET_SAVINGS_BYTES: u64 = QWEN4_MTP_SKIP_BYTES - QWEN4_DFLASH2_RSS_BYTES;

/// Dynamic CPU topology default: `"0-11"` on 12-core Yoga, `"0-7"` on 8-core Mini.
pub fn default_cpu_list() -> String {
    let n = std::thread::available_parallelism()
        .map(|c| c.get())
        .unwrap_or(8)
        .clamp(1, 12);
    if n <= 1 {
        "0".to_string()
    } else {
        format!("0-{}", n - 1)
    }
}

fn validate_npu_prefill_mode(v: &str) -> Result<(), String> {
    match v.trim().to_ascii_lowercase().as_str() {
        "auto" | "device" | "device:w8" | "device:fp16" | "emu" | "emu:w8" | "emu:fp16"
        | "none" | "off" => Ok(()),
        other => Err(format!(
            "--oxe-npu-prefill {other}: expected auto, device, device:w8, device:fp16, emu, emu:w8, emu:fp16, or none"
        )),
    }
}

#[derive(Default)]
struct Parsed {
    streamed: bool,
    hot: Option<u64>,
    multimodal: bool,
    model: Option<String>,
    engine: Option<String>,
    ctx: Option<usize>,
    cpus: Option<String>,
    prefill_cpus: Option<String>,
    force_dflash2: bool,
    spec_mtp: Option<bool>,
    draft_n_max: Option<usize>,
    draft_model: Option<String>,
    npu_prefill: Option<String>,
    ubatch: Option<usize>,
    kv_quant: Option<String>,
    cache_k: Option<String>,
    cache_v: Option<String>,
    mtp_head: Option<String>,
    mtp_tune: Option<String>,
    margin: Option<u64>,
    session_ram: Option<u64>,
    state_cache: Option<String>,
    prefix_cache: Option<String>,
    ctx_checkpoints: Option<usize>,
}

impl Parsed {
    fn launch_args(&self, engine: &str, ctx: usize) -> Vec<String> {
        vec![
            "--engine".into(),
            engine.into(),
            "--ctx-size".into(),
            ctx.to_string(),
            "--state-cache".into(),
            self.state_cache.as_deref().unwrap_or("default").into(),
            "--prefix-cache".into(),
            self.prefix_cache.as_deref().unwrap_or("default").into(),
        ]
    }

    fn nemo_depth(&self) -> usize {
        if self.spec_mtp == Some(false) {
            0
        } else {
            self.draft_n_max
                .unwrap_or(15)
                .min(nemoexp::MAX_VERIFY_ROWS - 1)
        }
    }
}

use server::cache::{default_session_ram_bytes, meminfo};

fn number<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T, String> {
    v.parse().map_err(|_| format!("{flag} {v}: not a number"))
}

/// Project a server launch onto the inputs used to size a profile. The caller
/// binds the model and context separately. Keep direct CLI parsing strict.
pub(crate) fn profile_args(args: &[String], qwen4: bool) -> Result<Vec<String>, String> {
    profile_args_inner(args, qwen4, true)
}

fn profile_args_inner(
    args: &[String],
    qwen4: bool,
    expand_placement: bool,
) -> Result<Vec<String>, String> {
    let mut opts = Vec::new();
    let mut words = args.iter();
    let mut has_cpus = false;
    let mut placement: Option<String> = None;
    while let Some(flag) = words.next() {
        match flag.as_str() {
            "--streamed-experts" | "--multimodal" => {
                opts.push(flag.clone());
                continue;
            }
            "--hot-experts-bytes"
            | "--engine"
            | "--spec-type"
            | "--spec-draft-n-max"
            | "--draft"
            | "--draft-max"
            | "--draft-n"
            | "--draft-model"
            | "-md"
            | "--oxe-dspark"
            | "--oxe-npu-prefill"
            | "--ubatch-size"
            | "-ub"
            | "--oxe-kv-quant"
            | "--margin-bytes"
            | "--session-ram-bytes"
            | "--ctx-checkpoints" => {}
            "--oxe-cpus" => has_cpus = true,
            "--oxe-prefill-cpus" | "--cache-type-k" | "-ctk" | "--cache-type-v" | "-ctv"
            | "--mtp-head" | "--mtp-tune"
                if !qwen4 => {}
            "--oxe-placement" => {
                let value = words
                    .next()
                    .ok_or_else(|| format!("{flag} needs a value"))?;
                placement = Some(value.clone());
                continue;
            }
            "--mtp" => {
                opts.extend(["--spec-type".into(), "draft-mtp".into()]);
                continue;
            }
            _ => continue,
        }
        let value = words
            .next()
            .ok_or_else(|| format!("{flag} needs a value"))?;
        opts.extend([flag.clone(), value.clone()]);
    }
    if expand_placement && !has_cpus {
        let team = match placement.as_deref() {
            Some("quiet") => sched::placement::quiet_profile_team(),
            Some("all") => Some(sched::online_allowed_cpus()),
            _ => None,
        };
        if let Some(team) = team.filter(|t| !t.is_empty()) {
            let csv = team
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            opts.extend(["--oxe-cpus".into(), csv]);
        }
    }
    Ok(opts)
}

fn parse(args: &[String]) -> Result<Parsed, String> {
    let mut p = Parsed::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if matches!(flag, "--streamed-experts" | "--multimodal") {
            p.streamed |= flag == "--streamed-experts";
            p.multimodal |= flag == "--multimodal";
            i += 1;
            continue;
        }
        if NEUTRAL_FLAGS.contains(&flag) {
            i += 1;
            continue;
        }
        let value = || {
            args.get(i + 1)
                .cloned()
                .ok_or_else(|| format!("{flag} needs a value"))
        };
        if NEUTRAL_WITH_VALUE.contains(&flag) {
            value()?;
            i += 2;
            continue;
        }
        let v = value().map_err(|e| {
            format!("{e} (or {flag} is not an option `oxe admission` understands; it never guesses whether an option changes allocations)")
        })?;
        match flag {
            "--hot-experts-bytes" => p.hot = Some(number(flag, &v)?),
            "--model" | "-m" => p.model = Some(v),
            "--ctx" | "--ctx-size" | "-c" => p.ctx = Some(number(flag, &v)?),
            "--oxe-cpus" => p.cpus = Some(v),
            "--oxe-prefill-cpus" => p.prefill_cpus = Some(v),
            "--engine" => {
                if !matches!(v.as_str(), "oxe" | "qwen4" | "nemochonk" | "fitq2") {
                    return Err(format!(
                        "--engine {v}: expected --engine oxe, fitq2, nemochonk or qwen4 (Flash has its own streaming admission)"
                    ));
                }
                p.engine = Some(v);
            }
            "--spec-type" => {
                for t in v.split(',') {
                    p.force_dflash2 = matches!(t, "draft-dflash" | "draft-dflash2");
                    match t {
                        "mtp" => {
                            p.spec_mtp = Some(true);
                            p.draft_model.get_or_insert_with(|| "none".into());
                        }
                        "draft-mtp" | "draft-dspark" | "draft-dflash" | "draft-dflash2" => {
                            p.spec_mtp = Some(true)
                        }
                        "none" => p.spec_mtp = Some(false),
                        x => {
                            return Err(format!(
                                "--spec-type {x}: mtp, draft-mtp, draft-dspark, draft-dflash2, or none"
                            ))
                        }
                    }
                }
            }
            "--spec-draft-n-max" => p.draft_n_max = Some(number(flag, &v)?),
            "--draft" | "--draft-max" | "--draft-n" => {
                p.draft_n_max = Some(number(flag, &v)?);
                p.spec_mtp = Some(true);
            }
            "--draft-model" | "-md" | "--oxe-dspark" => p.draft_model = Some(v),
            "--oxe-npu-prefill" => {
                validate_npu_prefill_mode(&v)?;
                p.npu_prefill = Some(v.trim().to_ascii_lowercase());
            }
            "--ubatch-size" | "-ub" => p.ubatch = Some(number(flag, &v)?),
            "--oxe-kv-quant" => {
                if !matches!(v.as_str(), "f16" | "q8_0" | "q4_0") {
                    return Err(format!("invalid --oxe-kv-quant {v}"));
                }
                p.kv_quant = Some(v);
            }
            "--cache-type-k" | "-ctk" => p.cache_k = Some(v),
            "--cache-type-v" | "-ctv" => p.cache_v = Some(v),
            "--mtp-head" => p.mtp_head = Some(v),
            "--mtp-tune" => p.mtp_tune = Some(v),
            "--margin-bytes" => p.margin = Some(number(flag, &v)?),
            "--session-ram-bytes" => p.session_ram = Some(number(flag, &v)?),
            "--state-cache" => p.state_cache = Some(v),
            "--prefix-cache" => p.prefix_cache = Some(v),
            "--ctx-checkpoints" => p.ctx_checkpoints = Some(number(flag, &v)?),
            other => {
                return Err(format!(
                    "unknown option {other}: `oxe admission` takes --model, --ctx, --oxe-cpus, --oxe-prefill-cpus, --spec-type, --spec-draft-n-max, --cache-type-k/-v, --mtp-head, --margin-bytes and --json; it never guesses whether another option changes allocations"
                ))
            }
        }
        i += 2;
    }
    Ok(p)
}

/// oxe-server's mapping of the two cache types to the engine's KV type.
fn kv_type(k: &str, v: &str) -> Result<KvType, String> {
    Ok(match (k, v) {
        ("f16", "f16") => KvType::F16,
        ("q8_0", "f16") => KvType::K8,
        ("f16", "q8_0") => KvType::V8,
        ("q8_0", "q8_0") => KvType::KV8,
        ("q8_0", "q4_0") => KvType::K8V4,
        (k, v) => {
            return Err(format!(
                "--cache-type-k {k} / --cache-type-v {v}: oxe supports f16, q8_0 and Q8_0 K with Q4_0 V"
            ))
        }
    })
}

fn cpu_count(flag: &str, list: &str) -> Result<usize, String> {
    let cpus = sched::parse_cpu_list(list).map_err(|e| format!("{flag}: {e}"))?;
    let (kept, _) = sched::clamp_to_allowed(&cpus);
    if kept.is_empty() {
        return Err(format!(
            "{flag}: none of the CPUs {cpus:?} is available to this process"
        ));
    }
    Ok(kept.len())
}

/// Native, mmap-backed Qwen4 text profile. Account for every backbone
/// tensor across shards. The n-gram table is faulted by row on demand.
fn qwen4_report(model: &Path, args: &[String], parsed: &Parsed) -> Result<Value, String> {
    let mut kv_quant = None;
    let mut ubatch_opt: Option<usize> = None;
    let depth = parsed.draft_n_max;
    let draft_model = parsed.draft_model.as_deref();
    let spec_disabled = parsed.spec_mtp == Some(false);
    let mut npu_prefill: Option<String> = None;
    let mut options = args.iter();
    while let Some(flag) = options.next() {
        match flag.as_str() {
            "--json" => (),
            "--oxe-kv-quant" => match options.next().map(String::as_str) {
                Some(v @ ("q8_0" | "q4_0")) => kv_quant = Some(v),
                _ => return Err("Qwen4 KV requires q8_0 or q4_0".into()),
            },
            "--model"
            | "-m"
            | "--ctx"
            | "--ctx-size"
            | "-c"
            | "--engine"
            | "--margin-bytes"
            | "--oxe-cpus"
            | "--oxe-npu-go-file"
            | "--draft-model"
            | "-md"
            | "--oxe-dspark"
            | "--spec-type"
            | "--spec-draft-n-max"
            | "--draft"
            | "--draft-max"
            | "--draft-n"
            | "--state-cache"
            | "--prefix-cache"
            | "--session-ram-bytes" => {
                options.next();
            }
            "--ubatch-size" | "-ub" => {
                let raw = options
                    .next()
                    .ok_or_else(|| format!("{flag} needs a value"))?;
                let u: usize = number(flag, raw)?;
                if !(1..=4096).contains(&u) {
                    return Err("Qwen4 --ubatch-size must be in 1..=4096".into());
                }
                ubatch_opt = Some(u);
            }
            "--oxe-npu-prefill" => {
                let raw = options
                    .next()
                    .ok_or_else(|| format!("{flag} needs a value"))?;
                validate_npu_prefill_mode(raw)?;
                npu_prefill = Some(raw.trim().to_ascii_lowercase());
            }
            "--ctx-checkpoints" => {
                if options.next().map(String::as_str) != Some("2") {
                    return Err("the Qwen4 profile requires --ctx-checkpoints 2".into());
                }
            }
            _ => return Err(format!("unsupported Qwen4 admission option {flag}")),
        }
    }
    let weights = gguf::qwen4::Weights::open(model)?;
    let ctx = parsed.ctx.unwrap_or(16_384);
    if !(1..=1_048_576).contains(&ctx) {
        return Err("Qwen4 context must be in 1..=1048576".into());
    }
    let margin = parsed.margin.unwrap_or(1 << 30);
    if margin == 0 {
        return Err("Qwen4 margin must be positive".into());
    }
    let companion_draft = model::dflash::resolve_qwen4_draft(
        model,
        draft_model,
        spec_disabled,
        parsed.force_dflash2,
    )?;
    let has_dflash2 = companion_draft
        .as_deref()
        .is_some_and(model::dflash::is_dflash2_gguf);
    let resolved_npu: Option<String> = match npu_prefill.as_deref().map(str::trim) {
        None => None,
        Some(m) if m.eq_ignore_ascii_case("none") || m.eq_ignore_ascii_case("off") => None,
        Some(m) if m.eq_ignore_ascii_case("auto") => {
            model::dflash::probe_npu_device().map(|_| "auto".to_string())
        }
        Some(m) => Some(m.to_string()),
    };
    let ubatch = ubatch_opt.unwrap_or_else(|| {
        server::defaults::default_qwen4_ubatch(
            resolved_npu.is_some(),
            cfg!(all(target_os = "macos", target_arch = "aarch64")),
        )
    });

    // Ten attention layers: Q8_0 K and Q8_0 or Q4_0 V (2 x 256 each)
    // and compact pooled F16 indexer keys (128 * 2 / 4 = 64 B/pos; raw tail ring is 8 KiB/layer).
    // Reserve scratch for the bounded ubatch, attention mask and indexer, graph arenas,
    // recurrent state and snapshots. Only credit skipped MTP if the head exists.
    let v_block = if kv_quant == Some("q4_0") { 18 } else { 34 };
    let kv = 10 * (2 * 256 / 32 * (34 + v_block) + 128 * 2 / 4);
    let has_mtp = !weights.mtp_tensors.is_empty();
    let session_ram = parsed
        .session_ram
        .unwrap_or_else(|| default_session_ram_bytes(meminfo().0));
    // The original workspace allowance covers the 2048-row fallback.
    // Charge the additional ring bytes when a full-attention draft grows.
    let extra_kv = if let Some(path) = companion_draft.as_deref().filter(|_| has_dflash2) {
        let g = gguf::Gguf::open(path).map_err(|e| format!("DFlash2: {e}"))?;
        if g.header.get("dflash.block_count").is_some() {
            let bytes = |rows| {
                model::dflash::draft_kv_bytes(&g.header, rows)
                    .ok_or("invalid DFlash2 KV dimensions")
            };
            bytes(ctx)?.saturating_sub(bytes(2048)?)
        } else {
            0
        }
    } else {
        0
    };
    let workspace = qwen4_workspace_bytes(ctx, has_dflash2, has_mtp)
        .checked_add(gguf::qwen4::draft_budget(
            std::env::var_os("OXE_QWEN4_VTCM_DRAFTER").is_some(),
            std::env::var("OXE_QWEN4_ONLINE_DISTILL").ok().as_deref(),
        ))
        .and_then(|n| n.checked_add(extra_kv))
        .and_then(|n| n.checked_add(session_ram))
        .ok_or("Qwen4 session budget overflow")?;
    let admission_weights = weights.admission_resident_bytes();
    let weights_note = if extra_kv > 0 {
        "DFlash2 includes a 160 MiB base allowance and the larger KV ring. Any MTP head is skipped."
    } else if has_dflash2 && !has_mtp {
        "DFlash2 adds 160 MiB to the workspace budget. This model has no MTP head."
    } else if has_dflash2 {
        "oxe serve counts dense backbone tensors plus the minimum routed-expert LFU cache (32 page-rounded packed slots per layer); DFlash2 skips blk.40 MTP (-593 MiB) and adds +160 MiB DFlash2 (net -433 MiB RSS)"
    } else if admission_weights < weights.resident_bytes {
        "oxe serve counts dense backbone + any MTP tensors plus the minimum routed-expert LFU cache (32 page-rounded packed slots per layer); remaining routed experts stream via O_DIRECT and the n-gram table is read by row"
    } else {
        "oxe serve counts the backbone tensors across all shards; the n-gram table is read by row"
    };
    let mut arguments = parsed.launch_args("qwen4", ctx);
    if let Some(list) = &parsed.cpus {
        cpu_count("--oxe-cpus", list)?;
        arguments.extend(["--oxe-cpus".into(), list.clone()]);
    }
    arguments.extend([
        "--ubatch-size".to_string(),
        ubatch.to_string(),
        "--ctx-checkpoints".to_string(),
        "2".to_string(),
        "--session-ram-bytes".to_string(),
        session_ram.to_string(),
    ]);
    if let Some(v) = kv_quant {
        arguments.extend(["--oxe-kv-quant".into(), v.into()]);
    }
    if spec_disabled {
        arguments.extend(["--spec-type".into(), "none".into()]);
    } else {
        if let Some(ref draft) = companion_draft {
            if has_dflash2 {
                arguments.extend(["--spec-type".into(), "draft-dflash2".into()]);
            }
            arguments.extend(["--draft-model".into(), draft.display().to_string()]);
        } else if has_mtp {
            arguments.extend(["--spec-type".into(), "mtp".into()]);
        } else if draft_model.is_some() {
            arguments.extend(["--draft-model".into(), "none".into()]);
        }
        if let Some(n) = depth {
            arguments.extend(["--draft".into(), n.to_string()]);
        }
    }
    if let Some(ref npu_arg) = resolved_npu {
        arguments.extend(["--oxe-npu-prefill".into(), npu_arg.clone()]);
    }
    Ok(json!({
        "schema": SCHEMA,
        "engine": "qwen4",
        "speculative": !spec_disabled && (has_dflash2 || has_mtp),
        "engine_version": env!("CARGO_PKG_VERSION"),
        "model": {
            "path": model,
            "file_bytes": weights.files.iter().map(|f| f.file_bytes).sum::<u64>(),
            "resident_weight_bytes": admission_weights,
            "architecture": "qwen4exp",
            "n_ctx_train": 1_048_576,
        },
        "arguments": arguments,
        "limits": {
            "context_window": ctx,
            "max_output": ctx,
            "allocation_budget": {
                "kv_bytes_per_position": kv,
                "scratch_bytes": workspace,
                "mtp_state_bytes": 0,
                "margin_bytes": margin,
            },
        },
        "warnings": [],
        "weights_note": weights_note,
    }))
}

fn qwen4_workspace_bytes(ctx: usize, has_dflash2: bool, has_mtp: bool) -> u64 {
    let base = (2u64 << 30) + 2048 * (ctx as u64).next_multiple_of(256);
    if has_dflash2 && !has_mtp {
        base + QWEN4_DFLASH2_RSS_BYTES
    } else if has_dflash2 {
        base.saturating_sub(QWEN4_DFLASH2_NET_SAVINGS_BYTES)
    } else {
        base
    }
}

/// The whole command on an argument list (after `admission`): the report as JSON, or why not.
pub fn report_json(args: &[String]) -> Result<Value, String> {
    let (total, available) = meminfo();
    #[cfg(target_os = "linux")]
    let available = available.and_then(server::cache::launch_available_memory);
    report_with_memory(args, (total, available))
}

/// Catalogue construction uses the physical ceiling. The supervisor checks
/// live availability (including reclaim from an active child) at launch.
pub(crate) fn fitq_profile(
    path: &Path,
    target: &oxe_control::checkpoint::Checkpoint,
    ctx: u32,
    args: &[String],
) -> Result<Value, String> {
    let mut p = parse(&profile_args_inner(args, true, false)?)?;
    p.ctx = Some(ctx as usize);
    fitq_admission::report(path, target, &p, meminfo().0, None)
}

fn report_with_memory(
    args: &[String],
    (mem_total, mem_available): (Option<u64>, Option<u64>),
) -> Result<Value, String> {
    let p = parse(args)?;
    let model = PathBuf::from(p.model.as_deref().ok_or("--model is required")?);
    if let Some(target) = inspect_fitq(&model).map_err(|e| format!("FITQ: {e}"))? {
        return fitq_admission::report(&model, &target, &p, mem_total, mem_available);
    }
    if p.engine.as_deref() == Some("fitq2") || p.streamed || p.multimodal || p.hot.is_some() {
        return Err("FITQ options require a FITQ model".into());
    }
    if p.engine.as_deref() == Some("nemochonk")
        || nemoexp::is_directory(&model)
        || (model.is_file()
            && gguf::Gguf::open(&model).is_ok_and(|g| g.header.architecture() == Some("nemochonk")))
    {
        let bytes = nemoexp::inspect(&model)?;
        let kv_mode = match p.kv_quant.as_deref() {
            Some("q4_0") => nemoexp::KvMode::Tq4,
            Some("q8_0") => nemoexp::KvMode::Fp8,
            Some("f16") => nemoexp::KvMode::F16,
            _ => nemoexp::kv_mode(),
        };
        let ctx = p.ctx.unwrap_or(8192);
        if !(1..=1048576).contains(&ctx)
            || p.draft_model.as_deref().is_some_and(|d| d != "none")
            || p.engine.as_deref() == Some("qwen4")
            || p.npu_prefill
                .as_deref()
                .is_some_and(|x| !matches!(x, "auto" | "none" | "off"))
        {
            return Err("unsupported Nano launch options".into());
        }
        let tok = if model.is_dir() {
            tokenizer::Tokenizer::from_hf(&model)
        } else {
            tokenizer::Tokenizer::from_gguf(&model)
        }
        .map_err(|e| e.to_string())?;
        if tok.n_vocab() != 262144 {
            return Err("invalid Nano vocabulary".into());
        }
        let session_ram = p.session_ram.unwrap_or(256 << 20);
        let scratch = nemoexp::RESERVE
            .checked_add(session_ram)
            .ok_or("Nano session budget overflow")?;
        let mut arguments = p.launch_args("nemochonk", ctx);
        if let Some(q) = &p.kv_quant {
            arguments.extend(["--oxe-kv-quant".into(), q.clone()]);
        }
        if let Some(npu) = &p.npu_prefill {
            arguments.extend(["--oxe-npu-prefill".into(), npu.clone()]);
        }
        arguments.extend([
            "--spec-draft-n-max".into(),
            p.nemo_depth().to_string(),
            "--session-ram-bytes".into(),
            session_ram.to_string(),
        ]);
        if let Some(n) = p.ctx_checkpoints {
            arguments.extend(["--ctx-checkpoints".into(), n.to_string()]);
        }
        return Ok(json!({
            "schema": SCHEMA,
            "engine": "nemochonk",
            "speculative": p.nemo_depth() > 0,
            "engine_version": env!("CARGO_PKG_VERSION"),
            "model": {
                "path": model,
                "architecture": "nemochonk",
                "resident_backbone_bytes": bytes,
                "n_ctx_train": 1048576
            },
            "launch": {
                "context": ctx,
                "kv_type": match kv_mode {
                    nemoexp::KvMode::Tq4 => "tq4",
                    nemoexp::KvMode::Fp8 => "q8",
                    nemoexp::KvMode::F16 => "f16",
                },
            },
            "arguments": arguments,
            "warnings": [],
            "limits": {
                "context_window":ctx,
                "max_output":ctx.min(4096),
                "allocation_budget": {
                    "kv_bytes_per_position":nemoexp::kv_budget_mode(kv_mode),
                    "scratch_bytes":scratch,
                    "mtp_state_bytes":0,
                    "margin_bytes":p.margin.unwrap_or(512<<20)
                }
            }
        }));
    }
    if model.is_dir() {
        if p.draft_model.is_some()
            || p.spec_mtp == Some(true)
            || p.npu_prefill
                .as_deref()
                .is_some_and(|x| !matches!(x, "auto" | "none" | "off"))
            || p.engine.as_deref() == Some("qwen4")
        {
            return Err("checkpoint directories use automatic SAM".into());
        }
        let weights = model::mlx::Model::open(&model)?;
        tokenizer::Tokenizer::from_hf(&model).map_err(|e| e.to_string())?;
        let ctx = p.ctx.unwrap_or_else(|| weights.default_context());
        weights.validate_context(ctx)?;
        let scratch = (256u64 << 20)
            .checked_add(p.session_ram.unwrap_or_default())
            .ok_or("MLX session budget overflow")?;
        let mut arguments = p.launch_args("oxe", ctx);
        arguments.extend([
            "--ctx-checkpoints".into(),
            p.ctx_checkpoints.unwrap_or(12).to_string(),
        ]);
        if let Some(bytes) = p.session_ram {
            arguments.extend(["--session-ram-bytes".into(), bytes.to_string()]);
        }
        return Ok(json!({
            "schema": SCHEMA,
            "engine": "oxe",
            "speculative": p.spec_mtp != Some(false),
            "engine_version": env!("CARGO_PKG_VERSION"),
            "model": {
                "path": model,
                "file_bytes": weights.bytes(),
                "architecture": weights.desc.arch,
                "n_ctx_train": weights.desc.n_ctx_train,
            },
            "launch": {"context":ctx, "kv_type":"f32", "decode_threads":1, "prefill_threads":1},
            "arguments": arguments,
            "warnings": [],
            "limits": {
                "context_window": ctx,
                "max_output": ctx.min(4096),
                "allocation_budget": {
                    "kv_bytes_per_position": weights.kv_bytes(),
                    "scratch_bytes": scratch,
                    "mtp_state_bytes": 0,
                    "margin_bytes": p.margin.unwrap_or(512 << 20),
                }
            }
        }));
    }
    let file_bytes = std::fs::metadata(&model)
        .map_err(|e| format!("{}: {e}", model.display()))?
        .len();
    let g = gguf::Gguf::open(&model).map_err(|e| format!("{}: {e}", model.display()))?;
    if gguf::qwen4::is_35b(&g.header) {
        return qwen4_report(&model, args, &p);
    }
    if p.engine.as_deref() == Some("qwen4") {
        return Err("--engine qwen4 requires Qwen4-35B-A3B GGUF".into());
    }
    // Leave placement to the server unless the caller supplied a CPU list.
    let (decode, default_prefill) = match &p.cpus {
        Some(list) => {
            let count = cpu_count("--oxe-cpus", list)?;
            (count, count)
        }
        None => {
            let (decode, prefill) = server::cpu_pools::default_oxe_cpu_pools_for(
                g.header.architecture().and_then(model::desc::Arch::parse),
            );
            (
                decode.len(),
                prefill.as_ref().map_or(decode.len(), Vec::len),
            )
        }
    };
    let prefill = match &p.prefill_cpus {
        Some(list) => cpu_count("--oxe-prefill-cpus", list)?,
        None => default_prefill,
    };
    let cache_k = p.cache_k.clone().unwrap_or_else(|| "f16".into());
    let cache_v = p.cache_v.clone().unwrap_or_else(|| "f16".into());
    let kv = match p.kv_quant.as_deref() {
        Some(v) => KvType::parse(v).ok_or("invalid --oxe-kv-quant")?,
        None if cache_k == "f16" && cache_v == "f16" => {
            KvType::for_model(&model::desc::ModelDesc::from_header(&g.header)?)?
        }
        None => kv_type(&cache_k, &cache_v)?,
    };

    let (ctx, mut ctx_source) = match p.ctx {
        Some(c) => (c, "requested"),
        None => (
            admission::trained_context(&g.header)?,
            "model context_length",
        ),
    };

    // Automatic placement must fit the required resident graph even on
    // machines with enough RAM for a longer CPU context. Preserve pins.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let ctx = if p.ctx.is_none()
        && ctx > oxe_metal::moe::MAX_DECODE_CONTEXT
        && g.header.architecture() == Some("minicpm5_moe")
        && oxe_metal::moe::decode_enabled()
        && oxe_metal::moe::decode_required()
    {
        ctx_source = "MiniCPM5 Metal decode";
        oxe_metal::moe::MAX_DECODE_CONTEXT
    } else {
        ctx
    };

    // MTP depth, as oxe-server resolves it
    let head_path = model::mtp::mtp_head_path(&model, p.mtp_head.as_deref().map(Path::new));
    let model_default = model::mtp::default_mtp_depth(&model, head_path.as_deref());
    let tune = p
        .mtp_tune
        .as_ref()
        .map(PathBuf::from)
        .or_else(|| Some(model.with_extension("mtp-tune.json")).filter(|t| t.exists()));
    if let Some(path) = tune.filter(|_| p.spec_mtp != Some(false) && p.draft_n_max.is_none()) {
        return Err(format!(
            "an MTP tune table ({}) decides the MTP depth inside oxe-server; pass --spec-draft-n-max N or --spec-type none so the budget is for a stated depth",
            path.display()
        ));
    }
    let depth = match p.spec_mtp {
        Some(false) => 0,
        Some(true) => p
            .draft_n_max
            .unwrap_or(if model_default > 0 { model_default } else { 2 }),
        None if model_default > 0 => p.draft_n_max.unwrap_or(model_default),
        None => 0,
    };
    let companion_draft = if p.mtp_head.is_none()
        && !(p.spec_mtp == Some(true) && p.draft_model.is_none() && depth > 0)
    {
        model::dflash::resolve_companion_draft(
            &model,
            p.draft_model.as_deref(),
            p.spec_mtp == Some(false),
        )
    } else {
        None
    };

    // Companion drafts use the target's verify lanes, not an MTP head.
    let depth = if companion_draft.is_some() {
        if p.draft_n_max.is_some_and(|d| d >= model::engine::MAX_LANES) {
            return Err("draft depth exceeds available verify lanes".into());
        }
        0
    } else {
        depth
    };
    if depth > 3 {
        return Err("--spec-draft-n-max must be 1..3 for draft-mtp".into());
    }
    let head = match (&head_path, depth > 0) {
        (Some(h), true) => {
            let hg = gguf::Gguf::open(h).map_err(|e| format!("MTP head {}: {e}", h.display()))?;
            let bytes = hg.file_bytes;
            Some((hg, bytes))
        }
        _ => None,
    };
    let mut rq = Request {
        n_ctx: ctx,
        kv,
        mtp_depth: depth,
        head: head.as_ref().map(|(hg, bytes)| HeadSource {
            header: &hg.header,
            file_bytes: *bytes,
        }),
        decode_threads: decode,
        prefill_threads: prefill,
        margin_bytes: p.margin.unwrap_or(DEFAULT_MARGIN_BYTES),
    };
    let mut r = admission::report(&g.header, &rq)?;

    let session_ram = p
        .session_ram
        .unwrap_or_else(|| default_session_ram_bytes(mem_total));
    let draft = companion_draft
        .as_ref()
        .filter(|_| p.ctx.is_none())
        .map(|path| gguf::Gguf::open(path).map_err(|e| format!("draft {}: {e}", path.display())))
        .transpose()?;
    let required = |report: &admission::Report| -> Result<u64, String> {
        let base = file_bytes
            .saturating_add(report.engine.total(decode, prefill) as u64)
            .saturating_add(session_ram);
        if p.ctx.is_some() {
            return Ok(base.saturating_add(rq.margin_bytes));
        }
        let reserve = server::cache::launch_reserve(report.n_ctx_requested);
        let draft_bytes = if let Some(g) = &draft {
            let kv = model::dflash::draft_kv_bytes(&g.header, report.n_ctx_capacity)
                .ok_or_else(|| format!("invalid draft KV dimensions in {}", g.path.display()))?;
            g.file_bytes.saturating_add(kv)
        } else {
            0
        };
        Ok(base
            .saturating_add(draft_bytes)
            .saturating_add(report.mtp_head_file_bytes)
            .saturating_add(rq.margin_bytes.max(reserve)))
    };
    if let (None, Some(available)) = (p.ctx, mem_available) {
        // Try the trained length first. If nothing fits, warn at the smallest
        // candidate and leave the final admission check to the server.
        for smaller in [262_144, 131_072, 65_536, 32_768, 16_384, 8_192] {
            if smaller >= ctx {
                continue;
            }
            if required(&r)? <= available {
                break;
            }
            rq.n_ctx = smaller;
            ctx_source = "available memory";
            r = admission::report(&g.header, &rq)?;
        }
    }

    let mut arguments = p.launch_args("oxe", r.n_ctx_requested);
    if let Some(list) = p.cpus {
        arguments.extend(["--oxe-cpus".into(), list]);
    }
    if let Some(l) = &p.prefill_cpus {
        arguments.extend(["--oxe-prefill-cpus".into(), l.clone()]);
    }
    let desc = model::desc::ModelDesc::from_header(&g.header)?;
    if let Some(draft) = &companion_draft {
        // Keep automatic discovery automatic for MiniCPM5. The server can
        // exchange a companion for SAM if memory is tight at load time.
        let allow_pressure_sam = p.draft_model.is_none()
            && p.spec_mtp.is_none()
            && p.draft_n_max.is_none()
            && model::weights::TightMiniCpm5::detect(&desc, &g).is_some()
            && gguf::Gguf::open(draft).is_ok_and(|d| {
                model::dflash::draft_kv_bytes(&d.header, r.n_ctx_requested).is_some()
            });
        if !allow_pressure_sam {
            arguments.extend(["--draft-model".into(), draft.display().to_string()]);
        }
        if let Some(depth) = p.draft_n_max {
            arguments.extend(["--spec-draft-n-max".into(), depth.to_string()]);
        }
    } else if r.mtp_depth > 0 {
        arguments.extend([
            "--spec-type".into(),
            "draft-mtp".into(),
            "--spec-draft-n-max".into(),
            r.mtp_depth.to_string(),
        ]);
        if let Some(h) = &head_path {
            arguments.extend(["--mtp-head".into(), h.display().to_string()]);
        }
    } else if p.spec_mtp == Some(false)
        || (desc.transformer.is_none() && !(desc.arch == "nanbeige" && desc.num_loops >= 2))
    {
        arguments.extend(["--spec-type".into(), "none".into()]);
    } else {
        if p.draft_model.is_some() {
            arguments.extend(["--draft-model".into(), "none".into()]);
        }
        // Preserve the server's suffix-only default without probing for an MTP head.
        arguments.extend([
            "--spec-draft-n-max".into(),
            p.draft_n_max.unwrap_or(3).to_string(),
        ]);
    }
    let resolved_npu: Option<String> = match p.npu_prefill.as_deref().map(str::trim) {
        None => None,
        Some(m) if m.eq_ignore_ascii_case("none") || m.eq_ignore_ascii_case("off") => None,
        Some(m) if m.eq_ignore_ascii_case("auto") => {
            let npu_compatible = !matches!(r.architecture.as_str(), "gemma2" | "gemma3")
                && (r.mtp_depth == 0 || companion_draft.is_some());
            if npu_compatible && model::dflash::probe_npu_device().is_some() {
                Some("auto".to_string())
            } else {
                None
            }
        }
        Some(m) => Some(m.to_string()),
    };
    if let Some(npu_arg) = &resolved_npu {
        arguments.extend(["--oxe-npu-prefill".into(), npu_arg.clone()]);
    }
    if let Some(ub) = p.ubatch {
        arguments.extend(["--ubatch-size".into(), ub.to_string()]);
    } else if resolved_npu.is_some() {
        arguments.extend([
            "--ubatch-size".into(),
            server::defaults::OXE_NPU_UBATCH.to_string(),
        ]);
    }
    if let Some(v) = p.kv_quant {
        arguments.extend(["--oxe-kv-quant".into(), v]);
    } else if cache_k != "f16" || cache_v != "f16" {
        arguments.extend([
            "--cache-type-k".into(),
            cache_k,
            "--cache-type-v".into(),
            cache_v,
        ]);
    }

    // Cache capacity of the product launch (owner values win). Without it the engine keeps no
    // parked session: any other request (a subagent child, a worker) resets the live sequence and
    // the parent re-prefills its whole context.
    arguments.extend([
        "--session-ram-bytes".into(),
        session_ram.to_string(),
        "--ctx-checkpoints".into(),
        p.ctx_checkpoints.unwrap_or(12).to_string(),
    ]);
    let mut warnings: Vec<String> = Vec::new();
    {
        let need = required(&r)?;
        if let Some(avail) = mem_available.filter(|a| *a < need) {
            warnings.push(format!(
                "memory is low: {} MiB available, the weights, engine allocations, {} MiB of session RAM and the margin need {} MiB; the parked-session RAM may be paged out or the load may fail (set --session-ram-bytes to change it)",
                avail >> 20,
                session_ram >> 20,
                need >> 20
            ));
        }
    }

    // the parked-session RAM is anonymous memory the engine may fill: it is part of the budget
    let b = r.budget;
    let e = &r.engine;
    let bt = &r.bytes_per_token;
    Ok(json!({
        "schema": SCHEMA,
        "engine": "oxe",
        "speculative": !arguments.windows(2).any(|pair| pair == ["--spec-type", "none"]),
        "engine_version": env!("CARGO_PKG_VERSION"),
        "model": {
            "path": model.display().to_string(),
            "file_bytes": file_bytes,
            "architecture": r.architecture,
            "n_ctx_train": r.n_ctx_train,
        },
        "launch": {
            "context": r.n_ctx_requested,
            "context_source": ctx_source,
            "context_capacity": r.n_ctx_capacity,
            "kv_type": r.kv.name(),
            "mtp_depth": r.mtp_depth,
            "mtp_fallback": r.mtp_fallback,
            "mtp_head_file_bytes": r.mtp_head_file_bytes,
            "decode_threads": r.decode_threads,
            "prefill_threads": r.prefill_threads,
            "session_ram_bytes": session_ram,
            "recurrent_slots": r.recurrent_slots,
            "lanes": r.lanes,
            "attention_layers_with_kv": r.attention_layers,
            "recurrent_layers": r.recurrent_layers,
        },
        "arguments": arguments,
        "warnings": warnings,
        "limits": {
            "context_window": r.n_ctx_requested,
            "max_output": r.n_ctx_requested,
            "allocation_budget": {
                "kv_bytes_per_position": b.kv_bytes_per_position,
                "scratch_bytes": b.scratch_bytes.checked_add(session_ram).ok_or("session budget overflow")?,
                "mtp_state_bytes": b.mtp_state_bytes,
                "margin_bytes": b.margin_bytes,
            },
        },
        "max_output_basis": "the engine's own bound is the context length; narrower limits are the owner's choice",
        "margin_rule": MARGIN_RULE,
        "weights_note": "oxa adds the model file size (full residency) to the budget itself",
        "engine_allocation": {
            "kv_bytes_at_capacity": e.kv,
            "recurrent_bytes": e.recurrent,
            "decode_scratch_bytes": e.decode_scratch,
            "decode_per_thread_bytes": e.decode_per_thread,
            "prefill_per_thread_bytes": e.prefill_per_thread,
            "total_bytes": e.total(r.decode_threads, r.prefill_threads),
        },
        "bytes_per_token": {
            "weights": bt.weights(),
            "state_rw": bt.state_rw,
            "total_at_ctx": bt.total(),
        },
    }))
}

pub fn run(args: &[String]) -> ! {
    if matches!(args, [flag] if matches!(flag.as_str(), "-h" | "--help")) {
        print!("{HELP}");
        std::process::exit(0);
    }
    match report_json(args) {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap());
            std::process::exit(0)
        }
        Err(e) => {
            eprintln!("oxe admission: {e}");
            std::process::exit(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        default_cpu_list, default_session_ram_bytes as ram, qwen4_workspace_bytes,
        validate_npu_prefill_mode, QWEN4_DFLASH2_NET_SAVINGS_BYTES,
    };

    #[test]
    fn disk_caches_and_nemo_depth_respect_launch_overrides() {
        let mut p = super::Parsed::default();
        for engine in ["qwen4", "nemochonk", "oxe"] {
            assert_eq!(
                p.launch_args(engine, 4096),
                [
                    "--engine",
                    engine,
                    "--ctx-size",
                    "4096",
                    "--state-cache",
                    "default",
                    "--prefix-cache",
                    "default"
                ]
            );
        }
        assert_eq!(p.nemo_depth(), 15);
        p.state_cache = Some("state".into());
        p.prefix_cache = Some("prefix".into());
        assert_eq!(
            p.launch_args("qwen4", 4096)[4..],
            ["--state-cache", "state", "--prefix-cache", "prefix"]
        );
        p.draft_n_max = Some(32);
        assert_eq!(p.nemo_depth(), 32);
        p.draft_n_max = Some(nemoexp::MAX_VERIFY_ROWS);
        assert_eq!(p.nemo_depth(), nemoexp::MAX_VERIFY_ROWS - 1);
        p.draft_n_max = Some(9);
        assert_eq!(p.nemo_depth(), 9);
        p.spec_mtp = Some(false);
        assert_eq!(p.nemo_depth(), 0);
    }

    #[test]
    fn mlx_launch_includes_both_disk_stores() {
        let dir = tempfile::tempdir().unwrap();
        model::testkit::mlx_fixture(dir.path(), "qwen2", 4, true);
        let args = ["--model".into(), dir.path().display().to_string()];
        let r = super::report_with_memory(&args, (None, None)).unwrap();
        for flag in ["--prefix-cache", "--state-cache"] {
            assert!(r["arguments"]
                .as_array()
                .unwrap()
                .windows(2)
                .any(|pair| pair[0] == flag && pair[1] == "default"));
        }
        let mut overrides = args.to_vec();
        overrides.extend([
            "--session-ram-bytes".into(),
            "8192".into(),
            "--ctx-checkpoints".into(),
            "4".into(),
        ]);
        let r = super::report_with_memory(&overrides, (None, None)).unwrap();
        assert_eq!(
            r["limits"]["allocation_budget"]["scratch_bytes"],
            (256u64 << 20) + 8192
        );
        assert!(r["arguments"]
            .as_array()
            .unwrap()
            .windows(2)
            .any(|pair| pair[0] == "--ctx-checkpoints" && pair[1] == "4"));
        *overrides.last_mut().unwrap() = "12".into();
        overrides[3] = u64::MAX.to_string();
        assert!(super::report_with_memory(&overrides, (None, None)).is_err());
    }

    #[test]
    fn profile_options_preserve_sizing_inputs_for_each_engine() {
        let args = [
            "--kv-grow",
            "--oxe-cpus",
            "0-3",
            "--mtp",
            "--prefix-cache",
            "default",
            "--session-ram-bytes",
            "1234",
            "-ub",
            "512",
            "--ctx-checkpoints",
            "2",
        ]
        .map(String::from);
        let native = super::profile_args(&args, false).unwrap();
        let parsed = super::parse(&native).unwrap();
        assert_eq!(parsed.cpus.as_deref(), Some("0-3"));
        assert_eq!(parsed.spec_mtp, Some(true));
        assert_eq!(parsed.session_ram, Some(1234));
        assert_eq!(parsed.ubatch, Some(512));
        assert_eq!(
            super::profile_args(&args, true).unwrap(),
            [
                "--oxe-cpus",
                "0-3",
                "--spec-type",
                "draft-mtp",
                "--session-ram-bytes",
                "1234",
                "-ub",
                "512",
                "--ctx-checkpoints",
                "2"
            ]
        );
        assert!(super::profile_args(&["--session-ram-bytes".into()], false).is_err());
    }

    #[test]
    fn session_ram_tiers() {
        assert_eq!(ram(None), 0);
        assert_eq!(ram(Some((16 << 30) - 1)), 0);
        assert_eq!(ram(Some(16 << 30)), 256 << 20);
        assert_eq!(ram(Some((24 << 30) - 1)), 256 << 20);
        assert_eq!(ram(Some(24 << 30)), 512 << 20);
        assert_eq!(ram(Some(64 << 30)), 512 << 20);
    }

    #[test]
    fn bare_registration_fits_available_memory_and_leaves_cpu_placement_to_server() {
        let path = std::env::temp_dir().join(format!("oxe-context-{}.gguf", std::process::id()));
        // Above 128K, auto attention sizes scratch with an ARM-only kernel.
        // The stub build can still exercise the long-context reserve at 128K.
        let trained = if cfg!(target_arch = "aarch64") {
            524288
        } else {
            131072
        };
        model::testkit::mini_model_ctx(&path, false, trained);
        let mut args = vec![
            "--model".into(),
            path.display().to_string(),
            "--json".into(),
        ];
        let memory = (None, Some(2 << 30));
        let r = super::report_with_memory(&args, memory).unwrap();
        let (decode, prefill) = server::cpu_pools::default_oxe_cpu_pools();
        assert_eq!(r["launch"]["decode_threads"], decode.len());
        assert_eq!(
            r["launch"]["prefill_threads"],
            prefill.as_ref().map_or(decode.len(), Vec::len)
        );
        assert_eq!(r["launch"]["context"], 65536);
        assert_eq!(r["launch"]["context_source"], "available memory");
        assert!(!r["arguments"]
            .as_array()
            .unwrap()
            .iter()
            .any(|a| a == "--oxe-cpus"));
        assert_eq!(
            super::report_with_memory(&args, (None, Some(32 << 30))).unwrap()["launch"]["context"],
            trained
        );
        args.extend(["--ctx".into(), trained.to_string()]);
        assert_eq!(
            super::report_with_memory(&args, memory).unwrap()["launch"]["context"],
            trained
        );
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn finite_ancestor_limits_automatic_context() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let parent = root.join("slice");
        let leaf = parent.join("service");
        std::fs::create_dir_all(&leaf).unwrap();
        std::fs::write(leaf.join("memory.max"), "max").unwrap();
        std::fs::write(parent.join("memory.max"), (10u64 << 30).to_string()).unwrap();
        std::fs::write(parent.join("memory.current"), (8u64 << 30).to_string()).unwrap();
        let free = server::cache::cgroup_headroom(32 << 30, "0::/slice/service\n", root);
        assert_eq!(free, Some(2 << 30));
        let path = root.join("target.gguf");
        model::testkit::mini_model_ctx(&path, false, 131072);
        let args = ["--model".into(), path.display().to_string()];
        let r = super::report_with_memory(&args, (None, free)).unwrap();
        assert_eq!(r["launch"]["context"], 65536);
    }

    #[test]
    fn dspark_kv_changes_automatic_context_at_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.gguf");
        let draft = dir.path().join("dspark.gguf");
        model::testkit::mini_model_ctx(&target, false, 65536);
        model::testkit::mini_dspark_model(&draft);
        let args = [
            "--model".into(),
            target.display().to_string(),
            "--draft-model".into(),
            draft.display().to_string(),
        ];
        let report = |free| super::report_with_memory(&args, (None, Some(free))).unwrap();
        let r = report(u64::MAX);
        // Two layers, two KV heads, 64 FP16 elements each for K and V.
        let need = target.metadata().unwrap().len()
            + draft.metadata().unwrap().len()
            + r["engine_allocation"]["total_bytes"].as_u64().unwrap()
            + super::DEFAULT_MARGIN_BYTES
            + 2 * 2 * 64 * 4 * 65536;
        assert_eq!(report(need)["launch"]["context"], 65536);
        assert_eq!(report(need - 1)["launch"]["context"], 32768);
    }

    #[test]
    fn dflash2_charges_fixed_window_and_padded_values() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("draft.gguf");
        model::testkit::mini_dspark_model(&path);
        let mut h = gguf::Gguf::open(&path).unwrap().header;
        h.tensors[0].name = "blk.0.attn_conv_base".into();
        h.tensors[1].name = "selector_hidden.weight".into();
        h.metadata.push((
            "dflash.attention.sliding_window".into(),
            gguf::Value::U32(257),
        ));
        let bytes = 2 * 2 * 64 * 2 * (257 + 272);
        for ctx in [8192, 65536] {
            assert_eq!(model::dflash::draft_kv_bytes(&h, ctx), Some(bytes));
        }
    }

    #[test]
    fn default_cpu_list_detects_parallelism_dynamically() {
        let list = default_cpu_list();
        let expected_n = std::thread::available_parallelism()
            .map(|c| c.get())
            .unwrap_or(8)
            .clamp(1, 12);
        let expected = if expected_n <= 1 {
            "0".to_string()
        } else {
            format!("0-{}", expected_n - 1)
        };
        assert_eq!(list, expected);
    }

    #[test]
    fn qwen4_auto_keeps_companion_discovery_until_mtp_is_requested() {
        let mut args = ["--engine", "qwen4", "--oxe-npu-prefill", "auto"]
            .map(String::from)
            .to_vec();
        let auto = super::parse(&args).unwrap();
        assert_eq!(auto.draft_model, None);
        assert_eq!(auto.spec_mtp, None);
        args.extend(["--spec-type".into(), "mtp".into()]);
        let mtp = super::parse(&args).unwrap();
        assert_eq!(mtp.draft_model.as_deref(), Some("none"));
        assert_eq!(mtp.spec_mtp, Some(true));
    }

    #[test]
    fn qwen4_dflash2_budget_saves_433_mib() {
        let without = qwen4_workspace_bytes(65_536, false, true);
        let with_df2 = qwen4_workspace_bytes(65_536, true, true);
        assert_eq!(QWEN4_DFLASH2_NET_SAVINGS_BYTES, 433u64 << 20);
        assert_eq!(without - with_df2, 433u64 << 20);
    }

    #[test]
    fn qwen4_dflash2_without_mtp_only_adds_draft_memory() {
        let base = qwen4_workspace_bytes(4096, false, false);
        assert_eq!(qwen4_workspace_bytes(4096, true, false), base + (160 << 20));
    }

    #[test]
    fn npu_prefill_mode_validation() {
        for ok in [
            "auto",
            "device",
            "device:w8",
            "device:fp16",
            "emu",
            "none",
            "off",
        ] {
            assert!(validate_npu_prefill_mode(ok).is_ok(), "mode {ok}");
        }
        assert!(validate_npu_prefill_mode("bogus").is_err());
    }
}
