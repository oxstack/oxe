# Calibrated decode and Arcade

The GGUF, Qwen4, FITQ2 and Nano engines read the configuration directory’s `plan.json` once
at startup. A missing or invalid plan leaves the engine defaults in place.
The public profile supplies `core_team` (legacy `workers`) and
`gpu_cpu_split_pct`. The writer produces schema 3. The router and FITQ Adreno head also
accept schema 2 and legacy worker reports. For example, to use a measured
25% split with four expected runs, 1.5 ms saved per run and a 3 ms pack cost,
run `oxe calibrate --plan --accelerator adreno --gpu-cpu-split 25 --forecast 4 1.5 3`.
Without an explicit accelerator, Snapdragon X and positive GPU splits select
Adreno planning. Other hosts use CPU planning. The default forecast is zero
because the bandwidth sweep does not measure packing costs.

| Field | Use |
| --- | --- |
| `roof_gbps` | Positive decimal GB/s ceiling. The peak positive `samples[].read_gb_s` is the fallback for a calibration report. |
| `accelerator` | `metal`, `adreno`, `hexagon_v73` or `hexagon_v81` for prefill planning. |
| `available_ram_bytes`, `cgroup_free`, `memory_bytes` | Smallest supplied budget for planning. Live admission remains authoritative. |
| `nvme_gbps` | Positive measured storage bandwidth allows a two-bank recommendation for MoE when two active sets fit. |
| `forecast` object with `expected_reuse`, `saved_ms_per_run`, `pack_ms` (legacy top-level keys accepted) | Enable idle cache work only when projected savings exceed packing cost. Include source hashing in the cost. |

Startup uses strict defaults and the configured batch size. The reported
policy follows the most recent decode mode. Prompt prefill stays strict. CLI placement, explicit CPU lists, draft settings and backend
switches retain priority. The native loader can apply the team size,
automatic NPU prefill on device builds, and file-backed streaming on
memory-qualified MiniCPM5 loads. The GPU percentage and two-bank choice
are planning outputs. Each backend still controls its supported splits,
staging and numerical gates.

## Reading live status

`GET /status` and `GET /v1/status` report the same throughput object as `GET /health` and
also expose `throughput.silicon` fields at the top level. Arcade reads
the existing controller stream. Its Home meter estimates effective
weight bandwidth from active GGUF bytes per target pass divided by
elapsed lead-worker time. A multi-row verification counts one weight pass.
KV traffic, cache hits and device counters are outside this estimate.
A missing ceiling or an idle engine hides the meter.

The ring keeps 64 steps. The native engine samples detailed lead-worker
phase spans every 32 runs to limit timer overhead. Breakdown values are
nanoseconds. Unobserved work stays in `unexplained`. A zero for a fused
weight read or draft means no separate span was measured. Run
`cargo test --release -p oxe-core --test record_step -- --nocapture`
to measure the producer independently of engine computation.

### Runtime measurements

`oxe status`, `oxe status --watch` and the Arcade Home screen use the same
measurements. In `oxe status --json` and the control event stream, look under
`hardware.throughput.runtime`. The worker and supervisor health and status
endpoints use `throughput.runtime`. An absent measurement means the worker
has no sample or does not report that metric.

| Field | Meaning |
| --- | --- |
| `experts` | Minimum READY slots across Qwen4 layers (`resident`) out of `total` experts per layer. `all_warm` counts fully warmed layers out of `layers`. The older `expert_slots_per_layer` reports allocated capacity. |
| `moe` | `w4a8_layers` counts distinct routed layers that have completed a W4A8 wave since load. `native_cpu_layers` counts the remaining MoE layers. A covered layer can also run native or CPU work. |
| `cascade` | Per-stage verified draft tokens since worker start. Each observed stage (`sam`, `tool_sam`, `dflash2`, `mtp`) reports `accepted`, `proposed` and their ratio `rate` from 0 to 1. |
| `batch` | `active` counts sequences in the current continuous batch round and `peak` is the high-water mark. Queued requests and extra speculative rows do not increase width. |
| `ttft`, `first_tool_call` | Milliseconds from request parameter parsing to the first generated token or first parsed tool call. Streaming counts the first tool delta or final parser flush. A buffered call becomes visible when the complete response is parsed. `last_ms` is the latest sample and `ema_ms` gives each new sample 20% weight. |

The supervisor keeps the last Linux desktop reclaim across model unloads.
`hardware.desktop_reclaim` in control status (or `desktop_reclaim` on supervisor
health and status) reports `before_mib` and `after_mib` for MemAvailable,
the observed increase `freed_mib`, `elapsed_ms` and measured `oxe_swap_bytes`.
Concurrent desktop activity can change MemAvailable during the sample.

## Idle cache and Mesh

Idle packing targets the first eligible Q4_K tensor, up to 64 complete
32-row tiles of its first expert. The dedicated `oxf3` directory beside
the plan has a 64 MiB quota. The worker checks foreground admission between
64 KiB hash reads and panel operations. A running transform or filesystem
call can finish before the pause. Each panel is verified against the source
digest and CRC32, synced, published without replacing existing files and
followed by a directory sync. Startup recovery removes only owned temporary
files under the directory lock.

On the Fleet master choose **Copy Private Invite**. Share it privately.
On the other device copy the invite and choose **Join from Private Invite**.
The invite contains a reusable join key. Clear clipboard history after use.
Only explicit clicks read the clipboard. Manual pairing remains available.
The standalone engine has no membership registry. The Mesh controller
reports live peer health in `mesh_peers` on `/_cluster/status` and
`/v1/status`. Arcade uses its authenticated topology for the online count.
