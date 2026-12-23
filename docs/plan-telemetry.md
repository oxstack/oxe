# Calibrated decode and Arcade

The native GGUF server reads the configuration directory’s `plan.json` once
at startup. A missing or invalid plan leaves the engine defaults in place.
The public profile supplies `core_team` (legacy `workers`) and
`gpu_cpu_split_pct`. This checkout’s calibration writer produces schema 2.
The router also accepts the common fields in schema 3. It reads these
optional measurements when present.

| Field | Use |
| --- | --- |
| `roof_gbps` | Positive decimal GB/s ceiling. The peak positive `samples[].read_gb_s` is the fallback for a calibration report. |
| `accelerator` | `metal`, `adreno`, `hexagon_v73` or `hexagon_v81` for prefill planning. |
| `available_ram_bytes`, `cgroup_free`, `memory_bytes` | Smallest supplied budget for planning. Live admission remains authoritative. |
| `nvme_gbps` | Positive measured storage bandwidth allows a two-bank recommendation for MoE when two active sets fit. |
| `expected_reuse`, `saved_ms_per_run`, `pack_ms` | Enable idle cache work only when projected savings exceed packing cost. Include source hashing in the cost. |

The policy assumes a single strict request unless batching is explicitly
configured. CLI placement, explicit CPU lists, draft settings and backend
switches retain priority. The native loader can apply the team size,
automatic NPU prefill on device builds, and file-backed streaming on
memory-qualified MiniCPM5 loads. The GPU percentage and two-bank choice
are planning outputs. Each backend still controls its supported splits,
staging and numerical gates.

## Reading live status

`GET /v1/status` reports the same throughput object as `GET /health` and
also exposes `throughput.silicon` fields at the top level. Arcade reads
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
