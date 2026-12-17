# Environment variables of the engine workspace

The engine reads its environment once, at start (or at engine construction), unless a row says otherwise. Rows of class `experiment` are A/B switches between code paths and are candidates for removal once lab numbers pick a winner.

The [three-pass M4 Pro tier run](lab-notes/V071-MONOTONIC-FAST-TURBO.md) used `OXE_METAL=auto`, `OXE_BATCH_MAX_SEQS=1` and Qwen4 `OXE_PREWARM=1` with the speculation overrides unset. MiniCPM5 summary medians were 74.9 / 100.5 / 101.8 tok/s in strict / fast / turbo order. 5/16 rows were ordered across all three tiers.

This page is checked by `crates/gguf/tests/env_documented.rs`: every `OXE_*`, `OXF_*`, `OXI_*` and `OXN_*` name that non-test source in `crates/*/src` or a `build.rs` reads as a string literal, that the Qwen4 graph or FastRPC host reads with `getenv`, or that `install.sh` expands with braces, needs a row here, and every row (except class `test`) needs such a reader. Class `test` rows must still appear in some `.rs` file.

Classes: `option` (an owner would set it: paths, ports, key file), `tuning` (performance knob with a safe default; diagnostic switches that only add log output are listed here too), `experiment` (A/B switch between code paths), `test` (only tests, benches or fixtures read it), `build` (read or set by `build.rs`). "Read in" paths are relative to `crates/`. Most server rows are also set by a command line flag of the same meaning: the flag writes the variable before the engine starts, so a flag wins over an inherited variable.

`server/src/startup_check.rs` validates the form of most `OXE_*` values at start and refuses a malformed one.

## OXE Arcade (macOS)

`OXE_ARCADE_UPDATE_READY_FILE` is an internal, one-launch path in the updater’s private staging directory. The replacement creates it on its first window frame with its version and process ID. Leave it unset during normal use.

## Server (`oxe-server`)

On macOS, `oxe serve` and `oxe-server` default `OMP_NUM_THREADS` to the performance-core
count capped at eight. Darwin controls thread placement. Both launch paths set
`KMP_BLOCKTIME=0` only when neither `KMP_BLOCKTIME` nor `OMP_WAIT_POLICY` is set.
The supervisor passes through explicit `OMP_NUM_THREADS`, `KMP_BLOCKTIME`,
`OMP_WAIT_POLICY` and `OXE_METAL` overrides.

| Name | Read in | Values and default | What it does | Class |
|---|---|---|---|---|
| `OXE_WITH_MODEL` | install.sh | unset (engine only), `auto`, `qwen4`, `minicpm5` or `nanbeige` | Download and register a target and companion. `--with-model` takes priority. | option |
| `OXE_MODEL_DIR` | install.sh, oxe pull | directory | Legacy fallback when `OXE_MODELS_DIR` is unset. | option |
| `OXE_MODELS_DIR` | install.sh, oxe pull, oxe run | directory, default `${XDG_DATA_HOME:-$HOME/.local/share}/oxe/models` | Store each model in its own subdirectory. CLI `--dir` and installer `--model-dir` take priority. | option |
| `OXE_CHANNEL` | install.sh | `stable` (default) or `dev` | Install and save this channel for the prefix. The installer's `--channel` takes priority. | option |
| `OXE_UPDATE_CHANNEL` | oxe-cli/src/update_cmd.rs, oxe-gpui/src/updater.rs | `stable` or `dev`, defaults to the saved channel or `stable` | Override the channel for this invocation only. `--channel` or a pinned `--version` takes priority. | option |
| `OXE_UPDATE_BASE_URL` | oxe-cli/src/update_cmd.rs | Trusted HTTPS release root or loopback HTTP, default GitHub Releases | Override the update source. `--base-url` takes priority. | option |
| `OXE_FISH_Q4` | audio-realtime/src/fish.rs | `1` enables, default off | Set on [`oxe serve`](SERVE.md#audio-preview-in-v071) before opening an S2-Pro model. Experimental mixed Q4 Fish speech requires ARM64 dotprod and I8MM. Uses reduced residual depth, INT8 DAC and overlap on spare cores. Changes speech. | experiment |
| `OXE_NPU_CAL_DYN` | qwen4exp/csrc/flash_graph.cpp | `1` enables, default off | Adjust the projection split toward HMX when CPU work consistently outlasts accelerator execution. | experiment |
| `OXE_PREFILL_EX_RUN` | qwen4exp/csrc/flash_graph.cpp | `0` disables, default on | Use the graph executor for eligible long prefill passes. | tuning |
| `OXE_PREFILL_SCHED_INV` | qwen4exp/csrc/flash_graph.cpp | `0` disables, default on | Overlap expert preparation with attention projections in asynchronous MoE prefill. | tuning |
| `OXE_QSA_VERIFY_UNION` | qwen4exp/csrc/flash_graph.cpp | `0`, `false`, `off`, `no` disable, default on | Share the selected attention blocks across eligible QSA verification lanes. | tuning |
| `OXE_VK_QSA_ASYNC` | qwen4exp/csrc/flash_graph.cpp | `0` disables, default on | Allow asynchronous Vulkan QSA when the backend provides submit and wait callbacks. | tuning |
| `OXE_PLANE_V2` | kernels-sys, qwen4exp, server | `1` enables, default off | Qwen4 multi-lane plane scan with exact greedy child probes and shared thresholds for unadjusted DFlash2 sampled top-k 8, 16, 32 or 64. Native stochastic MTP, retained logits and other samplers remain exhaustive. Explicit `OXE_REJECT_WITNESS=off` disables the probes. | experiment |
| `OXE_SINGLETON_GEMV` | qwen4exp/src/qwen4_experts.rs | `1` enables, default off | Resident verify batches of 2 through 25 use direct single-expert dispatch, shared 2–4 lane projection and tiled projection above four lanes. | experiment |
| `OXE_GDN_WIDE` | qwen4exp/csrc/flash_graph.cpp | `1` enables, default off | Extend the deferred GDN transition journal from 16 to 25 slots for long accepted paths when delta replay is enabled. | experiment |
| `OXE_GDN_WY_CHUNK` | qwen4exp/csrc/flash_graph.cpp | `32` or `64` (default) | Cap NEON WY prefill chunks at 32 or allow 64 with the existing safety fallback. **Lab only** for 32. A live 4,096-token fixture changed the winning token. The 32-token cap uses a separate state identity and fails strict parity with the default. | experiment |
| `OXE_GDN_PAIRED_GRAM` | qwen4exp/csrc/flash_graph.cpp | `1` enables, default off | Share key loads between both NEON WY Gram products on complete four-row groups. Preserves FP32 FMA order. | experiment |
| `OXE_NPU_RESIDENT_MOE` | model/src/npu_prefill.rs | `1` enables, default off | Stage pairs of DualPipe MoE banks or both parts of split MoE waves together for a single full-pass submission when supported. Trades CPU packing overlap for fewer submissions. | experiment |
| `OXE_QWEN4_PROFILE` | server/src/qwen4_engine.rs | `1` enables, default off | Diagnostic per-node timings in milliseconds for multi-token prefill. Adds dispatch overhead and disables persistent state reuse. Verification retains its normal executor. | tuning |
| `OXE_SPIRV_RESIDENT` | server/src/oxe_engine.rs | `1` enables, default off | Linux arm64 server with the `resident` feature. Allocate coherent Vulkan KV at startup for experimental cold `:turbo` prompts of 128–2560 tokens on Nanbeige KV8 or MiniCPM5 F16. Requires a context divisible by 64 up to 8192 and enough unified memory for a separate GPU weight set. MiniCPM5 stages six expert layers once each across all chunks above 512 tokens. It requires DMA-BUF export, releases GPU weights before decode and reloads them on the next cold GPU prompt. Attached engines use a separate `spirv-v5` state identity. Incompatible layouts or insufficient memory fail startup. CPU prefill stays active on `:strict` and `:fast`. | experiment |
| `OXE_VERIFY_PANELS` | model/src/engine.rs, qwen4exp/csrc/flash_graph.cpp | `1` enables, default off | Test compact expert panel dispatch on oxe and omit terminal side-branch GDN state stores on Qwen4. | experiment |
| `OXE_EV_DEPTH` | server/src/ev_depth.rs | `1` enables, default off | Request-local cost and conditional survival estimates for strict greedy neural speculation without a depth override or tune table. | experiment |
| `OXE_API_KEY_FILE` | supervisor/src/client_auth.rs (oxe serve and oxe-server) | path; unset or empty: none | API key file used when `--api-key-file` is not given | option |
| `OXE_API_KEY` | supervisor/src/native.rs, supervisor/src/configured.rs, oxe-cli/src/serve_cmd.rs | never read as a value | names starting with `OXE_API_KEY` are refused in a model's environment and never inherited by the engine child; `oxe serve` passes its own `OXE_API_KEY_FILE` | option |
| `OXE_SERVE_FAKE_MEMORY` | oxe-cli/src/serve_cmd.rs | `1` enables; unset: off | test-only: `oxe serve` skips host memory sampling so the serve tests run without a cgroup. Never set it in a real service | experiment |
| `OXE_METAL_RESIDENT` | metal/src/lib.rs | `1` (default), `0` | Strict macOS arm64 cold prompt graph for MiniCPM5 Q4_K_M (F16 KV) and Nanbeige 4.3 Q6_K (KV8) with `OXE_METAL=auto` and context up to 32768. MiniCPM5 accepts 128–4096 rows and Nanbeige accepts 32–4096. For Nanbeige segments shorter than 512 rows, the server can finish up to four rows beyond a full 64-row tile on CPU. The strict MiniCPM5 controller backs off after one low-yield probe for 64, 96 or 128 steps. Standard short Nanbeige greedy verification uses up to six lanes below position 512. Uses FP32 accumulation. Greedy speculation is checked against the same backend. Rounding may differ from CPU. Eligible cold prompts retain requested prefix anchors. Both disk stores key the resident policy separately by version, architecture, KV type, profiling mode and ubatch. CPU continuations and fallback stay within the resident policy namespace. Falls back to the configured prefill path on unsupported requests or submission errors. Set `OXE_METAL_RESIDENT=0` to disable all resident graphs and the MiniCPM5 draft cooldown tuning. | tuning |
| `OXE_METAL_RESIDENT_PROFILE` | metal/src/profile.h | `0` (default), `1` | Split MiniCPM5 and Nanbeige dispatches into synchronous command buffers, disable CPU overlap and log aggregate GPU milliseconds per kernel. Qwen4 reports GPU time for the whole chain or individual submissions on the hybrid path. Diagnostic runs perturb latency and are excluded from throughput measurements. | experiment |
| `OXE_METAL_QWEN_PREFILL` | qwen4exp/build.rs | `1` (default), `0` | Strict macOS arm64 Qwen4-35B resident prefill. Disabled by `OXE_METAL=off` or `OXE_METAL_RESIDENT=0`. For cold prompts of 128–6144 rows with all experts warm, compact Q8 KV and sufficient unified memory, submit all 40 layers together after CPU embedding lookup. Mixed Q2_0, Q2_K and Q3_K layers use the resident expert panels and keep the recurrent output gate on Metal. The prompt graph returns its residual to the host for the final head. Resident Metal steps or the CPU fallback consume the resulting KV and recurrent state. A full 512-row initial DFlash2 draft tail is projected during ordinary cold prefill. Partial continuations and unsupported layouts can still use individual Metal projections, WY recurrence, sparse attention and grouped experts. Uses a separate disk identity. Overrides shadow audits for dispatched layers. Set `OXE_METAL_QWEN_PREFILL=0` for CPU prefill with the default projection policy. | tuning |
| `OXE_METAL_STEP_PROFILE` | qwen4exp/csrc/chain.inc, server/src/qwen4_engine.rs | `0` (default), `1` | Log per-pass GPU intervals, distinct experts summed over layers, history and state imports, cache setup, remaining encoding, submission, wake, host gather and native draft times in ms. Diagnostic encoder splits perturb throughput. Intervals can overlap. A positive pass_sum_less_gpu means the pass durations sum to more than the GPU interval. The signed buffer_gap measures the second GPU start minus the first GPU end, or zero for a single submission. Requires Metal steps. | experiment |
| `OXE_METAL_QWEN_STEP` | qwen4exp/csrc/chain.inc, qwen4exp/src/ple_io.rs, server/src/qwen4_engine.rs | `1` (default on Apple Silicon macOS), `0` | Strict Qwen4-35B resident Metal decode and linear or tree verification. Set `0` before startup to use CPU steps while retaining eligible Metal prefill. Requires the Qwen4 resident prompt policy, Metal auto, unified memory with a recommended working set of at least 28 GiB, fully resident compatible experts, compact Q8 KV and context up to 65,536. Admission checks tensor types and sidecar layouts, including raw Q2_0 and Q2_K, interleaved Q3_K, Q4_K and Q5_K, and IQ4_XS gate/up in LUT4 format. GSQ-RCO Q3_K_XXS uses a Q5_K head. Unsupported configurations and unavailable pipelines use CPU steps. Failures after submission abort the step to protect KV. Step policy has a separate cache identity. Uses a context-local queue and bounded host PLE gather, with parallel reads from eight missing pages when the device policy is enabled. | tuning |
| `OXE_METAL_QWEN_PLE` | qwen4exp/csrc/step_encoder.inc | `0` (default), `1` | With Metal Qwen4 steps, allow the shared IQ4_NL GPU PLE view for diagnostics. The default bounded host gather uses ggml row conversion, including for the catalog BF16 table. Binding the 10.73 GiB table on UD-Q4_K_S can stall the first request for seconds. Requires unified memory and device working set for the full table plus 24.0625 GiB. Falls back to host gather if unavailable. | experiment |
| `OXE_METAL_QWEN_WINDOW` | qwen4exp/src/qwen4_experts.rs | `0` (default), `1` | Experimental macOS arm64 Qwen4 Metal routed experts for 1–25 rows with fully resident weights. Uses a synchronous submission per layer and is slower than CPU decode on M4 Pro. Also enables paired prefill projections and skips inactive prefill SwiGLU slots. Requires Qwen4 Metal prefill enabled. Set before startup. | experiment |
| `OXE_METAL_GROUPED_AUDIT` | qwen4exp/src/qwen4_experts.rs | `0` (default), `1` | Compare fully resident Qwen4 routed experts against Metal on macOS arm64 for 1–25 or 128–6144 rows when CPU dispatch runs. Reports GPU time and cosine before router weighting. CPU outputs remain authoritative. Exclude from timing runs. | experiment |
| `OXE_METAL_WY_AUDIT` | qwen4exp/csrc/flash_graph.cpp | `0` (default), `1` | Shadow Qwen4 GDN prefill on macOS arm64 for 128–6144 rows. Compare all heads of the serial CPU recurrence against Metal output and state. CPU remains authoritative. Exclude from timing runs. | experiment |
| `OXE_METAL_PREFILL` | kernels-sys/src/metal.rs | `0` (default), `1` | Experimental macOS arm64 prompt projection offload with `OXE_METAL=auto`. Uses integer codes and FP32 SIMD-group accumulation for aligned Q4_K, Q6_K and Q8_0 panels. CPU handles unsupported shapes and failed submissions. Leaves speculative decoding and verification unchanged. Independent of the resident prompt experiment. | option |
| `OXE_SME2_ROUTERS` | kernels-sys/src/ordered.rs | `1` enables, default off | On supported macOS arm64 hosts with 512-bit streaming vectors, prepack FP32 router panels for MiniCPM5 and Qwen4 decode and verification (up to 25 Qwen4 lanes in groups of 16). Up to 64 MiB per MiniCPM5 model or 80 MiB per Qwen4-35B model. Disabled by `OXE_METAL=off`. | experiment |
| `OXE_SILICON_ROUTER` | qwen4exp/src/silicon_router.rs | `off` (default), `auto`, `strict` | Adapt PLE cache probes on supported Arm hosts. Time and select ordered FP32 projections on an already enabled Apple SME2 router. Both modes preserve arithmetic. Strict disables concurrent background prefill in the planner. [Scope and calibration](lab-notes/V090-HYPERION-SILICON-ROUTER.md) | experiment |
| `OXE_METAL` | model/src/mlx/metal.rs, oxe-cli/src/serve_cmd.rs, kernels-sys/src/metal.rs, int8-gemm/src/apple.rs, gpu/src/image_metal.rs | `auto` (default), `off`, `on`, `sme` | macOS arm64 only. For native MLX affine text models, `on` opts into [resident FP32 Metal](lab-notes/V080-MLX-METAL-M4-PRO.md) for compatible dense 4/8-bit decoders. MLX `auto` and `off` keep the CPU path. Auto uses SME2 for eligible wide F32 prefill and int8 DiT tiles, ARM64 elsewhere. Off selects ARM64 CPU reference. On additionally tries Metal projection panels, eligible NHWC VAE convolutions and accelerated Ideogram float projections at existing image GPU dispatch points. On also tries paired Q4_K/Q6_K routed gate/up panels on eligible MiniCPM5 and Qwen4 paths. Experimental CPU-only `sme` tries SMOPA for eligible GGUF prefill panels and uses one streaming worker for wide Ideogram int8 projections. Unsupported shapes use CPU fallback. The [standalone FP16 graph](lab-notes/MOONSHOT-MTPLX-SLAYER-P2.md) is excluded from server dispatch because its logits differ. | option |
| `OXE_WEIGHTS` | server/src/oxe_engine.rs | `file` (default) or `anon` | weight backing: file-backed cache mapping, or a THP-advised anonymous arena (`--oxe-weights`) | option |
| `OXE_MLOCK` | server/src/oxe_engine.rs | any value (even `0`) enables; unset: off | lock the weights in RAM, or fail to start (`--mlock`) | option |
| `OXE_STATE_BUDGET_SCOPE` | server/src/state_store.rs | `own` = per-store budget; anything else or unset: global | scope of the state cache byte budget (`--state-budget-scope`) | option |
| `OXE_DEFAULT_MAX_TOKENS` | server/src/service.rs | integer; `0` = unlimited (-1); unset, unparsable or negative: n_ctx/4 clamped to 1..16384 | max_tokens used when a request gives none (`--default-max-tokens`) | option |
| `OXE_SSE_KEEPALIVE_SECS` | server/src/service.rs | seconds as float, `0` = off; unset or unparsable: 15 | SSE comment interval while a request waits in the queue or prefills (`--sse-keepalive`) | option |
| `OXE_STREAM_STALL_SECS` | server/src/service.rs | positive seconds as float; unset or invalid: 30 | stream stall timeout (`--stream-stall-timeout`) | option |
| `OXE_FAIR_QUANTUM_MS` | server/src/fair.rs | 0..=600000 ms, default 250 | Minimum decode turn for concurrent chats. Zero selects single-stream FIFO. Both `oxe serve` and `oxe-server` accept `--fair-quantum-ms` to override it. See [Scheduling](SERVE.md#scheduling). | option |
| `OXE_COHORT_KV` | model/src/engine/cohort.rs | `auto` (default), `1` force eligible, `0` off | Auto on X1P42100, eight workers, MiniCPM5-15B, B=2/4/8 single-token lanes, 512–2048 shared positions, up to 128 private tokens. Share dense F16 KV reads across up to 16 active slots per forced sweep from the same surviving COW image, through 32768 positions. Fused, legacy and quantized attention retain their normal paths. | tuning |
| `OXE_EXACT_DELTA` | model/src/engine.rs | `1` enables, default off | Try exact packed Q4_K integer reuse across 2–8 verify lanes, width up to 8192, at most one changed Q8_K code per 256 per child versus lane zero. Dense groups fall back to wide GEMV. | tuning |
| `OXE_HTTP_BATCH` | server/src/batch.rs, server/src/oxe_engine.rs | `auto` (default), `on`, `off` | Strict HTTP batching. With no explicit fair quantum, use `on` to select native batching on supported engines instead of default fair turns. On requests up to 32 slots including recurrent models. A numeric `OXE_BATCH_MAX_SEQS` above one also selects native batching in auto mode when no quantum is set. The cap still applies. Off disables batching. Shared KV requires the same authenticated key and explicit WorkspaceSam session, or the same workspace (including the default) on a keyless loopback listener. | tuning |
| `OXE_HTTP_BATCH_US` | server/src/batch.rs | 0 (default) to 250 microseconds | At prefill or decode boundaries, allow more peers until the oldest queued follower reaches this age. No wait for a lone request. | tuning |
| `OXE_BATCH_MAX_SEQS` | server/src/batch.rs, server/src/oxe_engine.rs | `auto` (default, up to 4), `off`/`1` (disabled), or `2`..=`32` | Maximum active strict HTTP sequences. Physical and cgroup headroom bound effective admission. Excess requests wait in FIFO order. Each round packs sweeps of at most 128 rows, grouping slots by shared prefix and recent expert overlap. B=1 retains the single-slot path. | tuning |
| `OXE_EXACT_MEMO` | server/src/service.rs, server/src/memo.rs | `off` (default), `on` | Per-server RAM LRU for strict, temperature-zero non-streaming completion and chat generations. Matches the HTTP path, query, headers (including authorization), raw body, seed and rendered prompt tokens. Skips ephemeral, cache-disabled, snapshot, prefill-only, schema and logprob requests. Up to 64 entries of 64 KiB payload each. Hits report `timings.resume_src=memo` and do not advance live KV. | tuning |
| `OXE_BATCH_PROFILE` | server/src/oxe_engine.rs | `1` enables, default off | Log peak slots and packed rows, summed target worker work ticks in PhaseKind::ALL order, wait ticks and cumulative HMX verify calls on batch drain. | tuning |
| `OXE_BATCH_NPU` | model/src/engine.rs | `auto` (default), `on`, `off` | On admits greedy fast and turbo requests to HTTP batches and tries resident HMX projections from 32 packed rows with NPU prefill enabled. Approximate arithmetic requires all slots to be relaxed. Strict and mixed batches always verify on CPU. Auto and off keep packed verify on CPU pending a measured crossover. | experiment |
| `OXE_BATCH_CPU_QKV` | model/src/npu_prefill.rs | `1` enables, default `0` | Keep Nanbeige QKV on CPU in relaxed multi-slot HMX verification. Requires `OXE_BATCH_NPU=on` and resident NPU weights. Other projections remain approximate. | experiment |
| `OXE_NPU_VERIFY_TILES` | model/src/npu_prefill.rs | `1` enables, default `0` | Pack independent AArch64 activation rows and read checked HMX outputs in groups of 32 during verification. Partial groups retain row transfers. Does not enable HMX or change strict batch admission. | experiment |
| `OXE_BATCH_SPEC` | server/src/batch.rs | `auto` (default), `on`, `off` | Pack strict greedy, non-recurrent HTTP batches into at most 128 rows per sweep. Auto tries per-slot SAM first and limits MoE DSpark to three drafts per slot at B=2. On permits eligible DSpark at all widths. Off verifies anchors only. Single-request decoding is unchanged. | tuning |
| `OXE_COW_PREFIX_POOL_MB` | server/src/cow_pool.rs | MiB per engine, default 256 (512 with at least 28 GiB host RAM), 0 disables retention | Linux continuous batching, without disk stores, ledger or auxiliary drafter. Requires the same scope as HTTP batch forks, strict mode, prompt caching and at least 512 tokens. Ephemeral requests never participate. Retains sealed private views of complete prompts and selected aligned prefixes (first user, last message, last quiet call, powers of two and cohort splits). LRU of at most 64 images includes page padding and logits, with 512 MiB host and ancestor cgroup v2 headroom. `resume_src=cow` reports reused tokens in `cache_n`. Views replenish by copying the sealed rows when idle or, under sustained load, on the last spare view. No shared tokens are evaluated during replenishment. | tuning |
| `OXE_ECHO` | server/src/echo.rs | `0`, `off`, `false`, `no` disable; anything else enables; unset: on | cache-perfect echo of the exact generated token ids (`--echo`) | option |
| `OXE_ECHO_MAX_TOKENS` | server/src/echo.rs | integer; unset or unparsable: 4194304 | echo store size limit in tokens (`--echo-max-tokens`) | option |
| `OXE_ECHO_TTL_SECS` | server/src/echo.rs | seconds; unset or unparsable: 604800 (7 days) | echo record lifetime (`--echo-ttl-secs`) | option |
| `OXE_ECHO_COMPACT_BYTES` | server/src/echo.rs | bytes; unset or unparsable: 4194304 | compaction threshold of the echo store (`--echo-compact-bytes`) | option |
| `OXE_FLASH_PF_PROTECT_HOT` | server/src/flash_engine.rs | `1` enables (after trim); unset or other: off | Flash engine: hot-resident protection in batched prefill ops (`--flash-pf-protect-hot`) | experiment |
| `OXE_MTP_GUARD` | server/src/mtp_guard.rs | `off`, `0`, `RATIO` or `RATIO:WINDOW:COOLDOWN`; defaults 256 and 512; unset: no guard; read at each call | turns speculative drafting off while the acceptance ratio is below RATIO (`--mtp-guard`) | tuning |
| `OXE_MTP_FROM` | server/src/oxe_engine.rs | path to a GGUF; unset: sidecar head or the model itself | load the MTP block from another GGUF of the same shape | experiment |
| `OXE_MTP_DRAFT_VOCAB` | server/src/oxe_engine.rs | path to a ranking file; unset: the sidecar's stored vocabulary | restricted-vocabulary draft head from this ranking | experiment |
| `OXE_MTP_DRAFT_K` | server/src/oxe_engine.rs | integer; unset or unparsable: none | row count passed with `OXE_MTP_DRAFT_VOCAB` to the draft-vocabulary loader | experiment |
| `OXE_IDLE_SPIN_US` | server/src/oxe_engine.rs | microseconds; unset or unparsable: 200 | how long idle decode workers spin before sleeping | tuning |
| `OXE_SMALL_PREFILL` | server/src/oxe_engine.rs | integer N; unset or unparsable: 63 on Apple Silicon, 0 elsewhere | prompt segments of at most N tokens run on the decode team instead of the prefill team | tuning |
| `OXE_PREFILL_QUIET` | server/src/oxe_engine.rs | `1` enables; unset or other: off | silences the prefill progress output | tuning |
| `OXE_LOOKUP_LANES` | server/src/service.rs | integer; unset or unparsable: off | a value above 1 makes `/props.speculative` report `lookup` when no MTP depth is active | tuning |
| `OXE_SERVER_LEGACY` | server/src/generate.rs | any value enables; unset: off | A/B diagnostic: the pre-fast-path decode loop with a full re-parse of the reply | experiment |
| `OXE_JSON_FF` | server/src/json_ff.rs | `0`, `off`, `false`, `no` disable batching (step-by-step masked constrained decode); `1`, `on`, `true`, or unset: on | deterministic JSON Schema structural fast-forward batching (`prefill` without per-token `lm_head`) for `response_format: { type: "json_schema" }` | experiment |
| `OXE_TIMING_DIAG` | server/src/generate.rs | any value enables; unset: off | per-request timing split on stderr | tuning |
| `OXE_TIMING_DIAG_WARMUP` | server/src/generate.rs | integer; unset or unparsable: 16 | warm-up requests skipped by `OXE_TIMING_DIAG` | tuning |
| `OXE_MODEL_SHA256` | server/src/prefix_store.rs, model/src/weights.rs | 64 hex digits; unset: computed with `sha256sum` and cached | model identity for the state and prefix caches; a malformed value is an error in `weights.rs` and ignored by `prefix_store.rs` | option |
| `OXE_OXE2_SIDECAR` | model/src/weights.rs | auto (default), on, off | use a verified sibling dense v2 image, require it, or disable streaming | option |

## Model engine (`oxe` path: `model`, `server`, `oxe-cli`)

Switches that select an arithmetic path are part of the state cache identity (`state_store.rs` `ARITH_KNOBS`, `OxeEngine::arith_id`). `OXE_ATTN_OUT` is deliberately outside it (bit-identical kernels).

| Name | Read in | Values and default | What it does | Class |
|---|---|---|---|---|
| `OXE_PLANE_HEAD` | kernels-sys/src/lib.rs | auto, `off`, `0` or `false` disables | Exact Q6_K top-two CPU head for Qwen4-35B and MiniCPM5-15B on Linux AArch64. Multi-lane verification prefers the wide GEMV when available. Model load prepares the head (asynchronously for Qwen4, with packed GEMV until ready) using a reclaimable unnamed file under HOME (398 or 210 MiB respectively, removed on model close). Falls back to exhaustive GEMV for full logits, unsupported FP modes or unavailable storage. `OXE_ASM_KERNELS=off` builds the C++ path. | tuning |
| `OXE_KV_TYPE` | model/src/engine/kv8.rs | `f16` (default except Nanbeige), `k8`, `v8`, `kv8` / `q8_0` (Nanbeige default), `k8v4` / `q4_0` (lossy Q8 keys + Q4 values). Explicit `--oxe-kv-quant` overrides it | KV cache element type; a bad value is an error | experiment |
| `OXE_KV_VPAD` | model/src/engine.rs | integer, at most 4096; unset or unparsable: 32 | padding of V^T rows off the n_ctx stride | experiment |
| `OXE_KV_V_THP` | model/src/engine.rs | `0` off; anything else or unset: on | transparent huge page advice on the V cache; no layout or result change | tuning |
| `OXE_KV8_FUSED` | model/src/engine/kv8.rs | `0` = off; anything else or unset: on | int8 KV: fused reads, or the first-version dequantise-to-scratch path | experiment |
| `OXE_KV8_PV` | model/src/engine/kv8.rs | `fast` (default), `ref`, `i16`, `i8`; unknown: `fast` with a warning | kernel of the fused V . p for int8 V; `i16` and `i8` are lossy | experiment |
| `OXE_KV8_PV_MODE` | model/src/engine/fattn.rs | `fast`, `i16` (default in `:fast`/`:turbo`), `i8`; unset/unknown: `i16` in `:fast`/`:turbo`, always `fast` in `:strict` | overrides sink/tail-pinned `i8mm` USMMLA Q8_0 PV mode for `:fast`/`:turbo` decode/verify (`:strict` always stays lossless `fast`) | experiment |
| `OXE_DUO_ATTN` | model/src/engine/long_ctx.rs | `off`/`0` (default), `bits:<0/1>`, `hex:<hex>`, `ratio:<0..1>`, or `sink=<N>,local=<M>,<bits\|hex\|ratio>=<...>` | per-`(layer, kv_head)` DuoAttention Retrieval vs Streaming (`O(1)` sink + local ring) head mask; active ONLY in `:fast`/`:turbo` (`:strict` always keeps 100% full retrieval) | experiment |
| `OXE_ATTN` | model/src/engine.rs | `fused` enables fused decode attention; `legacy` selects the per-head path; unset: tiled | decode attention path | experiment |
| `OXE_ATTN_OUT` | model/src/engine.rs | `legacy` (default), `pb`, `pb<N>` (N multiple of 32 in 32..=4096); unparsable: `legacy` with a warning | V^T . p kernel of the tiled decode and verify attention (`--attn-out`) | experiment |
| `OXE_ATTN_TILED_MIN_KV` | model/src/engine.rs | integer, default 4096 (1024 for MiniCPM5 GQA-16 on supported Apple SME2 when enabled) | decode cutoff (padded n_kv) from which the tiled attention is used | experiment |
| `OXE_ATTN_FUSED_MIN_KV` | model/src/engine.rs | integer; unset or unparsable: 4096 | multi-lane cutoff of the fused attention | experiment |
| `OXE_ATTN_FUSED_1LANE_MIN_KV` | model/src/engine.rs | integer; unset or unparsable: 16384 | single-lane cutoff of the fused attention | experiment |
| `OXE_ATTN_FUSED_CH` | model/src/engine/fattn.rs | integer, clamped to 128..=4096 and rounded down to a multiple of 32; default 256 | positions per fused attention work item | experiment |
| `OXE_ATTN_STATS` | model/src/engine.rs | any value enables; unset: off | counts 32-position probability blocks of the tiled decode attention | tuning |
| `OXE_DEC_ATTN_PAD` | model/src/engine.rs | `0` = off; anything else or unset: on | column padding of the decode attention scratch | experiment |
| `OXE_DEC_FUSED_DN` | model/src/engine.rs | `0` = off; anything else or unset: on | fused 4-row delta-net step in decode and verify | experiment |
| `OXE_VL` | model/src/engine.rs | decimal bit mask; unset or unparsable: 0 | verify-lane GEMV variants (bits in `engine.rs`, `VL_*`) | experiment |
| `OXE_PF_TILES` | model/src/engine/prefill.rs | decimal bit mask; unset or unparsable: 1021 | kernel mask of the MoE prefill; `0` = reference kernels | experiment |
| `OXE_PF_GROUP` | model/src/engine/prefill.rs | 0..=16; `0`, unset or unparsable: by size | llama.cpp ubatches run through each layer together | experiment |
| `OXE_PF_GROUP_T1` | model/src/engine/prefill.rs | integer; unset or unparsable: 100 | by-size grouping: from this many new tokens group 2 (`--pf-group-t1`) | experiment |
| `OXE_PF_GROUP_T2` | model/src/engine/prefill.rs | integer; unset or unparsable: 0 (never) | by-size grouping: from this many new tokens group 4 (`--pf-group-t2`) | experiment |
| `OXE_PF_GROUP_UNALIGNED` | model/src/engine/prefill.rs | `0` = off; any other value on; unset: off | group prefill calls that start off a multiple of 256 too | experiment |
| `OXE_PF_MMID_MIN` | model/src/engine/prefill.rs | integer; unset or unparsable: 0 (built-in rule) | forces the pair tiles for every expert with at least this many rows | experiment |
| `OXE_PF_ATTN_PB` | model/src/engine/prefill.rs | integer, rounded down to a multiple of 32, at least 32; default 512 | positions per block of the position-blocked prefill attention | experiment |
| `OXE_PF_ATTN` | model/src/engine/pfattn.rs | `auto` (default), `tiled`, `fa2`, `fa2x`, `pfg`; unparsable: `auto` with a warning (`--pf-attn`) | prefill attention kernel | experiment |
| `OXE_PF_ATTN_AUTO_MIN_KV` | model/src/engine/pfattn.rs | positions or `legacy`; empty or `default`: engine constant `PFA_AUTO_MIN_KV` (`--pf-attn-auto-min-kv`) | cutoff from which `auto` leaves the tiled kernel | experiment |
| `OXE_PF_ATTN_AUTO_KERNEL` | model/src/engine/pfattn.rs | `fa2` (default), `fa2x`, `pfg` (`--pf-attn-auto-kernel`) | kernel `auto` runs beyond its cutoff | experiment |
| `OXE_PF_ATTN_THREADS` | model/src/engine/pfattn.rs | integer; unset, unparsable or 0: all prefill threads | prefill threads that take attention work units; same bits at any value | tuning |
| `OXE_PF_FA2X_FOLD` | model/src/engine/pfattn.rs | 8, 16 or 32; default 8 | f16 chain length of the fa2x kernel; read once, an invalid pair keeps the defaults | experiment |
| `OXE_PF_FA2X_CH` | model/src/engine/pfattn.rs | multiple of 32 up to 512; default 128 | chunk positions of the fa2x kernel; read once | experiment |
| `OXE_PF_PFG_FOLD` | model/src/engine/pfattn.rs | `16`, `32`, `16:16`, `16:32`, `32:16`, `32:32`; default 16:32 (`--pf-pfg-fold`) | pfg kernel f16 chain lengths (QK:PV); read once | experiment |
| `OXE_PF_PFG_CH` | model/src/engine/pfattn.rs | 32..=256, multiple of 32; default 128 (`--pf-pfg-ch`) | pfg kernel chunk; read once | experiment |
| `OXE_PF_PFG_TB` | model/src/engine/pfattn.rs | 8, 16 or 32; default 16 (`--pf-pfg-tb`) | pfg kernel unit size; read once | experiment |
| `OXE_PF_PFG_MK` | model/src/engine/pfattn.rs | `ld1r` (default) or `elem` (`--pf-pfg-mk`) | pfg micro-kernel form; read once | experiment |
| `OXE_MTP_TRACE` | model/src/mtp.rs | any value enables; unset: off; read once | one stderr line per speculative step | tuning |
| `OXE_MTP_LOG` | model/src/mtp.rs | any value enables; unset: off | one stderr line per MTP prefill seeding | tuning |
| `OXE_CLUSTER_GATE_URL` | oxe-cli/src/cluster_iroh.rs | https://gate.oxstack.eu | HTTPS enrollment base URL. Loopback IPs also accept HTTP for local mocks | option |
| `OXE_CLUSTER_IROH_KEY` | oxe-cli/src/cluster_iroh.rs | XDG config directory under oxe/iroh.key | Private Ed25519 key path, overridden by --iroh-key | option |
| `OXE_CLUSTER_IROH_LOCAL` | oxe-cli/src/cluster_iroh.rs | unset | Set to 1 for loopback-only tests with shared address hints and no relay or public lookup | option |
| `OXE_CLUSTER_RELAY_URL` | oxe-cli/src/cluster_iroh.rs | Helsinki for listeners and oxe:// peers, public for plain iroh:// clients | HTTPS relay, overridden by --relay or --relay-url | option |
| `OXE_CLUSTER_JOIN_KEY_FILE` | oxe-cli/src/cluster_cmd.rs | unset disables dynamic membership on serve | Bearer key file for cluster serve and join, overridden by --join-key-file | option |
| `OXE_CLUSTER_STRIDE` | sched/src/placement.rs | `0` disables; `1` or unset: on | 3-cluster strided CPU pinning on 12-core Snapdragon X Elite so 4–8 thread pools span all 3 L2 clusters | tuning |
| `OXE_DFLASH2_CONF_THRESH` | server/src/qwen4_engine.rs | float in `0..1`; unset: built-in adaptive default | confidence threshold for early-stopping Qwen4 DFlash2 speculative drafts | tuning |
| `OXE_DFLASH2_CAUSAL` | model/src/dflash.rs | `1` / `0`; unset: GGUF `dflash.attention.causal` else `1` | optional causal attention mask override for DFlash2 drafters | experiment |
| `OXE_DFLASH2_HOT_PREFIX` | server/src/qwen4_engine.rs | `0`/`full`/`off` disables; integer N (default `32768`) | adaptive zero-copy hot-vocab prefix size on `ExternalLmHead` (`32K -> 64K -> 128K -> full` auto-widen) | tuning |
| `OXE_QWEN4_TURBO_GAP_LOCK` | server/src/qwen4_engine.rs | optional top-two logit gap in (0, 4.5), default 4.5 | Tightens the default Qwen4 turbo relaxation taper and lock for both verify walks. Other tiers and explicit nondefault locks are unchanged. Smaller gaps can reduce draft acceptance. | experiment |
| `OXE_DFLASH2_HYBRID_TREE` | server/src/qwen4_engine.rs | `0` disables; `1` or unset: on | merges SAM (`min>=2`) + N-gram history branches into unified best-first DFlash2 verify trees | experiment |
| `OXE_DFLASH2_MAX_CTX` | model/src/dflash.rs | integer or `0`/`unlimited`; default `8192` | caps KV ring buffer capacity for full-attention DFlash2 models omitting `sliding_window` | tuning |
| `OXE_DFLASH2_MODEL` | server/src/oxe_engine.rs, server/src/qwen4_engine.rs | path to a DFlash2 GGUF | default DFlash2 draft model path when `--draft-model` is omitted | option |
| `OXE_DFLASH_NPU` | model/src/dflash_npu.rs | `auto` (default), `1`/`on`/`w8`/`q4k` (optional `:perop`/`:hold`), or `0`/`off` | Hexagon v73 HMX offload (`OXN_GF_SWIGLU` + fused QKV/O/fc) for DFlash2 / DSpark speculative drafters | experiment |
| `OXE_DFLASH2_QUANT` | model/src/dflash.rs | `q4_k` (default), `q8_0` or `bf16` | Qwen4 DFlash2 loads BF16 backbone weights as mixed Q4_K/Q8_0 by default. `bf16` keeps the backbone in BF16. Combined with `OXE_METAL=sme`, eligible Apple SME2 draft projections use BFMOPA with BF16-rounded activations. This may change proposals and acceptance. Target verification is unchanged. | experiment |
| `OXE_DFLASH2_ROPE` | model/src/dflash.rs | `neox` or `norm`; default `neox` | optional RoPE layout override for DFlash2 drafters | experiment |
| `OXE_DFLASH2_TAP_FEATURE` | model/src/dflash.rs | `1` / `0`; default `1` | toggle hidden-tap projection mode in Qwen4 DFlash2 | experiment |
| `OXE_DFLASH2_TREE` | model/src/dflash.rs, server/src/qwen4_engine.rs | `0` disables (linear chain); `1` or unset: on | enables lossless best-first tree verification for Qwen4 DFlash2 | experiment |
| `OXE_DFLASH2_TREE_TAU` | model/src/dflash.rs | float in `0..1`; unset: built-in default | probability floor for expanding secondary tree branches in DFlash2 | tuning |
| `OXE_DFLASH2_TREE_TAU_STOP` | server/src/qwen4_engine.rs | float in `0..1`; unset: built-in default | cumulative stopping threshold for DFlash2 tree expansion | tuning |
| `OXE_DFLASH2_VOCAB` | model/src/dflash.rs | `auto`, `full`, or integer vocab shortlist size; unset/`auto`: `32768+2048` `Q8_0_4x8` hot-vocab when `n_vocab >= 100_000` | draft vocabulary shortlist for Qwen4 DFlash2 | tuning |
| `OXE_DSPARK_CONF_MODE` | model/src/dflash.rs | `margin`, `prob`, or `off`; default `prob` | confidence gating mode for MiniCPM5 DSpark drafts | tuning |
| `OXE_DSPARK_CONF_THRESH` | model/src/dflash.rs | float in `0..1`; unset: built-in default | per-token confidence cutoff for DSpark dynamic draft truncation | tuning |
| `OXE_DSPARK_DEFER_PREFILL` | server/src/oxe_engine.rs | `0` disables; `1` or unset: on | defers DSpark draft KV seeding until after target prefill completes | experiment |
| `OXE_DSPARK_DRAFT_VOCAB` | model/src/dflash.rs | integer vocab shortlist size; unset: full/auto | optional draft vocabulary shortlist for MiniCPM5 DSpark | tuning |
| `OXE_DSPARK_GEMM_MODE` | model/src/dflash.rs | `auto`, `dot`, or `gemm`; default `auto` | matrix kernel selection inside the DSpark drafter | experiment |
| `OXE_DSPARK_LOG` | model/src/dflash.rs | any value enables; unset: off | per-request DSpark acceptance and timing summary on stderr | tuning |
| `OXE_DSPARK_MARKOV` | model/src/dflash.rs | `0` disables; `1` or unset: on | Markov transition hint for DSpark draft confidence calibration | experiment |
| `OXE_DSPARK_MAX_CTX` | model/src/dflash.rs | integer ring-buffer size; unset: built-in default | caps DSpark draft KV cache ring length | tuning |
| `OXE_DSPARK_MODEL` | server/src/oxe_engine.rs | path to a DSpark GGUF | default DSpark draft model path when `--draft-model` is omitted | option |
| `OXE_DSPARK_OPT_STOP` | model/src/dflash.rs | `0` disables; `1` or unset: on | enables optimal speculative draft-length stopping in DSpark | experiment |
| `OXE_DSPARK_PROF` | model/src/dflash.rs | any value enables; unset: off | per-phase DSpark draft timing breakdown on stderr | tuning |
| `OXE_DSPARK_QUANT` | model/src/dflash.rs | `f16`, `q8`, or `auto`; default `q8` | weight precision of the MiniCPM5 DSpark drafter | experiment |
| `OXE_DSPARK_SAM` | model/src/dflash.rs | `0` disables; `1` or unset: on | O(1) Suffix Automaton (SAM) lossless draft bypass ahead of DSpark | experiment |
| `OXE_DSPARK_TRACE` | model/src/dflash.rs | any value enables; unset: off | per-step DSpark acceptance trace on stderr | tuning |
| `OXE_DSPARK_TREE` | model/src/dflash.rs | `0` disables (linear chain); `1` or unset: on | enables lossless best-first Tree-DSpark speculative verification | experiment |
| `OXE_EPISODIC_DRAFT` | model/src/episodic.rs | `auto` (default, on with horizon mode), `on`/`1`, or `off`/`0` | opt-in lossless session-adapted episodic fast-weights drafter memory (`<= 1 MiB` context-hash + cosine prototype cache) | experiment |
| `OXE_ATTN_OUT_FUSED` | model/src/engine.rs | `0` disables; `1` enables; unset: on for `minicpm5_moe`/`nanbeige` | fuses `AttnCore + AttnOut` into one barrier-free `T=1` decode phase (`-28`/`-44` barriers/tok) | experiment |
| `OXE_SAM_TREE_MIN_MATCH` | model/src/dflash.rs | integer `2..=16` or `0`/`off`; default `2` | minimum SAM / N-gram match length merged into unified best-first verify trees | tuning |
| `OXE_NANBEIGE_SPEC` | model/src/engine.rs | `0` disables; `1`/`sam` or unset: SAM-only; `loop1`: SAM + Loop-1 self-spec | enables zero-RAM lossless SAM (and optional Loop-1-cached self-speculation) for `Arch::Nanbeige` | option |
| `OXE_NANBEIGE_SPLIT_VERIFY` | model/src/engine.rs | `0`/`off` (default), `auto`, or `1`/`on` | opt-in 100% 0-ULP bit-exact Two-Wave Split-Loop strict verify for 2-loop `Arch::Nanbeige` (skips Loop-2 + `lm_head` on rejected tail lanes) | experiment |
| `OXE_LOWRANK_COLD_EXPERTS` | qwen4exp/src/lowrank_experts.rs | `off` (default), `auto` (partial RAM budget), `on` (try loading even with full budget) | [Resident INT8 sidecar](lowrank-experts.md) for cold Qwen4 decode and verify only. Fast requires low router weight, turbo waives weight threshold. Both require a passing residual certificate. Strict and prompt prefill stay exact. | experiment |
| `OXE_MOE_FUSED` | model/src/engine.rs | `0` disables; `1` or unset: on | fused gate/up/SwiGLU/down MoE path in the `model` engine | experiment |
| `OXE_ROUTE_REPAIR` | server/src/qwen4_engine.rs | unset, `auto` or `1` follows horizon, `0` disables | Allow predecessor-aligned expert route capture and repair for strict greedy Qwen4 DFlash2 with horizon enabled. The switch cannot activate horizon by itself. | experiment |
| `OXE_SPEC_TREE` | model/src/dflash/horizon.rs, server/src/qwen4_engine.rs | `off` (default), `auto`, `on` | Opt into strict greedy [adaptive tree fusion](lab-notes/SINGULARITY-HORIZON2-ADAPTIVE-TREE.md). Auto follows the active Horizon gate. On also works independently of Horizon. Requires enabled tree drafting and pure attention (DSpark Top64 or DFlash2), or Qwen4 DFlash2 argmax without extent, triple or confidence override. Up to 16 rows including the anchor, with up to three children at depths 1–3. Request-local acceptance and fork hits adjust the sibling threshold. WorkspaceSAM and episodic proposals respect their own gates. Strict argmax fusion also searches normalized identifier pieces and four-piece syntax patterns in the scoped committed ring (up to 64 KiB per queried scope and 4 bytes per vocabulary entry, skipped above 524,288 entries). Weak matches require neural root confidence below 0.85. Sampled requests retain their existing proposal law. Set `OXE_EPISODIC_DRAFT=on` for episodic fusion outside Horizon. Off keeps the existing scheduler. | tuning |
| `OXE_SPEC_HORIZON` | model/src/dflash/horizon.rs, server/src/generate.rs | unset or `auto`, `0` off, `1` force | Strict proposal trees up to 16 lanes, rejection filtering, periodic copies and optional Qwen4 route repair (528 KiB). Server auto requires unadjusted greedy decoding, depth seven, eight threads, episodic auto, SAM and trees. Both MoE DSpark and fully resident Qwen4 DFlash2 require ≥256 cached and 1–32 new prompt tokens. Qwen4 also requires no positive confidence override. After two observations it caps live and workspace copies at seven drafts while that source’s estimated continuation rate is below 0.80. Standalone drivers retain baseline in auto. | tuning |
| `OXE_SPEC_2BLOCK` | model/src/dflash.rs | `0` disables, `1` enables, unset model-dependent | enables conditional 2-block chained drafting (up to 14 drafts when `max_verify >= 12` and `S_7 >= 0.55`). Qwen4 uses EcoSpec in every tier when unset. Its automatic horizon requires explicit `1` for chaining | experiment |
| `OXE_SPEC_COPYRO` | model/src/dflash.rs | `1`/`true`/`on` enables; unset/`0`: off | opt-in online-bandit-gated CoPyro non-`[MASK]` draft slot seeding | experiment |
| `OXE_STRICT_T1_TAIL` | server/src/generate.rs | `1` enables; unset: off | forces single-token verification on final decode tail steps | experiment |
| `OXE_THP` | model/src/weights.rs | `0` disables; `1` or unset: on | `MADV_HUGEPAGE` transparent huge pages on model weight and KV buffers | tuning |
| `OXE_NPU_ATTN` | model/src/npu_prefill.rs | `auto` (default), `hybrid`, `only`, or `off` | Wave 10 Hexagon v73 HMX FlashAttention-2 (`OXN_OP_ATTN = 19`) DualPipe policy (`auto` picks empirically fastest lossless mode per architecture; `hybrid` overlaps Adreno/CPU with HMX FFN/MoE then sweeps tail on HMX; `only` runs 100% HMX attention + zero-copy `Attn -> out_proj`; `off` uses Wave 4 `vk_attn`/CPU) | experiment |
| `OXE_NPU_ATTN_HYBRID_GPU_PERMILLE` | model/src/npu_prefill.rs | integer `0..=1000`; unset: calibrated per arch/cores | Wave 10 `hybrid` DualPipe `uB` causal FLOP share (permille) assigned to Adreno GPU while HMX runs `uA` FFN/MoE | tuning |
| `OXE_NPU_ATTN_HYBRID_UA_GPU_PERMILLE` | model/src/npu_prefill.rs | integer `0..=1000`; unset: derived from `uB` split | Wave 10 `hybrid` DualPipe `uA` causal FLOP share (permille) assigned to Adreno GPU vs Hexagon HMX | tuning |
| `OXE_NPU_ATTN_HYBRID_CPU_PERMILLE` | model/src/npu_prefill.rs | integer `0..=1000`; unset: calibrated per arch/cores | Wave 10 `hybrid` DualPipe `uB` middle causal FLOP share (permille) assigned to Oryon CPU concurrently with Adreno GPU and HMX FFN | tuning |
| `OXE_TRIPLE_SILICON` | model/src/triple.rs, model/src/hyperdrive.rs, qwen4exp/src/triple.rs, triple/src/main.rs | `auto` (default), `on`, `off` | With the [hyperdrive feature](lab-notes/HYPERDRIVE-TRIPLE-SILICON-ENGINE.md), only `on` enables attended in-process mixed-dot target tiles. For large packed projections see [asynchronous dense prefill](lab-notes/X-ELITE-ASYNC-ADRENO-PREFILL.md). This includes [Qwen4 overflow gates and vocabulary strips](lab-notes/HYPERDRIVE-QWEN4-TRIPLE-SILICON.md) when built with flash and hyperdrive. Auto leaves these tiles on CPU pending hardware qualification. Strict greedy 16-lane suffix drafting with the optional sibling `oxe-triple`. Auto requires conflicting continuations. On also permits unambiguous copies. Both require an attended device installation, zero cgroup swap allowance and 1 GiB available headroom (2 GiB below 112 MiB CmaFree). Off skips device checks. See [deployment and evidence](lab-notes/TRIPLE-SILICON-PROD.md). The standalone T5-E benchmark still uses `1`. | option |
| `OXE_TRIPLE_GPU` | model/src/triple.rs, triple/src/strict/suffix.rs | `auto` (default), `staged`, `f16` | Suffix proposals only. Auto selects signed INT8 via packed mixed dot when Vulkan 1.3 reports mixed acceleration without signed acceleration. It tries the immutable Hexagon system-heap DMA-BUF first. Staged skips sharing. Both fall back to the existing FP16 ensemble. Use f16 for a control. Target verification and KV remain unchanged. | tuning |
| `OXE_TRIPLE_AUDIT` | server/src/generate.rs, server/src/oxe_engine.rs, model/src/hyperdrive.rs, qwen4exp/src/npu_prefill.rs, metal/src/lib.rs | `1` enables, default off | Hash every strict plain greedy prediction row as little-endian f32 with SHA-256. On Apple Silicon, log the first successful FMOPA router and each Metal submission type. The standalone Metal DFlash2 example also compares committed rows to CPU replay. Forces full rows and logs the digest. Both engines also log cumulative NPU timings and cycle counts. With OXE_BATCH_PROFILE=1 the oxe engine includes cumulative prefill phase thread-seconds. Hyperdrive also compares every submitted tile with the CPU reference before publication. The helper also reports job count, setup time, worker overlap and peak RSS. Keep off for timing. | experiment |
| `OXN_Q4K_HMX` | oxn/src/device/probes.rs | `off` (default), `on` | Enable the ignored attended Q4_K projection benchmark only. No effect on inference. | test |
| `OXN_DOORBELL` | npu/oxn/host/oxn_host.c, oxn/src/device/probes.rs | `auto` (default), `off`, `on` | `auto` uses the doorbell on stream-capable AArch64/v73 sessions for MiniCPM5 MoE NPU passes of 2048–3072 tokens and partially resident Qwen4 passes of at least 1024 tokens with Q4_K or IQ4_XS gates and Q5_K down projections. It joins workers before decode and retains 16 KiB per PD. `on` enables persistent dispatch (50 ms idle timeout). `off` and older images use ordinary FastRPC. Also selects the ignored attended doorbell probes. | option |
| `OXN_ATTENDED` | model/src/triple.rs, npu/oxn/host/oxn_host.c | `1` enables, default off | Permit attended FastRPC sessions. Required for device lookahead in both auto and on modes. | option |
| `OXE_VK_ATTN` | model/src/vk_attn.rs | `0` disables, `1` forces on, unset defaults to off on Apple Silicon and auto elsewhere | Adreno Vulkan GPU prefill attention offload (`GQA=4..16`, `D=128/256`); `:strict` verify stays on CPU unless `OXE_VK_VERIFY=1` | experiment |
| `OXE_VK_VERIFY` | model/src/vk_attn.rs | `1`/`true`/`on`/`yes` enables; unset/`0`: off | opt-in Adreno Vulkan multi-token speculative verify override (symmetric with `OXE_NPU_VERIFY`; verify attention stays on CPU when unset) | experiment |
| `OXE_VK_DUAL_UA_PERMILLE` | model/src/engine/prefill.rs | integer `0..=1000` (`0` = 100% CPU, `1000` = 100% GPU); unset: calibrated per arch/cores | DualPipe `uA` (`slot 0`) causal FLOP share (permille) assigned to Adreno GPU vs Oryon CPU | tuning |
| `OXE_VK_DUAL_UB_PERMILLE` | model/src/engine/prefill.rs | integer `0..=1000` (`0` = 100% CPU, `1000` = 100% GPU); unset: calibrated per arch/cores | DualPipe `uB` (`slot 1`) causal FLOP share (permille) assigned to Adreno GPU vs Oryon CPU | tuning |
| `OXE_VK_ZEROCOPY` | model/src/vk_attn.rs | `0` disables; `1`/`auto` or unset: on when ICD supports `VK_EXT_external_memory_host` | zero-copy host-pointer Vulkan buffer import in `vk_attn.rs` (falls back to unified staging) | experiment |
| `OXN_POLL_MODE` | npu/oxn/host/oxn_host.c | `0` disables; `1` or unset: `10000` µs poll window; integer `1..=10000` | enables Linux FastRPC `RPC_POLL_QOS` / `FASTRPC_POLL_MODE` polling (eliminates GLINK IRQ jitter) | tuning |
| `OXN_WAVE18_READY` | qwen4exp/src/npu_prefill.rs | unset (default), `1` | With full passes enabled, queue the first Qwen4 MoE bank immediately. Merge its partner only if the worker has yet to claim the first bank. | experiment |
| `OXN_WAVE18_FFN` | oxn/src/linear.rs | unset (default), `1` | Experimental private VTCM edge for an already selected W8A8 SwiGLU/down pair with CAP_VTCM_FFN. Independent of Wave 16. No precision or placement change. | experiment |
| `OXN_WAVE16_PASS` | oxn/src/linear.rs | `auto` (default), `on`, `off` | At context creation, auto and on use resident passes up to 256 commands with CAP_BATCH + CAP_FULL_PASS. Older skeletons and off retain legacy batches and individual routed waves. | experiment |
| `OXN_W8A8` | oxn/src/wfmt.rs, model/src/npu_prefill.rs, qwen4exp/src/npu_prefill.rs, image-dit/src/fast_model.rs | `off`/`0` (default for `:strict`); `auto`, `1`/`3pass`, `2pass`, `nofwht` | enables Wave 5 / Wave 11B 45 TOPS INT8 HMX dense prefill (`OXN_OP_GEMM_W8A8` + `OXN_W8A8_F_SWIGLU`) with FWHT-64 & dynamic per-row INT8 quant; isolated in `arith_id` and `state_id`. Klein fast/turbo `npu_dit` uses safe auto when unset and honors `off` | experiment |
| `OXN_W4A8_MOE` | oxn/src/wfmt.rs, model/src/npu_prefill.rs, qwen4exp/src/npu_prefill.rs | `off`/`0` (default); `auto`, `1`/`on`/`true` | opt-in Wave 12 Coarse-Scale W4A8 INT8xINT8 HMX MoE (`OXN_MOE_W_W4A8`, `CAP_W4A8_MOE`); default `off` keeps lossless `:strict` Wave 11A `Q4_K`/`Q5_K`/`Q6_K` MoE untouched | experiment |
| `OXE_WEIGHTS_BACKING` | model/src/weights.rs | `mmap`, `anon`, or `auto`; default `auto` | backing memory strategy for repacked model weight buffers | tuning |
| `OXE_WORKSPACE_SAM` | server/src/workspace_sam.rs | `0` disables; `1` or unset: on | enables tenant-scoped cross-turn `WorkspaceSam` LRU (`SAM-15` bypass & hybrid tree grafting) | experiment |
| `OXE_PF_TRACE` | model/src/engine/prefill.rs | output path for Chrome-trace JSON; unset/empty: off (zero overhead) | records per-op HMX (`dsp_us`, RPC gap), Adreno GPU (`vk_attn`), and Oryon CPU timeline spans in DualPipe/MoE prefill | tuning |

## Flash engine (`qwen4exp`)

The C++ prefill selector in `qwen4exp/csrc/qsa_union.inc` also reads
`OXE_QSA_UNION`. The default uses the exact verify union in 16-row prefill
tiles for eligible compact selectors. Set it to `0` to compare with the
four-token path. This switch is independent of assembly selection.

| Name | Read in | Values and default | What it does | Class |
|---|---|---|---|---|
| `OXE_QSA_EXACT_PRUNE` | qwen4exp/src/qsa_exact_prune.rs | `auto` (default) or `1` enables, `off` or `0` disables at context creation | Cache exact per-channel bounds for compact QSA decode and verification. Costs about 2 MiB per attention layer at 1M context, capped at 32 MiB per context. Build cost and loose bounds can slow diffuse workloads. | tuning |
| `OXE_QSA_PROGRESSIVE` | qwen4exp/src/qsa_precision.rs | `1` enables, default off, read by ExactPrefix::from_completed | Experimental whole-scan split binary16 storage for immutable complete pools. Rejects nonfinite keys. Rebuild on rewrite, fork or epoch change. Leaves borrowed prefixes and graph worker stripes unchanged. Extra corner scoring may increase latency. | experiment |
| `OXE_QSA_REPLAY` | qwen4exp/tests/qsa_precision.rs | unset | Bounded B4QSA001 fixture path for the ignored whole-prefix replay. See tools/tsunami7/key_refine.py. | test |
| `OXE_VULKAN_QWEN_STEP` | vulkan/qualify.rs | `1` enables, default off | Run the standalone Linux Vulkan 1.4 qualification harness. No server effect. | test |
| `OXE_GDN_DELTA_REPLAY` | qwen4exp/src/graph.rs, qwen4exp/csrc/flash_graph.cpp | `auto` (default), `defer`, `1` (eager), `0` or `off` | Reuse rounded deltas and decay factors for exact two-bank GDN commit and rewind after multi-token verification. Set to `0` or `off` to recompute key dot products. Both `auto` and `defer` on Qwen4-35B (30 recurrent layers, 32 value heads) fuse partial or off-primary replay (up to 16 steps) into the next multi-row verify. Set before context creation and keep fixed through two-bank allocation. Reserves up to 11.31 MiB per context. Other shapes retain eager replay. | tuning |
| `OXF_IO` | qwen4exp/src/io.rs | `IoTuning` spec; `default` = `IoTuning::default()`; unset: `spins=1000000` (Flash) | IO thread tuning of the expert streamer; a malformed value is an error | tuning |
| `OXE_PLE_IO` | qwen4exp/src/ple_io.rs | `0` disables (falls back to mmap `ggml_get_rows`); unset or other: on | async `O_DIRECT` + `io_uring` + Clock row-cache loader for `per_layer_token_embd.weight` | experiment |
| `OXE_PLE_CACHE_MB` | qwen4exp/src/ple_io.rs | integer MiB (`0` = uncached `io_uring`); unset or unparsable: `64` | bounded Clock row-cache budget for `per_layer_token_embd.weight` | tuning |
| `OXE_MTP_TREE` | server/src/spec_tree.rs | 10 on eligible Linux AArch64, otherwise off | Qwen4 native MTP tree width including root (6–16). Eligible requests default to depth 5 unless pinned by --draft or --spec-draft-n-max. Set 0 for the default depth-3 linear fallback. Linux AArch64 limits expansion to fully resident strict greedy requests, defers to selected copies of at least two tokens and caps width at 6–10 rows based on estimated marginal verification time. When plans of six or more rows average at least 16 ms per row (exponential moving average within the request), the cap drops to five rows and even a one-token winning copy takes priority. The fallback chain uses at most three draft levels. | tuning |
| `OXE_MTP_TREE_RESIDENT` | server/src/qwen4_engine.rs | unset | Set to 1 with `OXE_MTP_TREE` to price expansions using draft and verify latency, allow narrower verification and retain long selected greedy copies. Only applies on fully resident Linux aarch64 with at least 12 decode threads. Experimental, slower on several measured workloads. | experiment |
| `OXE_MTP_TREE_TRACE` | server/src/qwen4_engine.rs | unset | When set, log planned and committed rows and conditional top-1 hits (-1 for unavailable depths) for native MTP. The mtp-time line gives draft planning and verification (including path selection) in nanoseconds. | experiment |
| `OXE_QWEN4_EXPERT_LIMIT_MIB` | qwen4exp/src/qwen4_experts.rs | unset | Optional integer MiB ceiling on the admitted expert budget for partial-residency tests. Cannot increase available memory or bypass reserves. | experiment |
| `OXE_QWEN4_COLD_VAULT` | qwen4exp/src/qwen4_experts.rs | `auto` (default), `on`, `off` | LZ4 victim cache in unused native quota bytes at 200–255 slots/layer. Auto stops on an incompressible block. On tries full records within the same limit. Off disables compression. Verify pinning is independent. | experiment |
| `OXE_QWEN4_MAX_SLOTS` | server/src/qwen4_batch.rs | unset = 1, 1..8 or auto | experimental Qwen4 forest API slot ceiling, additionally limited by caller-provided memory headroom | option |
| `OXE_QWEN4_NVME_KV` | gguf/src/qwen4.rs, qwen4exp/src/qsa_kv_pager.rs, oxe-cli/src/serve_cmd.rs | Linux default `auto` above 65,536 tokens, otherwise off. `0`/`off` disables paging. `1`/`true`/`on` forces paging | enables 100% bit-exact NVMe-paged QSA KV cache (Indexer-K in RAM, cold K/V pages on NVMe via `O_DIRECT` + `io_uring` `READ_FIXED`) | option |
| `OXE_QWEN4_KV_PAGE_DIR` | qwen4exp/src/qsa_kv_pager.rs | disk-backed directory, default `$XDG_CACHE_HOME/oxe/qsa-kv` or `~/.cache/oxe/qsa-kv` with disk-backed temporary fallback. Does not override the activation mode | directory for the unlinked 4 KiB-aligned NVMe QSA KV backing file | option |
| `OXE_QWEN4_NVME_KV_CACHE_MB` | qwen4exp/src/qsa_kv_pager.rs | integer MiB (`>= 1`); unset or unparsable: `256` | bounded RAM hot-page Clock cache budget when NVMe QSA KV paging is active | tuning |
| `OXE_DUAL_MICROBATCH` | qwen4exp/src/graph.rs, model/src/engine/prefill.rs | `0` disables; `1` or unset: on (when NPU prefill active and `nt >= 128` / `n >= 512`) | two-microbatch cross-layer DualPipe CPU↔HMX↔GPU prefill pipelining | experiment |
| `OXE_EX_POOL` | qwen4exp/src/graph.rs | `0` disables (OpenMP fallback); `1` or unset: on | runs Qwen4 `ex_run` on a persistent L2-cluster-strided `sched::Pool` (~200 ns spin barriers) | experiment |
| `OXE_DIRECT_NPU_ACT` | qwen4exp/src/npu_prefill.rs | `0` disables; `1` or unset: on | fuses RMSNorm directly into Hexagon NPU ping-pong `act` tiles on single-session prefill | experiment |
| `OXE_REJECT_WITNESS` | model/src/engine.rs, qwen4exp/src/graph.rs | `auto` (default), `on`, `off` | Probe up to 32 packed Q4_K, Q6_K or model-engine Q8_0 target rows per parent before strict greedy CPU argmax verification with survival hints. Only rejects impossible edges. Auto retains the existing head pending Snapdragon measurements. | experiment |
| `OXE_ROUTE_FOREST` | kernels-sys/src/forest.rs | `auto` (default), `on`, `off` | Price surviving MoE verification prefixes at each router using unique experts and Qwen4 cache misses. Retains at least two lanes when available. Qwen4 respects `OXE_MID_VERIFY_DROP=0`. Auto and off retain the previous lane drop policy. | experiment |
| `OXE_MID_VERIFY_DROP` | qwen4exp/src/qwen4_experts.rs | `0` disables; `1` or unset: on | lossless progressive lane dropping during linear verify once an earlier draft token diverges | experiment |
| `OXE_LUT4_PAIRED` | qwen4exp/src/qwen4_experts.rs | `1` enables, default off | Share Q8_K packing for LUT4 gate and up with 2–8 lanes and K up to 2048 on I8MM CPUs | experiment |
| `OXE_MOE_MULTIWAVE` | qwen4exp/src/qwen4_experts.rs | `0` disables; `1` or unset: on | multi-wave asynchronous HMX/CPU MoE batching during prefill | experiment |
| `OXE_TURBO_SKIP_MOE` | server/src/generate.rs, server/src/startup_check.rs | `off`/`auto` (default, keeps `:turbo` prompt prefill 100% `FastMode::Strict`), `on`/`true`/`yes` (opt-in, keeps top 60% middle tokens), or integer `1..=99` (`keep_pct`) | opt-in `:turbo`-only long-prompt (`>= 4096` tokens, chunk `>= 512`) Skip-Token MoE routing on middle layers `L4..L-3` while preserving sinks (`< 64`), tail (`last 256`), `shexp`, KV cache, L2-energy-preserving top-4 retention on high-scale `top_k >= 12` MoE models, and 2-tier `prefill_taint_pos` isolation for `:strict`/`:fast` | experiment |
| `OXE_NPU_DENSE_PCT` | qwen4exp/src/npu_prefill.rs | integer `0..=100`; unset: auto | percentage of dense prefill rows dispatched to Hexagon HMX vs CPU | tuning |
| `OXE_NPU_HC_OUT_ACT` | qwen4exp/src/npu_prefill.rs | `0` disables; `1` or unset: on (when Wave 5 DSP supports `HC_F_OUT_ACT`) | keeps `hc_chain` output in pre-packed HMX activation tiles for zero-repack `OXN_OP_BATCH` chaining | experiment |
| `OXE_NPU_HC_PRE_GATED` | qwen4exp/src/npu_prefill.rs | `0` disables; `1` or unset: on | in-DSP fused HyperConnections pre-gated reduction (`OXN_HC_F_PRE_GATED`) | experiment |
| `OXE_NPU_MOE` | qwen4exp/src/npu_prefill.rs | `0` disables; `1` or unset: on | Hexagon HMX routed-MoE FFN offload (`OXN_OP_MOE_FFN`) | experiment |
| `OXE_NPU_MOE_PCT` | qwen4exp/src/npu_prefill.rs, model/src/npu_prefill.rs | integer `0..=100`; unset: auto (`100` in `model` engine) | target share of prefill MoE experts offloaded to Hexagon HMX | tuning |
| `OXE_NPU_SHEXP_CHAIN` | qwen4exp/src/npu_prefill.rs | `0` disables; `1` or unset: on | in-VTCM fused shared-expert SwiGLU chain (`OXN_HC_F_SWIGLU`) | experiment |
| `OXE_NPU_STRICT` | server/src/oxe_engine.rs | `1`/`true`/`yes`/`on` fails fast; unset/`0`: fallback to CPU | aborts startup on Hexagon NPU init failure instead of falling back to CPU prefill | option |
| `OXE_NPU_DENSE_Q6K_MOE` | model/src/npu_prefill.rs | `1`/`true`/`on` enables; unset/`0`: off when native Q6_K `OXN_OP_GEMM` is available | opt-in legacy `OXN_OP_MOE_FFN` (`dense_q6k_plan`) path for pure-dense Q6_K FFNs on single-session PDs | experiment |
| `OXE_NPU_VERIFY` | model/src/npu_prefill.rs | `1`/`true`/`on` enables; unset/`0`: off | opt-in Hexagon HMX dense speculative verify (`T >= 6`) on pure-dense models (e.g. `Nanbeige4.3-3B`) | experiment |
| `OXE_PREWARM` | qwen4exp/src/qwen4_experts.rs | `0` disables; `1` or unset: on | background expert pre-warming at startup for lower first-request TTFT | tuning |
| `OXE_URING_SQPOLL` | qwen4exp/src/uring.rs, qwen4exp/src/io.rs | `0` disables; `1`, `auto`, or unset: auto-probe | enables Linux `io_uring` Rocket Mode (`IORING_SETUP_SQPOLL` + `IOSQE_FIXED_FILE` + `READ_FIXED`) for zero-syscall NVMe expert & PLE streaming | experiment |
| `OXE_VK_QSA` | qwen4exp/src/vk_qsa.rs | `0` disables; `1` or unset: on | Adreno Vulkan QSA prefill attention offload for Qwen4 | experiment |
| `OXE_W4A8_HOST_BANK_MB` | qwen4exp/src/qwen4_experts.rs | integer MiB (`0`/`off` disables); unset: `min(post_load_MemAvailable - 5 GiB, 3 GiB)` | caps Qwen4's RAM-headroom-bounded on-demand `W4a8HostBank` cache for zero-repack Wave 12 `W4A8` MoE prefill (always bounded below `post_load_MemAvailable - 5 GiB` for OOM safety) | tuning |
| `OXN_DEVICE_SESSIONS` | qwen4exp/src/npu_prefill.rs | integer `1..=8`; unset: auto (`1`, auto-expanding to `3`/`4` on FastRPC PD exhaustion) | overrides the number of Hexagon CDSP FastRPC sessions opened by Qwen4 NPU prefill | tuning |
| `OXF_EXPERT_TRACE` | qwen4exp/src/bin/flash-m0.rs | path to an expert-id CSV; unset: the cached fixed353 trace | trace file of the `flash-m0` tool (`--trace` overrides) | option |
| `FLASH_ARENA_ALIGN2M` | qwen4exp/src/uring.rs | `1` arms; unset or other: off | aligns the IO arena to 2 MiB (A/B arm); not an `OX*` name, so not scanned | experiment |

## Image engine (`image-dit`, `image-flow`)

Select image precision by [model ID](IMAGES.md#register-and-serve). The base ID defaults to `:fast`. Use `:strict` for the unpacked FP32 reference or `:turbo` for more approximation. Set `fast_mode = false` in the image entry in `models.toml` for a strict base. LLMs default to strict, 0-ULP lossless decoding.

| Name | Read in | Values and default | What it does | Class |
|---|---|---|---|---|
| `OXE_IDEOGRAM_EARLY_RAS` | image-flow/src/ideogram46.rs | off | Set to 1 for experimental 512×512 turbo text-to-image requests with 3–5 explicit steps. Select patches after step one. Three steps cap active output patches at 416 and can blur lettering. Four or five steps keep 256 plus changing patches. | option |
| `OXE_IDEOGRAM_SWIGLU` | image-npu/src/hybrid.rs | off | Set to 1 to experiment with fused HVX SwiGLU on warm W4A8 Ideogram fast/turbo runs up to 1152 rows. Requires validated gate, up and down cache records. Alters rounding and images. | option |
| `OXE_IDEOGRAM_EMBEDDINGS` | qwen3-te/src/embedding_cache.rs, image-flow/examples/letterpress.rs | off | Set to 1 on Unix to retain one native W4 Ideogram encoder result in process RAM (128 framed tokens maximum, 26 MiB). First use hashes the immutable encoder file. | option |
| `OXE_IDEOGRAM_CACHE` | oxn/src/linear/stream.rs | Private writable directory, disabled when unset or empty | Cache accelerated Ideogram dense HMX records across steps and prompts. Allow about 17 GiB per model including the BF16 encoder. Keep source files immutable while in use. Old versions can be removed when idle. | option |
| `OXE_IMAGE_VULKAN` | gpu/src/image.rs | `auto` (default), `on`, `off` | Auto tries FP32 direct VAE convolutions and accelerated Ideogram block projections with at least 256 rows. On also opts the reference graph into FP16 inputs with FP32 accumulation. Off keeps the original CPU paths. Unsupported shapes, missing shaders or Vulkan failures fall back to CPU. | tuning |
| `OXE_ANE` | oxe-ane/src/lib.rs, model/src/dflash.rs, qwen3-te/src/ideogram.rs | `off` (default), `auto`, `on`, aliases `0`, `1` | Only `on` or `1` enables experimental routes. Auto has no qualified models. Linux H14 uses resident FP16 DSpark and DFlash2 draft projections. Aurora may retain BOs after exit. macOS 15+ Apple Silicon tries five Core ML FFNs on eight-row Qwen4 DFlash2 BF16 files (FP16 for BF16 drafts, W8 otherwise) and cached per-channel W8 gate/up for block zero of the approximate Ideogram encoder (512 or 1024 rows, 4096→12288, 2 GiB free on miss). The shared image LRU holds at most four entries and charges up to 1536 MiB. CPU fallback on errors. Server prefill, target verification and strict image encoding stay unchanged. | experiment |
| `OXE_M2_ANE_DRAFT` | model/src/ane.rs | `1`, default off | Linux Aurora H14 only. Try five resident FP16 QKV and tiled SRAM SwiGLU layers for Nanbeige DFlash2 or MiniCPM5 DSpark proposals up to eight rows. Requires memory headroom. CPU fallback on load or execution failure. Leave OXE_ANE off (its projection route takes precedence). Target, prompt and persisted feature KV projections stay unchanged. | experiment |
| `OXE_ANE_IMAGE_FFN` | oxe-ane/src/macos.rs, qwen3-te/src/ideogram/apple.rs, image-dit/src/ideogram46/apple.rs | `1`, default off | Measurement only. Requires explicit `OXE_ANE=on` or `1` on Apple Silicon macOS 15+. Try the block-zero per-channel W8 whole FFN in approximate Ideogram Qwen3-TE and DiT at 256, 512 or 1024 rows, with 4 GiB free on miss. Replaces the encoder gate/up experiment. Slower than resident Metal on M4 Pro. Falls back on failure. | experiment |
| `OXE_ANE_PREFILL` | model/src/engine/vulkan.rs, model/examples/vulkan_llm.rs | `1`, default off | Requires `OXE_ANE=on` or `1`. Private Linux llm-vulkan comparison only. Compare the first dense FFN during prompt prefill on H14 (64-row tiles, retry with 8 on allocation failure) or Vulkan (with OXE_LLM_VULKAN=on), then decode on CPU. Approximate, never used for server requests or shared KV. | experiment |
| `OXE_LLM_VULKAN` | model/src/engine/vulkan.rs | `off` (default), `auto`, `on` | Isolated llm-vulkan generator only. On requests approximate resident Vulkan FFNs. Auto stays on CPU pending bitwise and throughput qualification. The server never reads this switch. | tuning |
| `OXI_IDLE_SPIN_US` | image-flow/src/bin/oxi.rs | microseconds; unset or unparsable: 200 | idle spin of the `oxi` thread pool before sleeping | tuning |
| `OXI_NPU_STATS` | image-flow/src/bin/oxi.rs, image-dit/src/fast_model.rs | `1` enables | accelerator counts non-finite values and the largest absolute value | tuning |
| `OXI_NPU_AUDIT` | image-flow/src/bin/oxi.rs | `1` enables (with `--npu`) | accelerator keeps the accuracy audit | tuning |
| `OXI_PERTURB_ULP` | image-flow/src/bin/oxi.rs | integer N; unset or unparsable: off | moves the token embeddings by up to N ulps (self-noise control) | experiment |
| `OXI_FIXTURE_THREADS` | image-dit/src/prod_model_fixture.rs | integer; default 12 | thread count of the production-shape fixtures (ignored tests) | test |
| `OXI_DIT_FIXTURE_4608` | image-dit/src/prod_fixture.rs | set (any value) | adds the 4608-token case to the block fixture | test |
| `OXI_DIT_TOKENS` | image-dit/src/prod_model_fixture.rs | comma-separated counts; default `1536,4608` | token counts of the model-linears fixture | test |
| `OXI_DIT_DOUBLE` | image-dit/src/prod_model_fixture.rs | integer; default 1 | double blocks of the fixture model | test |
| `OXI_DIT_SINGLE` | image-dit/src/prod_model_fixture.rs | integer; default 1 | single blocks of the fixture model | test |
| `OXI_DIT_REPS` | image-dit/src/prod_model_fixture.rs | integer; default 4 | repetitions of the fixture | test |
| `OXI_DIT_CHUNK` | image-dit/src/prod_model_fixture.rs | integer; default 256 | chunk size of the fixture config | test |
| `OXI_DIT_TUNE` | image-dit/src/prod_model_fixture.rs | `;`-separated `unit_batch,plain_batch,plain_rows`; unset: one default variant | linear tuning variants compared by the fixture | test |

## Other names read outside tests

Not `OX*` names, so the scan test does not check these rows.

| Name | Read in | Values and default | What it does | Class |
|---|---|---|---|---|
| `XDG_CACHE_HOME` | model/src/weights.rs, image-flow/src/cond_cache.rs | directory; unset: `$HOME/.cache` | base of the weight and conditioning caches | option |
| `HOME` | several crates | directory | home directory for default cache and model paths | option |

## Build scripts

Names a `build.rs` reads, or sets with `cargo:rustc-env` for the crate to read with `env!` or `option_env!`.

| Name | Read in | Values and default | What it does | Class |
|---|---|---|---|---|
| `OXF_GGML_PROD` | qwen4exp/build.rs | directory; default `$HOME/.cache/local-ai/snapdragon-engine/ggml-prod` | location of the production ggml archives (build panics if `lib/libggml-cpu.a` is missing) | build |
| `OXE_GIT_COMMIT` | oxe-cli/build.rs, qwen4exp/build.rs | set by those scripts: short commit, `-dirty` suffix | engine commit recorded in reports and receipts | build |
| `OXE_ASM_KERNELS` | kernels-sys/build.rs, qwen4exp/build.rs | `off` selects intrinsics, otherwise enabled | Build-time switch for all hand-scheduled AArch64 assembly kernels (`Q4_K`/`Q6_K`/`Q3_K`/`Q5_K`/`Q8_0`/`IQ4_XS`/`IQ3_*`/attention/GDN/QSA/drafter) on little-endian AArch64 Linux and macOS, including Qwen4 Mach-O kernels. Wave 3 GDN, QSA and draft loops, [Wave 4 fused RMSNorm, SwiGLU, RoPE, router and recurrent gates](asm-wave4.md), Wave 4C sampling and the Wave 6 Rust GEMV dispatch also check `off` at first use. Rebuild with `off` to disable all waves, including shared KV attention and four-row activation packing. | build |
| `OXE_KERNEL_CFLAGS` | kernels-sys/src/lib.rs | set by `kernels-sys/build.rs` | compile flags of the C/C++ kernels, recorded in reports | build |
| `OXE_INT8_GEMM_CFLAGS` | int8-gemm/src/lib.rs | set by `int8-gemm/build.rs` | compile flags of the int8 GEMM kernels, recorded in reports | build |
| `OXF_KERNEL_CFLAGS` | qwen4exp/src/lib.rs | set by `qwen4exp/build.rs` | compile flags of the Flash kernels, recorded in receipts | build |
| `OXF_GGML_PROD_CPU_SHA` | qwen4exp/src/lib.rs | set by `qwen4exp/build.rs` (aarch64 only) | SHA-256 of the production ggml CPU archive, carried by Flash receipts | build |

## Tests and benches

Read only by tests, ignored tests and benches, never by a serving process.

| Name | Read in | Values and default | What it does | Class |
|---|---|---|---|---|
| `OXE_TEST_CTX` | server/src/qwen4_engine.rs | tokens, default 4096 | Qwen4 test context window | test |
| `OXE_TEST_NGEN` | server/src/qwen4_engine.rs | tokens, default 64 | Qwen4 test generation length | test |
| `OXE_SKIP_PLAIN` | server/src/qwen4_engine.rs | `1` to skip, unset by default | skip the plain comparison in the Qwen4 test | test |
| `OXE_TEST_THREADS` | server/src/qwen4_engine.rs, model/src/dflash.rs | integer, default 8 | worker count for Qwen4 and DSpark tests | test |
| `OXE_TEST_TARGET_GGUF` | model/src/dflash.rs | path, default MiniCPM5 Q4_K_M fixture | target weights for the DSpark test | test |
| `OXE_TEST_DSPARK_GGUF` | model/src/dflash.rs | path, default MiniCPM5 DSpark fixture | draft weights for the DSpark test | test |
| `OXE_TEST_N_GEN` | model/src/dflash.rs | tokens, default 96 | DSpark test generation length | test |
| `OXE_SCHED_EPIPE_CHILD` | sched/src/tests_cli.rs | internal `hook` or `none`, unset in parent | select the broken-pipe test child behavior | test |
| `OXI_NOISE_DUMPS` | image-flow/src/noise.rs | directory, default local imageflow fixture tree | sd-cli noise reference dumps for bitwise comparison | test |
| `OXI_PE_HANDOFFS` | image-flow/src/pe.rs | colon-separated directories, required for the ignored test | reference handoffs for positional embedding checks | test |
| `OXI_VAE_FIXTURE_1024` | image-vae/src/decoder.rs, image-vae/tests/prod_shape.rs | unset by default, set to `1` for both tests | enable the 1024-pixel fixture | test |
| `OXI_VAE_REPS` | image-vae/tests/prod_shape.rs | integer, default 2 | timed repetitions per decoder variant | test |
| `OXI_VAE_ARMS` | image-vae/tests/prod_shape.rs | comma-separated indices, default all | select decoder variants | test |
| `OXI_PEAK_THREADS` | int8-gemm/src/tests.rs | integer, default 12 | workers for the INT8 peak benchmark | test |
| `OXI_PEAK_SCALE` | int8-gemm/src/tests.rs | multiplier, default 1 | scale work per benchmark case | test |
| `OXI_PEAK_CASES` | int8-gemm/src/tests.rs | comma-separated indices, default all | select INT8 benchmark cases | test |
| `OXE_DECPB_LAYERS` | kernels-sys/tests/dec_pb_kbench.rs | integer, default 4 | decode benchmark layer count | test |
| `OXE_DECPB_NATT` | kernels-sys/tests/dec_pb_kbench.rs | integer, default 10 | attention layer count | test |
| `OXE_DECPB_NCTX` | kernels-sys/tests/dec_pb_kbench.rs | tokens, default 65536 | context capacity | test |
| `OXE_DECPB_PB` | kernels-sys/tests/dec_pb_kbench.rs | list, default `256,512,1024` | decode partition sizes | test |
| `OXE_DECPB_POS` | kernels-sys/tests/dec_pb_kbench.rs | list, default `16384,32768,49152,65536` | decode positions | test |
| `OXE_DECPB_REPS` | kernels-sys/tests/dec_pb_kbench.rs | integer, default 8 | benchmark repetitions | test |
| `OXE_DECPB_THREADS` | kernels-sys/tests/dec_pb_kbench.rs | list, default `8` | worker counts | test |
| `OXE_PFBENCH_THREADS` | model/tests/pfattn_kbench.rs | integer, default 12 | prefill attention benchmark workers | test |
| `OXE_PFBENCH_CPUS` | model/tests/pfattn_kbench.rs | CPU list, automatic by default | pin benchmark workers | test |
| `OXE_PFBENCH_DEPTH` | model/tests/pfattn_kbench.rs | token counts, default `32768,65536,131072` or first two for PFG | cached prefix lengths | test |
| `OXE_PFBENCH_APPEND` | model/tests/pfattn_kbench.rs | token counts, default `512,2048,8192` or `2048` for PFG | appended prompt lengths | test |
| `OXE_PFBENCH_BLOCKS` | model/tests/pfattn_kbench.rs | integer, default 24 | sampled PFG blocks | test |
| `OXE_PFBENCH_UNITS` | model/tests/pfattn_kbench.rs | integer, default 96 | sampled append units | test |
| `OXE_PFBENCH_REPS` | model/tests/pfattn_kbench.rs | integer, default 3 | benchmark repetitions | test |
| `OXE_PFBENCH_OLD` | model/tests/pfattn_kbench.rs | `0` to disable, enabled by default | include the tiled baseline | test |
| `OXE_PFBENCH_FA2X` | model/tests/pfattn_kbench.rs | `0` to disable, enabled by default | include FA2X in the PFG comparison | test |
| `OXE_PFBENCH_X` | model/tests/pfattn_kbench.rs | comma-separated `fold:ch`, default `8:128,16:128,8:256` | FA2X parameter sweep | test |
| `OXE_PFBENCH_G` | model/tests/pfattn_kbench.rs | comma-separated `fq:fp:ch:tb:mk`, default built-in sweep | PFG tile and microkernel choices | test |
| `OXE_MODEL_QWEN4` | server/src/tests_qwen4_strict_gate.rs, server/src/qwen4_engine.rs | path to the first target GGUF shard | Qwen4 real-model parity tests | test |
| `OXE_TEST_QWEN4_REPLAY` | server/src/tests_qwen4_strict_gate.rs | internal JSON tuple of ubatch, speculative flag and full-logit flag | passed by the Qwen4 replay parent to one child only | test |
| `OXE_TEST_MODEL` | server/src/tests.rs | path to a model GGUF | model for server tests that need one | test |
| `OXE_TEST_DRAFT` | server/src/tests_horizon.rs | path to matching DSpark or DFlash2 GGUF | draft for the ignored paired strict decode tests with `OXE_TEST_MODEL` | test |
| `OXE_TEST_CPUS` | server/src/tests.rs | CPU list; default `0-7` | CPUs for those server tests | test |
| `OXE_TEST_MTP` | server/src/tests.rs | integer; unset or unparsable: 0 | MTP draft depth used by one server test | test |
| `OXE_MODEL_QWEN36` | gguf/src/tests.rs | path | Qwen3.6 GGUF compared with the fixture in the reader test | test |
| `OXE_MODEL_ORNITH` | gguf/src/tests.rs | path | Ornith GGUF compared with the fixture in the reader test | test |
| `OXE_TOKENIZER_GGUF` | tokenizer/src/tests.rs | path; default the production Ornith model | model GGUF whose vocabulary the tokenizer tests use | test |
| `OXE_MINI_OUT` | model/src/tests.rs | path | where the ignored test `mini_gguf_write_for_cli` writes the synthetic mini model | test |
| `OXE_NPU_TEST_GGUF` | server/src/oxe_engine.rs | path to a synthetic mini GGUF | NPU emulation state-identity test (feature `npu-prefill`, ignored) | test |
| `OXE_FUZZ_RECORDING` | chat/src/tests.rs | path to a `session_replay` JSONL | replays a recorded session through the parser | test |
| `OXE_NUMERICS_GOLDEN_UNLISTED` | model/src/tests/longctx.rs | `print` | numerics golden test prints instead of failing on a kernel path that is not allowlisted | test |
| `OXE_SCHED_PANIC_CHILD` | sched/src/tests.rs | `caller` or `worker` | child process of the pool abort test: which thread panics | test |
| `OXE_KBENCH_THREADS` | kernels-sys/tests/kv_kbench.rs | integer or list (default 8 / `1,8` per bench) | thread count of the kernel benches | test |
| `OXN_W13A_DUMP_REF` | oxn/src/device.rs | set (any value); unset: off | ignored Wave 13A live-silicon parity test writes per-shape FP16 reference outputs to `/tmp/wave12b_ref_<label>.bin` | test |
| `OXN_W13A_CHECK_REF` | oxn/src/device.rs | set (any value); unset: off | ignored Wave 13A live-silicon parity test compares DSP outputs against `/tmp/wave12b_ref_<label>.bin` (`cos >= 0.99999`) | test |
| `OXE_KBENCH_REPS` | kernels-sys/tests/kv_kbench.rs | integer (default 5 / 40 / 30 per bench) | repetitions of the kernel benches | test |
| `OXE_KBENCH_CPUS` | model/tests/fattn_kbench.rs | CPU list | CPUs of the kernel benches | test |
| `OXE_KBENCH_CASES` | kernels-sys/tests/vl_kbench.rs | case list | cases of the kernel benches | test |
| `OXE_KBENCH_LAYERS` | model/tests/fattn_kbench.rs | integer | layer count of the attention bench | test |
| `OXE_KBENCH_CTX` | model/tests/fattn_kbench.rs | integer | context length of the attention bench | test |
| `OXE_KBENCH_CH` | model/tests/fattn_kbench.rs | integer | chunk size of the attention bench | test |

### Constrained JSON projection

| Variable | Source | Values | Purpose | Status |
|---|---|---|---|---|
| `OXE_CONSTRAINED_TREE` | server/src/json_ff.rs | `auto` (default), `on`, `off` | Auto and on enable legal-row projection and up to 16 provisional lanes for strict JSON Schema decoding with JSON fast-forward. Off retains full-head masking. Unsupported engines fall back. | experiment |
| `OXE_CONSTRAINED_ROWS` | server/src/json_ff.rs | 0–2048 (default 2048) | Maximum legal set size per decision. Zero disables projection. Unrestricted string bodies use full logits. | experiment |

### Experimental Qwen4-35B fast decode (1 + 3)

| Variable | Source | Values | Purpose | Status |
|---|---|---|---|---|
| `OXE_FAST_DENSE_OXW` | model/src/load.rs | immutable OXW1 path, unset by default | Verify every source shard and reserve an additional resident arena (2 GiB cap). Only fast decode selects these projections. | experiment |
| `OXE_FAST_DENSE_DELTA` | server/src/qwen4_engine.rs | 0–0.35 logits, default 0.20 | Read at fast mode selection. Zero disables greedy relaxation. Gap12 cutoff 1.0. Both tokens must pass syntax locks. Both MoE pruning thresholds remain zero. | experiment |

Build with `oxw compile-fast-dense --profile q4k MODEL.gguf NEW.oxw` (or `q6k`).
Use the first shard. The printed SHA-256 identifies the source, target and
hashed directory. Keep all files immutable until shutdown. Strict prefill
and strict decode always select source tensors. Enable the experimental
alias explicitly with `--fast-alias demo:fast` and request it by name.
These sweep defaults await live qualification.
