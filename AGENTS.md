# `oxe` Code Review & Engineering Guidelines (`AGENTS.md`)

`oxe` is a high-throughput Linux `aarch64` inference engine targeting Snapdragon X1/X2 laptops and mini-PCs (Oryon CPU + Hexagon v73/v81 HMX NPU + Adreno Vulkan GPU).

## Review Priorities (Highest Signal First)

### 1. Strict-Mode (`:strict`) Exactness & KV Isolation (P0)
- **Strict mode is the default and must remain 100% lossless:**
  - Greedy speculative decoding (`DFlash2`, `DSpark`, `SAM-15`, `WorkspaceSam`, `Ouroboros`, `TokenRecycler`) must never alter the verified target token on `:strict`.
  - Sampled speculative decoding (`T > 0`) must preserve the exact target distribution via Leviathan rejection sampling (`min(1, p_target/q_draft)` + normalized residual resample).
  - Prompt prefill always runs under `FastMode::Strict`, even on `:fast` / `:turbo` requests.
  - On Apple Silicon macOS, resident Metal prefill with FP32 accumulation is a strict backend. Check speculative outputs against plain decoding on the same backend, including replay and cache isolation. Assess cross-backend rounding using finite full-vocabulary logits and KL against independent FP32 and llama.cpp Metal references. CPU top-1 agreement alone cannot establish accuracy.
  - Keep CPU and resident prefill identities distinct in disk state and prefix keys, including the KV layout. Require the numerical, exactness, isolation and live performance gates before enabling a model by default.
- **Apple Silicon strict prefill on macOS** uses FP32 accumulation in the supported resident Metal graphs. Verify lossless speculation against plain decoding with the same backend, KV layout and prompt schedule. Compare full logits to independent FP32 and llama.cpp references for numerical quality. Differences in CPU top-1 alone do not establish which backend is more accurate. Keep persisted state separate by backend and preserve the CPU tail boundaries after a reusable system anchor.
- **`fast_taint_pos` isolation:**
  - Switching `:fast` / `:turbo` -> `:strict` on the same resident engine must clamp prefix reuse to `<= fast_taint_pos`, never leaking fast-decoded KV into strict completions.
  - Disk `StateStore` / `PrefixStore` must never persist KV past `fast_taint_pos`.

### 2. Two-Sided Control & Syntax Locks in `:fast` / `:turbo` (P0)
- Any relaxed speculative acceptance check (in both C++ Two-Wave `Head` and Rust tree/linear verify walks) MUST guard **both** `pred` (target winner) and `cand` (draft candidate): never relax *out of* OR *into* a hard-locked token (`EOS`/`EOG`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, digits `0–9`, logic/comparison operators `= < > ! & |`, and logical/control keywords `not`/`no`/`never`/`true`/`false`/`null`/`none`/`return`/`break`). High-frequency prose/code punctuation/delimiters and identifiers use `TOKEN_LOCK_TIGHT` (`0.35×` margin).
- Dynamic MoE pruning must guard against zero-weight / `NaN` combines (`if (wj == 0.0f) continue;`), preserve edge layers, renormalize surviving weights, and never fire on prompt prefill (`nt > 16`).

### 3. Memory, `MemorySwapMax=0` OOM, CMA & FastRPC Safety (P0)
- `oxe-server` runs under `MemorySwapMax=0` on 16–32 GiB shared-RAM hosts. Flag unbounded heap allocations, C/C++ stack bloat in hot loops, or missing memory-budget checks.
- **FastRPC / Hexagon CDSP safety:**
  - Never escalate directly to `SIGKILL` without `SIGTERM` + clean shutdown grace on FastRPC-holding processes (kernel `dma_buf` / CMA leak risk).
  - Respect `oxn::MAX_SLOTS - 1` slot headroom so hot-expert slabs never starve `OXN_OP_BATCH` command buffers.
  - `npu/oxn/dsp/` T0 driver functions must emit zero HVX instructions when active pool workers own all hardware HVX units (`qurt_hvx_get_units()`).
- Flag any new `unsafe`, C/C++ FFI, pointer arithmetic, or integer-size truncation/overflow on untrusted GGUF shapes, token counts, or offsets (see [SECURITY.md](SECURITY.md) and [docs/threat-model.md](docs/threat-model.md)).

### 4. BYO-SDK Legal Boundary & Repo Hygiene (P0)
- **Zero Qualcomm SDK material in the repository:** no Qualcomm headers, IDL, stubs, `fastrpc_shell_unsigned_3`, or compiled `liboxn_skel_*.so` (`python3 -I tools/ci/scan_tree.py` must pass with 0 findings).
- Every `OXE_*` / `OXN_*` environment variable read in code must be documented in `docs/ENVIRONMENT.md` (`cargo test --locked -p gguf --test env_documented`).
- Do not touch existing `crates/oxn` `Atomic::fetch_update` deprecation warnings (CI may build with an older Rust toolchain).

### 5. Website Showcase & Benchmark Publication (Issue #67)
- `docs/website-showcase.md` is the editorial and benchmark source of truth synced to `https://oxstack.eu/oxe`.
- Whenever a release produces new verified end-to-end benchmarks suitable for publication, update `docs/website-showcase.md` alongside `README.md` and its immutable evidence link (commit-pinned `README.md` or tagged release artifact).
- Lead the homepage and hero with one capability a user can act on. Name the supported hardware and platform, give one evidence-backed proof point, and offer a setup or benchmark link. Keep kernel names, flags, extra numbers, and release chronology in the methodology or README.
- For the speed charts, use whole-prompt prefill (`tok/s`) and sustained decode (`tok/s`), plus wall-clock TTFT (`ms` or `s`) when useful. Preserve the exact measured release, hardware, model/quantization, prompt/output sizes, cache state, strict-mode correctness checks, and clearly label `:fast`/`:turbo` trade-offs, warm-edit reuse, or single-chunk peaks.
- Publish long-context RAM comparisons in the optional `memoryComparison` object inside the showcase’s `oxe-benchmarks` block. Use the same model, weight quantization, and context for all rows. Include the baseline engine and cache configuration, numerical GiB ranges, whether each range is reported or estimated, the device capacity in GiB, and an immutable evidence link. Give the resident cache its own MiB value. Record SSD usage when available. State what each figure includes and calculate any percentages or ratios from comparable values shown on the page.
- Use “1M-token context” for the validated context configuration. Claim a 1M-token prompt only when linked end-to-end evidence reports the actual input token count and successful generation. State which path and workload each correctness result verifies.
- Publish 16 GiB and 32 GiB recommendations in `hardwareTiers`. Preserve the memory and hardware sections and the group and RAM badge fields when updating the release charts. Give each chart a buyer intent group and a RAM badge that describes the measured configuration. Record a model RAM bar only when its reported engine peak or range and the workload behind it are available. Keep accelerator modes, resident versus streamed weights, X Elite versus X Plus, and 1M context-cache RAM versus 1M total engine RAM distinct. Label measurements from an unmerged build as preview results, with a pinned commit, until the release lands.
- Review the rendered homepage and showcase on desktop and mobile before release. A reader should be able to spot the main benefit, the comparison baseline, and how to try it without reading a changelog.

### 6. Snapdragon X Silicon Reality (Avoid False Positives)
- Focus performance feedback on genuine wasted DRAM reads, redundant barriers, operator overhead, or regression risks.
- Previously measured silicon dead-ends (do not re-suggest without a new structural mechanism):
  - Offloading `DFlash2`/`DSpark` drafting to Hexagon HMX (`7/32` tile waste + FastRPC breaks is slower than CPU `Q4_K`/`Q2_K` hot-vocab drafting).
  - In-VTCM `Q4_K` INT8 HMX MoE (`sc * q` needs 10 bits -> 2 weight passes, net 0–3% over FP16).
  - Keeping `OXN_OP_HMXCLK(1)` best-effort (older firmwares may ignore it; must never latch `h->failed`).
