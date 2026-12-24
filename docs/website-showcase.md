# oxe

## Homepage
### Code locally on Snapdragon and Mac
With **oxe v0.9.9**, MiniCPM5 handled warm edits at **41.58×** the throughput of llama.cpp v1.2.0 on Snapdragon X Elite Linux. On Apple M4 Pro, Qwen4 reached **3.49×** on Metal. Run either model in OXE Arcade.

[Explore oxe](/oxe)

## Hero
### Run coding models locally
With oxe v0.9.9 on Snapdragon X Elite Linux, MiniCPM5 uses Hexagon v73 for prefill and Oryon for decoding. Strict warm edits reached **41.58×** the throughput of llama.cpp v1.2.0 on 11 cores. On Apple M4 Pro, Qwen4 reached **3.49×** with Metal. Get started on Mac with OXE Arcade.

- [Compare results](#benchmarks)
- [Get Arcade for Mac](https://github.com/oxstack/oxe/releases/latest/download/OXE-Arcade-darwin-aarch64.dmg)
- [Linux & CLI](#quickstart)

## Benchmarks
### oxe vs llama.cpp v1.2.0

Each card compares tokens per second against an archived **llama.cpp v1.2.0** run on the same chip and model. Warm edits repeat a prompt with cached tokens. Each card identifies the measured oxe release. Archived multipliers can differ slightly from ratios of rounded rates.

- [Snapdragon X Elite](https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md) · MiniCPM5 ran with 16K context. Hexagon handled isolated prefill, while strict decode used 11 fixed Oryon cores. W4A8 trades accuracy for speed. The fully resident **v0.9.4** Qwen4 run reached **127.46 vs 2.18 tok/s** on warm edits. Under memory pressure v0.9.9 held 133 of 256 experts and reached **35.58 tok/s**.
- [Apple M4 Pro](https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md) · Qwen4 uses the default Metal settings. The chip charts also show opt-in tiles. MiniCPM5 has no published llama.cpp measurement on this chip.
- Earlier runs cover [unified MiniCPM5](https://github.com/oxstack/oxe/blob/v0.9.7/docs/lab-notes/V097-SNAPDRAGON-X-ELITE.md), [fully resident Qwen4](https://github.com/oxstack/oxe/blob/a4fc9d89fa1e7841c9af5f4c2d5e2c5cecfa0de6/docs/lab-notes/V094-SNAPDRAGON-X-ELITE.md), Nanbeige and Apple M2.

| Hardware and model | Engine | 4K prefill | Prose | Code | Cold edit | Warm edit | Sampled |
|---|---|---:|---:|---:|---:|---:|---:|
| **Snapdragon X Elite** · Qwen4-35B-A3B UD-Q4_K_S | **oxe v0.9.4** | **389.81** (6.83×) | **36.09** (16.63×) | **42.03** (19.02×) | **97.27** (44.62×) | **127.46** (58.47×) | **42.39** (19.09×) |
| *Linux · 32 GiB · Hexagon v73 HMX* | llama.cpp v1.2.0 | 57.11 | 2.17 | 2.21 | 2.18 | 2.18 | 2.22 |
| **Snapdragon X Elite** · MiniCPM5-15B-A2.5B Q4_K_M | **oxe v0.9.9 :strict** | **516.26** (5.09×) | **59.73** (12.50×) | **60.50** (12.25×) | **56.33** (12.06×) | **194.19** (41.58×) | — |
| *Linux · 32 GiB · 16K · Hexagon prefill · 11-core Oryon decode* | llama.cpp v1.2.0 | 101.34 | 4.78 | 4.94 | 4.67 | 4.67 | — |
| **Snapdragon X Elite** · MiniCPM5-15B-A2.5B Q4_K_M | **oxe v0.9.7 preview** | **667.83** (6.59×) | **57.08** (11.94×) | **59.50** (12.04×) | **100.74** (21.57×) | **172.91** (37.03×) | — |
| *Linux · 32 GiB · Hexagon v73 HMX · :strict* | llama.cpp v1.2.0 | 101.34 | 4.78 | 4.94 | 4.67 | 4.67 | — |
| **Snapdragon X Elite** · MiniCPM5-15B-A2.5B Q4_K_M (`:fast` W4A8) | **oxe v0.9.9 :fast** | **813.46** (8.03×) | — | — | — | — | — |
| *Linux · 32 GiB · Hexagon v73 HMX · W4A8 · 16K · lossy* | llama.cpp v1.2.0 | 101.34 | — | — | — | — | — |
| **Snapdragon X Elite** · Nanbeige4.3-3B Q6_K | **oxe v0.9.1 preview** | **263.00** (5.27×) | **27.09** (5.04×) | **19.83** (3.77×) | **43.37** (9.29×) | **77.59** (16.66×) | — |
| *Linux · 32 GiB · Hexagon v73 HMX* | llama.cpp v1.2.0 | 49.94 | 5.38 | 5.26 | 4.67 | 4.66 | — |
| **Apple M4 Pro** · Qwen4-35B-A3B UD-Q4_K_S | **oxe v0.9.9** | **712.29** (1.35×) | **70.17** (1.60×) | **80.20** (1.84×) | **129.00** (2.95×) | **152.03** (3.49×) | **77.68** (1.78×) |
| *macOS · 48 GiB · Metal* | llama.cpp v1.2.0 | 528.09 | 43.74 | 43.62 | 43.76 | 43.54 | 43.73 |
| **Apple M2** · MiniCPM5-15B-A2.5B Q4_K_M | **oxe v0.9.1 preview** | **94.43** (2.42×) | **14.79** (1.31×) | **18.95** (1.49×) | **13.22** (1.60×) | **73.77** (4.32×) | — |
| *Omarchy Linux · 16 GiB* | llama.cpp v1.2.0 | 39.07 | 11.29 | 12.74 | 8.24 | 17.09 | — |
| **Apple M2** · Nanbeige4.3-3B Q6_K | **oxe v0.9.1 preview** | **45.98** (1.79×) | **9.01** (1.30×) | **17.44** (2.40×) | **9.45** (1.40×) | **37.77** (5.55×) | — |
| *Omarchy Linux · 16 GiB* | llama.cpp v1.2.0 | 25.70 | 6.95 | 7.27 | 6.76 | 6.80 | — |

### Apple M4 Pro · MiniCPM5 Metal, Batched Qwen4 & Resident Klein 1024² (v0.9.9)

Fresh **v0.9.9** physical Apple M4 Pro measurements ([full lab note](https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md)). All MiniCPM5 runs are lossless `:strict` with **5,888/5,888** exact tokens, **40/40** greedy digests, and **0 B** Metal growth.

| Apple M4 Pro configuration | 4K prefill | Prose | Code | Cold edit | Warm edit | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5-15B-A2.5B Q4_K_M · Metal plain (`:strict`) | **997.97** | **85.82** | **84.90** | 82.03 | 82.02 | 9.14 GiB |
| MiniCPM5-15B-A2.5B Q4_K_M · Metal + DSpark (`:strict`) | 975.35 | 74.93 | 79.92 | **140.05** (+70.7%) | **185.68** (+126.4%) | 10.02 GiB |

### Apple M4 Pro · Batched Qwen4 and Klein 1024²

| Metal test | Workload | Default | Optimized |
|---|---|---:|---:|
| Batched Qwen4 · strict | 4 synthetic streams · aggregate | 97.46 tok/s | 104.27 tok/s |
| Batched Qwen4 · strict | 8 synthetic streams · aggregate | 102.00 tok/s | 106.45 tok/s |
| Klein 1024² · synthetic replay | Four DiT steps | 116.370 s | 32.106 s |
| Klein 1024² · synthetic replay | Warm VAE decode | 4.212 s | 2.439 s |

Qwen4 used `OXE_METAL_BATCH_QSA=1` for the optimized runs. Klein timings measure individual components with synthetic inputs. Full prompt-to-image time remains unmeasured.

### What’s new in v0.9.9

- **Apple Silicon Metal — MiniCPM5 + DSpark, Batched Qwen4, Nano Resident Graph & Resident Klein `1024²`:** Opt-in resident Metal MiniCPM5 reaches **997.97 tok/s** 4K prefill (**85.82** Prose plain, **140.05** Cold edit / **185.68** Warm edit with DSpark, persistent draft bindings `-36.8%`, 5,888/5,888 exact tokens, 0 B growth; [#685](https://github.com/oxstack/oxe/pull/685)). Qwen4 Metal adds fused expert norms, shape-gated attention tiles (`OXE_METAL_STEP_TILES=1` reaches **76.91** Prose / **82.19** Code / **136.41** Cold edit / **729.39** 16K prefill), and batched strict Metal (`B=4` **104.27** / `B=8` **106.45** aggregate tok/s with `OXE_METAL_BATCH_QSA=1`; [#676](https://github.com/oxstack/oxe/pull/676), [#679](https://github.com/oxstack/oxe/pull/679), [#696](https://github.com/oxstack/oxe/pull/696)). Also ships Nano-95B resident Metal graph (`-41%` M=7, 0 B alloc) with opt-in Spectral W1 & sparse OXMX4Z W2 ([#683](https://github.com/oxstack/oxe/pull/683), [#687](https://github.com/oxstack/oxe/pull/687)), Apple Silicon FITQ2 Metal heads & accelerated ordered ARM64 QSA ([#664](https://github.com/oxstack/oxe/pull/664), [#693](https://github.com/oxstack/oxe/pull/693)), and Resident Klein `1024²` Metal DiT (`3.62×`) + FP16 Winograd VAE (`1.73×`) engineering replay ([#694](https://github.com/oxstack/oxe/pull/694), [v0.9.9 M4 Pro lab note](https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md)).
- **Snapdragon X Elite & X Plus — Hexagon v73 Ring Dispatch, VTCM Supergraph, Bare-Metal ARM64 `.S` & Adreno FQ6:** Fresh physical Snapdragon X Elite runs reach **813.46 tok/s** (`8.03×` vs llama.cpp, `+7.0%` vs v0.9.7, 27 active layers) on MiniCPM5 `:fast` W4A8 4K prefill and **194.19 tok/s** (`41.58×`, **59.73** Prose, **60.50** Code) on fixed 11-core `:strict` warm edits with **57/57** strict greedy parity, **0 B** swap, and **0 B** net CMA loss ([v0.9.9 X Elite lab note](https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md)). Under the hood, v0.9.9 lands Hexagon v73 doorbell ring dispatch (`3.78×` Nano ring / `2.67×` batched auxiliary FastRPC), VTCM supergraph + fused W8A8 RMS+Quant, 4-worker HVX/HMX VAE ResBlocks, dual-bank `O_DIRECT` + `io_uring` registered bounce reads, bare-metal ARM64 `.S` zero-copy Spectral W1 (`1.86×` R8), 4-pointer `MXFP4`, ARM64 batch dispatch & I8MM tiles (`0/45` regressions on X Elite), and Adreno FQ6 + packed KV8 + split greedy overlap ([#660](https://github.com/oxstack/oxe/pull/660)–[#662](https://github.com/oxstack/oxe/pull/662), [#666](https://github.com/oxstack/oxe/pull/666), [#669](https://github.com/oxstack/oxe/pull/669), [#670](https://github.com/oxstack/oxe/pull/670), [#673](https://github.com/oxstack/oxe/pull/673), [#686](https://github.com/oxstack/oxe/pull/686), [#688](https://github.com/oxstack/oxe/pull/688), [#690](https://github.com/oxstack/oxe/pull/690), [#692](https://github.com/oxstack/oxe/pull/692), [#695](https://github.com/oxstack/oxe/pull/695)).
- **FITQ 2.0 End-to-End Multi-Silicon Stack:** Native FITQ 2.0 discovery, verified pulls, memory-aware admission, and accelerated execution across ARM64 A8 trellis / 8-row strips, Hexagon v73 HMX/HVX mixed-code VTCM expert fusion, Adreno Vulkan packed mixed dots, and Apple Silicon Metal heads ([#602](https://github.com/oxstack/oxe/pull/602)–[#633](https://github.com/oxstack/oxe/pull/633), [#659](https://github.com/oxstack/oxe/pull/659), [#664](https://github.com/oxstack/oxe/pull/664), [#693](https://github.com/oxstack/oxe/pull/693)).
- **Universal Zero-Loss Speculation, Execution Spine & Control Plane:** Unified `oxe-core` execution spine, `CriticalPathLedger`, `/_control/v1/decisions` ring buffer & `oxe decisions` CLI, unified `plan.json` routing, zero-drop `oxe serve` env forwarding, hard-bounded SLRU slab pool, lossless KV paging & persistent mesh KV handoff (`WireGroup`), universal speculative series (`VerifyForest`, `TokenHealer`, `DraftPolicy`, dual-order sticky suffix), packed ragged batched verification, and live `Eagle3Graft` 3-tap MTP + `LazyCompanionPool` + multi-sibling Leviathan ([#649](https://github.com/oxstack/oxe/pull/649), [#658](https://github.com/oxstack/oxe/pull/658), [#663](https://github.com/oxstack/oxe/pull/663), [#671](https://github.com/oxstack/oxe/pull/671), [#672](https://github.com/oxstack/oxe/pull/672), [#674](https://github.com/oxstack/oxe/pull/674), [#675](https://github.com/oxstack/oxe/pull/675), [#677](https://github.com/oxstack/oxe/pull/677), [#678](https://github.com/oxstack/oxe/pull/678), [#680](https://github.com/oxstack/oxe/pull/680), [#682](https://github.com/oxstack/oxe/pull/682), [#684](https://github.com/oxstack/oxe/pull/684), [#689](https://github.com/oxstack/oxe/pull/689), [#691](https://github.com/oxstack/oxe/pull/691), [#698](https://github.com/oxstack/oxe/pull/698)).
- **OXE Arcade Desktop & Release Reliability:** Plain-English Exact / Fast / Turbo controls, Playground `Thinking` reasoning-content streaming, live Fleet transport & memory telemetry, `QuitGuard` parallel graceful shutdown of owned engine and fleet services, Linux bundled-install update guard, and a permanent `oxe-arcade-linux-aarch64.tar.gz` latest download alias alongside the signed macOS DMG ([#630](https://github.com/oxstack/oxe/pull/630), [#697](https://github.com/oxstack/oxe/pull/697)).

### What’s new in v0.9.8

- **Linux AArch64 release `oxe` now ships with `npu-device`:** Enables live Hexagon v73 & W4A8/W8A8 capability probing in `oxe serve` / `GET /_control/v1/advertise` so OXE Arcade's **Advertise to Clients** UI and automatic reloadable `:fast` / `:turbo` W4A8 routes work out of the box on Snapdragon X Linux (matching `oxe-server`'s `npu-device` build, and adding `"device:fp16"` parity to the capability probe).

### What’s new in v0.9.7

- **OXE Arcade "Advertise to Clients" UI & Zero-Env Reloadable `:fast` / `:turbo` W4A8:** Choose advertised routes (`:strict`, `:fast`, `:turbo`, `:1m`), client default, context window, prefill mode, CPU placement, and KV mode directly from OXE Arcade's **Models** page (with live `/v1/models` preview and loopback-only `GET`/`PUT /_control/v1/advertise` atomic writes — zero manual JSON or environment variables). On Hexagon v73 MoE hosts, `:fast` / `:turbo` automatically reload into 27-layer W4A8 HMX prefill (**760.40 tok/s** median / **854.66** peak in v0.9.7 preview `298d51e3` on Snapdragon X Elite, **0 B** process DMA-BUF after release, 3/3 real-prompt functional smoke checks; lossy accuracy trade-off vs lossless `:strict`), while `:strict` remains 100% lossless ([PR #597](https://github.com/oxstack/oxe/pull/597), [v0.9.7 preview lab note](https://github.com/oxstack/oxe/blob/v0.9.7/docs/lab-notes/V097-SNAPDRAGON-X-ELITE.md)).
- **Strict MiniCPM5 & DSpark ARM64 `.S` Decode Speedup (`0-ULP`):** Enabled short-phase spin barriers across all 92 DSpark barrier sites, eliminated all silent Wave-12 fallbacks across 180 real MiniCPM5 projection shapes, fixed `OXE_DYNAMIC_TILES` (`plane_head` preservation + hoisted `hrow` Q8_K quantization), fixed `oxe_wide_q4k.S` `ldnp` eviction and `oxe_wave9.S` inner-loop overhead, reduced `plane_head` cross-cluster atomic cadence 8×, and tiled `> 16`-lane `.S` batches cleanly. In v0.9.7 preview `298d51e3`, cuts DSpark draft step **-18.3% to -25.1%** on 12-core Snapdragon X Elite (**+7.7%** ABBA geometric mean across Plain/Prose/Rust/Cold/Warm edit on 11 quiet cores, **100.74** Cold edit / **172.91–180.93** Warm edit, **+20.8%** strict Code on Snapdragon X Plus) with **0-ULP** bitwise parity across 12 full-vocabulary captures (`T=1–16`) and 228/228 DSpark checks ([PR #598](https://github.com/oxstack/oxe/pull/598)).
- **Production Defaults & Platform Saboteur Fixes:** Fixed OXE Arcade's Linux background systemd unit (`MemorySwapMax=0` + `LimitMEMLOCK=infinity`), kept `--oxe-npu-prefill auto` active for self-spec models with DualPipe-ready ubatch sizing, unified `OXE_METAL=on|auto` across MLX / Qwen4 / MiniCPM5 / Nanbeige, removed the 256-token Metal resident prefill cliff on Apple Silicon, fixed Snapdragon 12c CPU pool placement (IRQ-0-free prefill, `verify_phases`, Qwen4/Nemo `(8,8)`/`(6,6)` tiers), enabled `--prefix-cache`/`--state-cache` defaults for Qwen4/Nemo/MLX, fixed Qwen4 `"qwen4"` auto cache tiering, and defaulted NemoChonk `mtp_sampled = true` so Arcade chats speculate out of the box ([PR #599](https://github.com/oxstack/oxe/pull/599)).

### What’s new in v0.9.6

- **MiniCPM5 · Snapdragon X Elite & X Plus 4K Cold Prefill (Multi-PD Hexagon v73 + Coalesced Tails):** Three-PD zero-copy residency (`161/161` resident expert slots/layer), parallel ARM64 `.S` gather/unpack/pack + ordered BF16 router, and coalesced CPU MoE tails (`Strict 92% / min_np=2`, `-68.5%` tail) lift physical 12-core Snapdragon X Elite Strict 4K prefill to **854.34 tok/s peak (834.02 mean) Strict Hybrid** and **603.9 tok/s Strict HMX-only** on Snapdragon X Plus (note: HMX-only and CPU prefill differ numerically across backends). Opt-in experimental `OXN_W4A8_MOE=on` (`100% / min_np=1`, `0 ms` CPU MoE tail across 10/10 runs) reaches **986.08 tok/s peak (940.67 mean)** on Snapdragon X Elite and **741.1 tok/s** on Snapdragon X Plus as a **lossy accuracy trade-off** (measured `KL(strict ‖ W4A8) = 0.153` with changed greedy winners on Snapdragon X Plus; kept opt-in; [PR #573](https://github.com/oxstack/oxe/pull/573), [PR #578](https://github.com/oxstack/oxe/pull/578), [PR #586](https://github.com/oxstack/oxe/pull/586), [PR #590](https://github.com/oxstack/oxe/pull/590), [PR #594](https://github.com/oxstack/oxe/pull/594), [v0.9.6 showdown lab note](https://github.com/oxstack/oxe/blob/v0.9.6/docs/lab-notes/V096-SNAPDRAGON-TSUNAMI-SHOWDOWN.md), [X Plus 3-PD note](https://github.com/oxstack/oxe/blob/v0.9.6/docs/lab-notes/SNAPDRAGON-TSUNAMI-L3-3WAY-PREFILL.md)).
- **MiniCPM5 · Pure Hand-Written ARM64 `.S` Decode, Verify & DSpark (`0-ULP` `:strict`):** Wave 14 multi-thread range fix, `oxe_w13_gu4` / `oxe_cpm5_down` streaming prefetch, `Split-Wave-2` + core-proportional quotas + `epart` `+64 B` L1D anti-alias stride, standalone ARM64 `.S` `Q4_K`/`Q5_K`/`Q6_K` wide verification (`1.069×` `Q4_K` & `1.048×` `Q6_K` release geomean over prior assembly, `+8.6%` live Snapdragon X Plus strict DSpark), seven-lane DSpark `.S` (`Q2_K` `1.84×`, `0-ULP` glibc NEON sigmoid), paired `Q/Gate/K/V` `.S`, and `Q8_0` 4-row router panel partition fix — verified **0-ULP bitwise identical across all 710 MB of full-vocabulary logits (`T=1–16`) and 164/164 speculative runs** ([PR #576](https://github.com/oxstack/oxe/pull/576), [PR #580](https://github.com/oxstack/oxe/pull/580), [PR #585](https://github.com/oxstack/oxe/pull/585), [PR #589](https://github.com/oxstack/oxe/pull/589), [PR #591](https://github.com/oxstack/oxe/pull/591), [PR #592](https://github.com/oxstack/oxe/pull/592), [PR #593](https://github.com/oxstack/oxe/pull/593)).
- **Apple M4 Pro · MiniCPM5 & Qwen4 Native Metal:** Specialized narrow & 3-row Metal `Q4_K`/`Q6_K` panels (`13.73 ms` 4K plain step, `224.7 GB/s` `Q6_K` down, `64/64` exact live GPU DSpark parity), batched Qwen4 private chat heads, async Nano experts (`+17.4%`), and exact `Q6_K` bit-plane screening ([PR #568](https://github.com/oxstack/oxe/pull/568), [PR #571](https://github.com/oxstack/oxe/pull/571), [PR #575](https://github.com/oxstack/oxe/pull/575), [PR #579](https://github.com/oxstack/oxe/pull/579), [PR #588](https://github.com/oxstack/oxe/pull/588)).
- **Cross-Model & Opt-In Tooling:** Quiet IRQ-0-free Qwen4 & Mistral 5 Nano pools + NEON 512-expert routing ([PR #583](https://github.com/oxstack/oxe/pull/583)), `RepoSam` + `PLD+` + Snapdragon clock boost & tmpfiles hygiene ([PR #574](https://github.com/oxstack/oxe/pull/574)), `OXQ3P002` `3-in-3` opt-in `:fast` packing (`-36%` to `-41.5%` kernel latency, [PR #577](https://github.com/oxstack/oxe/pull/577), [PR #582](https://github.com/oxstack/oxe/pull/582)), dynamic FastRPC VTCM lease handoff + `cpm5-dump-l25` teacher capture (`0 B` process DMA-BUF after release, [PR #587](https://github.com/oxstack/oxe/pull/587)), and physical Adreno GQA16 workgroup-indexing fix keeping `OXE_VK_ATTN_F16` safely opt-in ([PR #595](https://github.com/oxstack/oxe/pull/595)).

### What’s new in v0.9.5

- **Live throughput everywhere (any client, any text engine):** `oxe-server` tracks lock-free prefill and decode `tok/s` across serial, fair-sliced, and batched inference and streams live updates over `/_control/v1/events` only when observed (zero background polling when idle/unobserved). Visible in `oxe status`, `oxe status --watch` (`-w`), and **OXE Arcade**'s Home screen + sidebar across all tabs ([PR #557](https://github.com/oxstack/oxe/pull/557)).
- **Unload from RAM (OXE Arcade + CLI + API):** Gracefully unload idle models on demand via `POST /_control/v1/unload`, `oxe unload`, or the **Unload from RAM** button in OXE Arcade (Home and Models) — refuses safely with `409 Conflict` while inference is active, publishes `Empty` over SSE, and keeps the supervisor ready for the next load ([PR #560](https://github.com/oxstack/oxe/pull/560)).
- **Qwen4 head-gated short copies & Linux ARM64 confident-copy shortcut:** Short `3–7` token copies now require first-token agreement with DFlash2 / native MTP before overriding neural drafts, high-confidence (`>= 0.50`) agreeing `3–5` token matches propose up to 7 tokens without poisoning calibration, and the confident-copy shortcut is enabled on fully resident Linux ARM64 alongside Metal ([PR #558](https://github.com/oxstack/oxe/pull/558)).
- **Apple M4 Pro · Qwen4 Metal short-window MoE compaction & projection tiles (opt-in `OXE_METAL_MOE_TILES=1`):** Joint top-8 selection & expert compaction through 8 rows plus specialized 2/3/4/8-row projection tiles — `+2.12%` Prose / `+3.91%` Code / `+7.52%` Cold Edit / `166.8 GB/s` T=4 MoE / `156.2 GB/s` M=8 MoE with 0-ULP parity across all 731 post-prefill rows ([Strike #8 lab note](https://github.com/oxstack/oxe/blob/c6dc493e81567edfffbec322951b29cf442c37f9/docs/lab-notes/QWEN4-M4-STRIKE8.md), prefill look-ahead removed in [`9b21e778`](https://github.com/oxstack/oxe/commit/9b21e778); kept opt-in).

### What’s new in v0.9.4

- **Apple M4 Pro · Qwen4-35B-A3B Native Metal (0-ULP lossless):** Default-ON Strikes #4–#6 ([PR #536](https://github.com/oxstack/oxe/pull/536), [PR #539](https://github.com/oxstack/oxe/pull/539), [Strike #6 lab note](https://github.com/oxstack/oxe/blob/v0.9.4/docs/lab-notes/QWEN4-M4-STRIKE6.md)) lift Metal throughput across four ABBA blocks (21,504 ctx, strict native MTP-3) to **74.87 Prose / 79.91 Code / 120.96 Cold Edit / 152.33 Warm Edit / 727.23 16K prefill tok/s** (`159–162 GB/s` M=4 routed MoE, 0-ULP across 841 plain and 1,132 MTP rows). Opt-in `OXE_METAL_STEP_TILES=1` ([Strike #7 lab note](https://github.com/oxstack/oxe/blob/v0.9.4/docs/lab-notes/QWEN4-M4-STRIKE7.md)) cuts M=6 attention by **83.4%** (`3.784 → 0.627 ms`) for **128.17 Cold Edit** (`+6.93%`) and **155.63 Warm Edit tok/s** (`+3.90%`, 0-ULP; kept opt-in due to a `-1.50%` 12-seed sampling delta).
- **Apple M4 Pro · Mistral 5 Metal DSA + TQ4 & `oxq2h`:** Native Metal DSA + Block-H64 `TQ4` ([PR #541](https://github.com/oxstack/oxe/pull/541)) runs all 8 DSA layers in **10.91 ms at 128K** (`153,600/153,600` exact indices) with **`1.49 GiB` KV at 524K context**. The standalone `crates/oxq2h` Metal backend ([oxq2h README](https://github.com/oxstack/oxe/blob/v0.9.4/crates/oxq2h/README.md), [PR #543](https://github.com/oxstack/oxe/pull/543), [PR #548](https://github.com/oxstack/oxe/pull/548)) reaches **115.69 GB/s** (`OXVQ4-6` `ReLU²`) and **126.59 GB/s** (`Trellis`) with **4.81–9.88×** byte-identical GPU packing (`713K tiles/s` double-buffered `Legacy`, `96/96` bitwise parity vs ARM64).
- **Snapdragon X Elite · 95B Mistral 5 in RAM (`OXQ2H-TITAN`, opt-in `:fast`):** Packs all **14,848 / 14,848** real experts into **20.00 GiB** ([PR #524](https://github.com/oxstack/oxe/pull/524), `22.95 GiB` resident decode RSS, **0 expert misses**, **0 post-first-token storage reads**, 0 B swap, greedy 8K ctx, 128 output tokens, 0 reused KV) — reaching **23.5–24.5 Prose / 24.7–25.0 Code / 65.0–66.2 Warm Edit tok/s** at 10c and **27.04 Plain / 31.30 Code tok/s** at 9c Rayon ([PR #553](https://github.com/oxstack/oxe/pull/553)). Note: v1 `SyAv` `:fast` trades multilingual fidelity (`3/6` vs `4/6` strict `MXFP4` on greedy multilingual checks); [PR #550](https://github.com/oxstack/oxe/pull/550) restores resident `OXQ2H` experts in DMTP drafts, [PR #517](https://github.com/oxstack/oxe/pull/517) adds bare-metal ARM64 `TQ4` KV (`3.76×` RAM cut), [PR #537](https://github.com/oxstack/oxe/pull/537) speeds up 128K DSA (`2.32–4.10×`), and [PR #538](https://github.com/oxstack/oxe/pull/538) adds standalone thin bundles.
- **Snapdragon X Elite · Qwen4-35B-A3B `:strict` & ARM64 ASM:** Full 3-cluster `36 MiB` L2 placement with disjoint I/O ([PR #546](https://github.com/oxstack/oxe/pull/546)) and bounded barrier waits across short decode + MTP entry points ([PR #553](https://github.com/oxstack/oxe/pull/553)) cut Code voluntary context switches **16×** (`~192K → ~11.8K`), reaching **97.27 Cold Edit / 127.46 Warm Edit / 36.09 Prose tok/s** with **40/40** greedy plain parity (`0` divergences). Also ships `OXE_URING_SQPOLL` off by default ([PR #527](https://github.com/oxstack/oxe/pull/527)), `OXE_QWEN4_PLE_PACKED=auto` (`4.3–18.5×` cold PLE, [PR #530](https://github.com/oxstack/oxe/pull/530)), full `T=2..8` shared-weight ARM64 `SDOT`/`SMMLA` verification ([PR #531](https://github.com/oxstack/oxe/pull/531), [PR #533](https://github.com/oxstack/oxe/pull/533), [PR #534](https://github.com/oxstack/oxe/pull/534)), and zero-`SCVTF` ARM64 `TBL/TBX + SDOT` `OXVQ4-6` ([PR #549](https://github.com/oxstack/oxe/pull/549)).
- **Reliability fixes:** Fresh 1-token Qwen4 MTP prompts now route through initial prefill ([PR #551](https://github.com/oxstack/oxe/pull/551)), macOS Metal wake rechecks temporary wired-memory teardown ([PR #551](https://github.com/oxstack/oxe/pull/551)), and Linux `--features npu-prefill` builds stay clean ([PR #552](https://github.com/oxstack/oxe/pull/552)).

### Mistral NemoChonk-Nano-95B-A7B-Preview (v0.9.3 / v0.9.4 · Snapdragon X Elite · 32 GiB)

On the [Linux Snapdragon X Elite preview build](https://github.com/oxstack/oxe/blob/v0.9.3/docs/lab-notes/V093-SNAPDRAGON-X-ELITE-FINAL.md), **`:fast` used 4.72 GiB less peak RAM** and sped up Rust and warm edits. Prose slowed by 3.19%, so `:strict` remains the default. Rates are tok/s within oxe. A dash means no reported measurement.

| Mode | 4K HMX | Prose | Rust code | Prose MTP-3 | Warm edit SAM-24 | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `:strict` · q45_had + MXFP4 | 146.47 | 21.57 | 13.46 | 17.98 | 35.31 | **19.74 GiB** |
| `:fast` · q45_had + OXSTQ2-2.5 STQ-Trellis | — | 20.88 | **21.00 (+56.0%)** | — | **47.23 (+33.8%)** | **15.02 GiB** |
| `:fast` (v0.9.4 opt-in) · `all_q4_head_q5` + OXQ2H-TITAN (14,848/14,848 resident) | — | **24.49** (10c) | **31.30** (9c) | — | **66.24** (10c) | **23.53 GiB** (22.95 decode) |
| `:strict` · checkpoint-exact bf16 dense control | 77.65 | 7.60 | — | — | 12.08 | 19.66 GiB |

Workloads ran greedy decoding at an 8,192-token context with `cache_prompt` disabled (**0 reused KV tokens**, one warmup pass excluded per process): 4K HMX `4,096 → 16`, Prose `35 → 128`, Rust `75 → 128`, and Warm edit SAM-24 `260 → 128` (three passes; one pass for bf16). All nine fast requests recorded **zero warm SSD expert misses** with 0 kB swap, and speculation matched plain decoding within each tested mode (`3/3` MTP-3, `3/3` compact SAM-24, `3/3` fast SAM-24). Changing quantization can change outputs.

### More in v0.9.3

- [Snapdragon X](https://github.com/oxstack/oxe/blob/v0.9.3/docs/lab-notes/V093-SNAPDRAGON-X-ELITE-FINAL.md) recovered Linux huge pages without a reboot, raising Qwen4 coverage from 69.9% to 90.1%. Qwen4 defaults to (8,8,8) on 12-core X Elite and (6,6,6) on 8-core X Plus.
- [Apple M4 Pro](https://github.com/oxstack/oxe/blob/v0.9.3/docs/lab-notes/V093-APPLE-M4-PRO-FINAL.md) peaked at **16.51 GiB** RSS, down a reported 0.85 GiB in the same-day comparison and 3.05 GiB from the historical v0.9.1 peak of 19.56 GiB. Same-day rates were 0.01–1.36% lower.
- Run `oxe status` to inspect the local server.

### v0.9.1 comparison notes

**[Snapdragon X Elite · 12 cores · Linux · 32 GiB · Hexagon v73 HMX](https://github.com/oxstack/oxe/blob/85c667ed98c54acf44a761a53d6a85c70d0e51c0/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md)** · Post-reboot Snapdragon X Elite `961776f6` matched plain oxe on 45/45 greedy requests with 0 B swap. Qwen4 held 256/256 experts per layer and peaked at **21.53 vs 24.26 GiB** server RSS, excluding separate DSP allocations. MiniCPM5 and Nanbeige used 262,144 and 131,072 positions. The [archived llama.cpp CPU runs](https://github.com/oxstack/oxe/blob/6d09d53ef9e952e95dee2e8b54281a08486249b5/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md#text-diagnostics) used 16,384 positions on the same Snapdragon X Elite with matching weights and prompt IDs. That earlier session reported memory pressure after an oxe abort.

**[Apple M4 Pro · macOS · 48 GiB · Metal](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M4-PRO-FINAL.md)** · `8f76eb43` led 7/7 Q4 rates, including **655.86 vs 506.49 tok/s** at 16,320 tokens (1.29×, +64.4% over v0.9.0). Median peak RSS fell by 4.35 GiB to **19.56 vs 23.91 GiB**. Both quants and two agent schedules matched plain replay on 58/58 requests (42 + 16). A [separate Q4 audit](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-M4-PRO-7FOR7-SWEEP.md) measured mean KL of 0.002503 from FP32.

Qwen4 Q3_K_XXS with a Q4 second shard reached **649.45 tok/s** at 16K and **122.83 / 154.54 tok/s** on cold / warm edits (+160.4%, +7.2%, +6.45% vs v0.9.0). No matching llama.cpp Q3 run was available.

**[Apple M2 · Omarchy Linux · 16 GiB](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md)** · `8f76eb43` led 10/10 rates with 780/780 greedy IDs matching plain oxe and 0 B swap. MiniCPM5 median peak anonymous RSS was **574.6 vs 760.5 MiB** (v0.9.0 used 1,322.5 MiB). Nanbeige median peak RSS was **5.710 vs 7.735 GiB**.

**Qwen4 agent turns** · Time to first content, including restore on restart. Lower is faster. Each build ran one pass per size.

| Build | 8K cold | 8K edit | 16K edit | 16K restart |
|---|---:|---:|---:|---:|
| [Snapdragon X Elite `8f76eb43` · partial residency](https://github.com/oxstack/oxe/blob/85c667ed98c54acf44a761a53d6a85c70d0e51c0/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md#historical-qwen4-agent-turns) | 38.8 / 149.3 s | 22.7 / 164.2 s (7.24×) | 41.4 / 342.6 s (8.28×) | 1,590 / 2,494 ms |
| [Snapdragon X Elite `22d9b79c` · 8/8 wins](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-AGENT-TTFT.md) | 44.0 / 165.9 s | 24.2 / 177.3 s (7.33×) | 51.8 / 368.6 s (7.12×) | 689 / 2,326 ms (3.37×) |

M4 Pro default won 5/8 turns, including 8K and 16K restarts at **245 vs 290 ms** and **309 vs 316 ms**. The opt-in 24K preview won 4/8, with edits at **7.26 vs 15.81 s** (2.18×) and **14.21 vs 32.02 s** (2.25×).

**[FLUX.2 Klein 4B · Snapdragon X Elite · 512×512](https://github.com/oxstack/oxe/blob/85c667ed98c54acf44a761a53d6a85c70d0e51c0/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md#flux2-klein-4b-q8_0)** · With 72/80 linears on HMX, parallel packing and stage caching, `:fast` took **14.42 s cold / 11.47 s warm** (three-pair medians, 10.59 s best warm). One warm `:turbo` request took 10.76 s. All eight PNGs were byte-identical for this prompt and seed.

### Find your chip
Each multiplier compares the highlighted run with the archived llama.cpp v1.2.0 bar. Charts without that bar compare oxe configurations only. [How we measured](#methodology)

```oxe-benchmarks
{
  "hardwareTiers": {
    "title": "Choose a model for your RAM",
    "tiers": [
      {
        "title": "48 GiB · Apple M4 Pro",
        "detail": "Resident Metal inference with unified memory headroom for coding agents.",
        "capacityGiB": 48,
        "models": [
          {
            "name": "Qwen4 UD-Q4_K_S",
            "ram": {
              "minGiB": 13.25,
              "maxGiB": 15.65,
              "basis": "Measured peak server process RSS across v0.9.9 single-stream 21K Metal runs (13.25 GiB) and B=4/8 batched Metal runs (15.65 GiB), excluding some Metal-managed allocations."
            },
            "detail": "Resident Metal · native MTP-3 · 152.03 warm edit / 104.27 B=4 tok/s",
            "evidence": {
              "label": "v0.9.9 · aa108762",
              "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
            }
          },
          {
            "name": "MiniCPM5 Q4_K_M",
            "ram": {
              "minGiB": 9.14,
              "maxGiB": 10.02,
              "basis": "Measured peak server process RSS across v0.9.9 Metal plain (9.14 GiB) and Metal + DSpark (10.02 GiB), excluding some Metal-managed allocations."
            },
            "detail": "Resident Metal · 997.97 4K prefill · 185.68 DSpark warm edit",
            "evidence": {
              "label": "v0.9.9 · aa108762",
              "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
            }
          }
        ]
      },
      {
        "title": "32 GiB · Snapdragon X Elite",
        "detail": "Leave room for the desktop and Hexagon.",
        "capacityGiB": 32,
        "models": [
          {
            "name": "Mistral NemoChonk-Nano-95B",
            "ram": {
              "minGiB": 15.02,
              "maxGiB": 23.53,
              "basis": "Measured overall engine peak RSS across loading, prefill, and 8K-context greedy generation on Snapdragon X Elite: :fast STQ-Trellis (15.02 GiB, v0.9.3), :strict (19.74 GiB, v0.9.3), and opt-in :fast OXQ2H-TITAN with all_q4_head_q5 dense (23.53 GiB overall peak, 22.95 GiB resident decode, v0.9.4)."
            },
            "detail": ":strict default (19.74 GiB) · :fast STQ (15.02 GiB) · :fast OXQ2H-TITAN 100% resident (23.53 GiB peak / 22.95 GiB decode)",
            "evidence": {
              "label": "v0.9.4 · a4fc9d89",
              "url": "https://github.com/oxstack/oxe/blob/a4fc9d89fa1e7841c9af5f4c2d5e2c5cecfa0de6/docs/lab-notes/V094-SNAPDRAGON-X-ELITE.md"
            }
          },
          {
            "name": "Qwen4 UD-Q4_K_S",
            "ram": {
              "minGiB": 21.45,
              "maxGiB": 21.45,
              "basis": "Peak server VmHWM across chat and 4,096-token prefill, excluding separate DSP allocations."
            },
            "detail": "Fully resident experts · native MTP",
            "evidence": {
              "label": "View the report",
              "url": "https://github.com/oxstack/oxe/blob/v0.9.0/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
            }
          },
          {
            "name": "MiniCPM5 Q4_K_M",
            "ram": {
              "minGiB": 17.0,
              "maxGiB": 17.0,
              "basis": "Peak server VmHWM across chat and 4,096-token prefill, excluding separate DSP allocations."
            },
            "detail": "DSpark · general coding",
            "evidence": {
              "label": "View the report",
              "url": "https://github.com/oxstack/oxe/blob/v0.9.0/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
            }
          }
        ]
      },
      {
        "title": "16 GiB limit · Snapdragon X Elite",
        "detail": "v0.9.0 sizing · Process group capped on a 32 GiB laptop. Check the shard pairing before downloading.",
        "capacityGiB": 16,
        "models": [
          {
            "name": "Qwen4 Q3_K_XXS",
            "ram": {
              "minGiB": 12.55,
              "maxGiB": 12.55,
              "basis": "Peak server VmHWM across chat under the 16 GiB cap, excluding separate DSP allocations."
            },
            "detail": "Partial residency · SSD reads on misses",
            "evidence": {
              "label": "View the report",
              "url": "https://github.com/oxstack/oxe/blob/v0.9.0/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
            }
          }
        ]
      },
      {
        "title": "16 GiB · Apple M2 Linux",
        "detail": "Start with Nanbeige for more desktop headroom.",
        "capacityGiB": 16,
        "models": [
          {
            "name": "Nanbeige Q6_K",
            "ram": {
              "minGiB": 5.71,
              "maxGiB": 5.711,
              "basis": "Median to maximum process peak RSS across three 4K prefill and short decode runs."
            },
            "detail": "CPU · DFlash2",
            "evidence": {
              "label": "Preview · 8f76eb43",
              "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
            }
          },
          {
            "name": "MiniCPM5 Q4_K_M",
            "ram": {
              "minGiB": 8.152,
              "maxGiB": 8.182,
              "basis": "Median to maximum process peak RSS across three 4K prefill and short decode runs."
            },
            "detail": "CPU · lossless SAM",
            "evidence": {
              "label": "Preview · 8f76eb43",
              "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
            }
          }
        ]
      }
    ],
    "groups": [
      {
        "id": "elite",
        "title": "Snapdragon X Elite · Linux",
        "detail": "MiniCPM5 v0.9.9 uses Hexagon v73 for prefill and 11 Oryon cores for strict decode. The fully resident Qwen4 run used v0.9.4.",
        "intent": "Compare prefill and edits"
      },
      {
        "id": "m4",
        "title": "Apple M4 Pro · macOS",
        "detail": "Metal · v0.9.9 Qwen4 (single & batched), MiniCPM5 + DSpark (19,456/19,456 exact tokens, 0 B growth)",
        "intent": "Compare long prompts and cached edits"
      },
      {
        "id": "m2",
        "title": "Apple M2 · Linux",
        "detail": "Omarchy CPU · automatic SAM for MiniCPM5 and DFlash2 for Nanbeige",
        "intent": "Code within 16 GiB"
      }
    ]
  },
  "schemaVersion": 1,
  "release": "v0.9.9",
  "releaseLabel": "oxe v0.9.9 vs llama.cpp v1.2.0 · strict LLMs, Apple M4 Pro Metal MiniCPM5 + DSpark, and reloadable :fast W4A8 prefill",
  "sourceLabel": "View the data behind this page",
  "memoryComparison": {
    "title": "How much RAM did MiniCPM5 use?",
    "context": "v0.9.0 · Snapdragon X Elite · Q4_K_M · 262,144 positions configured · short chat and 4,096-token prefill",
    "reference": {
      "label": "32 GiB installed RAM",
      "gib": 32
    },
    "series": [
      {
        "label": "oxe · DSpark",
        "basis": "Measured peak server RSS · FP16 target KV",
        "minGiB": 16.98,
        "maxGiB": 17.0,
        "highlight": true
      },
      {
        "label": "oxe · plain",
        "basis": "Measured peak server RSS · FP16 target KV",
        "minGiB": 14.54,
        "maxGiB": 14.54
      }
    ],
    "cache": {
      "label": "for the configured FP16 target KV budget",
      "mib": 7168,
      "detail": "Calculated from 28,672 bytes per position. Only touched pages count towards server RSS. The runs did not fill the context. Separate DSP allocations are excluded."
    },
    "evidence": {
      "label": "See X Elite registration and VmHWM counters",
      "url": "https://github.com/oxstack/oxe/blob/v0.9.0/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.json"
    }
  },
  "charts": [
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5-15B-A2.5B Q4_K_M · 4K prefill",
      "context": "4,096 fresh → 16 · v0.9.9 at 16K context · W4A8 uses 27 layers and trades accuracy for speed",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 :fast (W4A8 HMX)",
          "value": 813.46,
          "highlight": true
        },
        {
          "label": "oxe v0.9.9 :strict (HMX)",
          "value": 516.26
        },
        {
          "label": "oxe v0.9.7 preview :strict",
          "value": 667.83
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 101.34
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5-15B-A2.5B Q4_K_M · Warm edit",
      "context": "983 cached → 192 · 11 fixed cores at 16K context · 12/12 strict checks passed",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 :strict (fixed 11c)",
          "value": 194.19,
          "highlight": true
        },
        {
          "label": "oxe v0.9.7 preview :strict (auto 8/11)",
          "value": 180.93
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 4.67
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5-15B-A2.5B Q4_K_M · Prose",
      "context": "32 fresh → 128 · v0.9.9 :strict fixed 11-core (16K ctx) & v0.9.7 auto 8/11 vs archived llama.cpp CPU",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 :strict (fixed 11c)",
          "value": 59.73,
          "highlight": true
        },
        {
          "label": "oxe v0.9.7 preview :strict (auto 8/11)",
          "value": 59.47
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 4.78
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5-15B-A2.5B Q4_K_M · Code",
      "context": "44 fresh → 160 · fixed 11 cores · 16K context",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 :strict (fixed 11c)",
          "value": 60.5,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 4.94
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5-15B-A2.5B Q4_K_M · Cold edit",
      "context": "983 fresh → 192 · strict · v0.9.9 fixed 11 cores at 16K context vs earlier quiet-core run",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 :strict",
          "value": 56.33,
          "highlight": true
        },
        {
          "label": "oxe v0.9.7 preview :strict",
          "value": 100.74
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 4.67
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4-35B-A3B UD-Q4_K_S · 4K prefill",
      "context": "4,096 fresh → 16 · v0.9.4 4-pair AC median vs archived llama.cpp CPU",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.4",
          "value": 389.81,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 57.11
        }
      ],
      "evidence": {
        "label": "v0.9.4 · a4fc9d89",
        "url": "https://github.com/oxstack/oxe/blob/a4fc9d89fa1e7841c9af5f4c2d5e2c5cecfa0de6/docs/lab-notes/V094-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4-35B-A3B UD-Q4_K_S · Prose",
      "context": "44 fresh → 128 · v0.9.4 4-pair AC median (40/40 strict parity) vs llama.cpp CPU",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.4",
          "value": 36.09,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 2.17
        }
      ],
      "evidence": {
        "label": "v0.9.4 · a4fc9d89",
        "url": "https://github.com/oxstack/oxe/blob/a4fc9d89fa1e7841c9af5f4c2d5e2c5cecfa0de6/docs/lab-notes/V094-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4-35B-A3B UD-Q4_K_S · Cold edit",
      "context": "985 fresh → 192 · v0.9.4 4-pair AC median (+18.5% vs v0.9.1) vs llama.cpp CPU",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.4",
          "value": 97.27,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 2.18
        }
      ],
      "evidence": {
        "label": "v0.9.4 · a4fc9d89",
        "url": "https://github.com/oxstack/oxe/blob/a4fc9d89fa1e7841c9af5f4c2d5e2c5cecfa0de6/docs/lab-notes/V094-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4-35B-A3B UD-Q4_K_S · Warm edit",
      "context": "985 input → 192 · v0.9.4 4-pair AC median (+10.3% vs v0.9.1) vs llama.cpp CPU",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.4",
          "value": 127.46,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 2.18
        }
      ],
      "evidence": {
        "label": "v0.9.4 · a4fc9d89",
        "url": "https://github.com/oxstack/oxe/blob/a4fc9d89fa1e7841c9af5f4c2d5e2c5cecfa0de6/docs/lab-notes/V094-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige4.3-3B Q6_K · 4K prefill",
      "context": "4,096 fresh → 16 · archived CPU baseline",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 263.0,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 49.94
        }
      ],
      "evidence": {
        "label": "Preview · 961776f6",
        "url": "https://github.com/oxstack/oxe/blob/85c667ed98c54acf44a761a53d6a85c70d0e51c0/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige4.3-3B Q6_K · Prose",
      "context": "54 fresh → 128 · archived CPU baseline",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 27.09,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 5.38
        }
      ],
      "evidence": {
        "label": "Preview · 961776f6",
        "url": "https://github.com/oxstack/oxe/blob/85c667ed98c54acf44a761a53d6a85c70d0e51c0/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 UD-Q4_K_S · 8K prefill",
      "context": "8,192 fresh → 10",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 186.25,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 49.38
        }
      ],
      "evidence": {
        "label": "Preview · 22d9b79c",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-AGENT-TTFT.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 UD-Q4_K_S · 16K prefill",
      "context": "16,373 fresh → 10",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 169.73,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 45.66
        }
      ],
      "evidence": {
        "label": "Preview · 22d9b79c",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-AGENT-TTFT.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "NemoChonk-Nano-95B · 4K prefill (HMX)",
      "context": "4,096 fresh → 16 · 8K ctx · 0 KV reuse · strict dense comparison",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.3 :strict q45_had",
          "value": 146.47,
          "highlight": true
        },
        {
          "label": "oxe v0.9.3 :strict bf16",
          "value": 77.65
        }
      ],
      "evidence": {
        "label": "Preview · 3de2443f",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.3/docs/lab-notes/V093-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "NemoChonk-Nano-95B · Rust code",
      "context": "128 output · 0 KV reuse · v0.9.4 OXQ2H-TITAN (all_q4_head_q5, 9c, 14,848/14,848 resident) vs v0.9.3 STQ & strict (q45_had)",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.4 :fast TITAN (all_q4_head_q5, 9c)",
          "value": 31.3,
          "highlight": true
        },
        {
          "label": "oxe v0.9.3 :fast STQ (q45_had)",
          "value": 21.0
        },
        {
          "label": "oxe v0.9.3 :strict (q45_had)",
          "value": 13.46
        }
      ],
      "evidence": {
        "label": "v0.9.4 · a4fc9d89",
        "url": "https://github.com/oxstack/oxe/blob/a4fc9d89fa1e7841c9af5f4c2d5e2c5cecfa0de6/docs/lab-notes/V094-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "NemoChonk-Nano-95B · Warm edit (SAM-24)",
      "context": "260 → 128 · 0 KV reuse · v0.9.4 OXQ2H-TITAN (all_q4_head_q5, 10c, 0 misses) vs v0.9.3 STQ & strict (q45_had)",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.4 :fast TITAN (all_q4_head_q5, 10c)",
          "value": 66.24,
          "highlight": true
        },
        {
          "label": "oxe v0.9.3 :fast STQ (q45_had)",
          "value": 47.23
        },
        {
          "label": "oxe v0.9.3 :strict (q45_had)",
          "value": 35.31
        }
      ],
      "evidence": {
        "label": "v0.9.4 · a4fc9d89",
        "url": "https://github.com/oxstack/oxe/blob/a4fc9d89fa1e7841c9af5f4c2d5e2c5cecfa0de6/docs/lab-notes/V094-SNAPDRAGON-X-ELITE.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · 4K prefill",
      "context": "4,096 fresh → 64 · v0.9.9 Metal (4-block ABBA means, 13,568/13,568 exact tokens)",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9",
          "value": 712.29,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 528.09
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · 16K prefill",
      "context": "oxe v0.9.9: 16,384 fresh → 64 (default & Tiles=1) · archived llama.cpp v1.2.0: 16,320 fresh → 64 (truncation)",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 (Tiles=1)",
          "value": 729.39,
          "highlight": true
        },
        {
          "label": "oxe v0.9.9 (default)",
          "value": 727.21
        },
        {
          "label": "llama.cpp v1.2.0 (16,320 → 64, truncated)",
          "value": 506.49
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · prose",
      "context": "44 fresh → 128 · v0.9.9 Metal (default & opt-in OXE_METAL_STEP_TILES=1)",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 (Tiles=1)",
          "value": 76.91,
          "highlight": true
        },
        {
          "label": "oxe v0.9.9 (default)",
          "value": 70.17
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 43.74
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · code",
      "context": "53 fresh → 160 · v0.9.9 Metal (default & opt-in OXE_METAL_STEP_TILES=1)",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 (Tiles=1)",
          "value": 82.19,
          "highlight": true
        },
        {
          "label": "oxe v0.9.9 (default)",
          "value": 80.2
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 43.62
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · cold edit",
      "context": "985 fresh → 192 · v0.9.9 Metal (+6.65% default vs v0.9.4; +12.8% Tiles=1)",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 (Tiles=1)",
          "value": 136.41,
          "highlight": true
        },
        {
          "label": "oxe v0.9.9 (default)",
          "value": 129.0
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 43.76
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · warm edit",
      "context": "985 input → 192 · 985 / 981 cached · v0.9.9 Metal (default & Tiles=auto)",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 (Tiles=auto)",
          "value": 154.39
        },
        {
          "label": "oxe v0.9.9 (default)",
          "value": 152.03,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 43.54
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · sampled prose",
      "context": "44 fresh → 48 · T 0.6 · seed 42 · v0.9.9 Metal",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9",
          "value": 77.68,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 43.73
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5-15B-A2.5B Q4_K_M · 4K prefill (Metal)",
      "context": "4,096 fresh → 64 · v0.9.9 resident Metal :strict (2 ABBA blocks, 0 B growth)",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 Metal plain",
          "value": 997.97,
          "highlight": true
        },
        {
          "label": "oxe v0.9.9 Metal + DSpark",
          "value": 975.35
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5-15B-A2.5B Q4_K_M · Warm edit (Metal)",
      "context": "983 cached → 192 · v0.9.9 resident Metal :strict (5,888/5,888 exact tokens, +126.4% DSpark)",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 Metal + DSpark",
          "value": 185.68,
          "highlight": true
        },
        {
          "label": "oxe v0.9.9 Metal plain",
          "value": 82.02
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · Batched Metal (aggregate)",
      "context": "Aggregate tok/s · independent synthetic prompts · 8 timed ticks · strict greedy",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.9 B=8 (QSA)",
          "value": 106.45,
          "highlight": true
        },
        {
          "label": "oxe v0.9.9 B=4 (QSA)",
          "value": 104.27
        },
        {
          "label": "oxe v0.9.9 B=4 (default)",
          "value": 97.46
        },
        {
          "label": "oxe v0.9.9 B=1",
          "value": 49.37
        }
      ],
      "evidence": {
        "label": "v0.9.9 · aa108762",
        "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · 4K prefill",
      "context": "4,096 fresh → 2",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 94.43,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 39.07
        }
      ],
      "evidence": {
        "label": "Preview · 8f76eb43",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · prose",
      "context": "21 fresh → 32",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 14.79,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 11.29
        }
      ],
      "evidence": {
        "label": "Preview · 8f76eb43",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · code",
      "context": "22 fresh → 32",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 18.95,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 12.74
        }
      ],
      "evidence": {
        "label": "Preview · 8f76eb43",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · cold edit",
      "context": "122 fresh → 32",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 13.22,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 8.24
        }
      ],
      "evidence": {
        "label": "Preview · 8f76eb43",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · warm edit",
      "context": "122 input → 32 · 122 / 121 cached",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 73.77,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 17.09
        }
      ],
      "evidence": {
        "label": "Preview · 8f76eb43",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige Q6_K · 4K prefill",
      "context": "4,096 fresh → 2",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 45.98,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 25.7
        }
      ],
      "evidence": {
        "label": "Preview · 8f76eb43",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige Q6_K · prose",
      "context": "22 fresh → 32",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 9.01,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 6.95
        }
      ],
      "evidence": {
        "label": "Preview · 8f76eb43",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige Q6_K · code",
      "context": "24 fresh → 32",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 17.44,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 7.27
        }
      ],
      "evidence": {
        "label": "Preview · 8f76eb43",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige Q6_K · cold edit",
      "context": "123 fresh → 32",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 9.45,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 6.76
        }
      ],
      "evidence": {
        "label": "Preview · 8f76eb43",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige Q6_K · warm edit",
      "context": "123 input → 32 · 123 / 122 cached",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe v0.9.1 preview",
          "value": 37.77,
          "highlight": true
        },
        {
          "label": "llama.cpp v1.2.0",
          "value": 6.8
        }
      ],
      "evidence": {
        "label": "Preview · 8f76eb43",
        "url": "https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md"
      }
    }
  ],
  "highlights": [
    {
      "value": "813.5",
      "unit": "tok/s",
      "label": "X Elite · 4K prefill",
      "context": "MiniCPM5 · lossy W4A8 · 8.03× vs llama.cpp v1.2.0 (101.34 tok/s)",
      "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md"
    },
    {
      "value": "194.2",
      "unit": "tok/s",
      "label": "X Elite · Warm edit",
      "context": "MiniCPM5 · strict, 11 cores · 41.58× vs llama.cpp v1.2.0 (4.67 tok/s)",
      "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md"
    },
    {
      "value": "185.7",
      "unit": "tok/s",
      "label": "M4 Pro · Warm edit",
      "context": "MiniCPM5 · DSpark vs 82.02 tok/s on plain Metal (998 tok/s 4K prefill).",
      "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
    },
    {
      "value": "152.0",
      "unit": "tok/s",
      "label": "M4 Pro · Warm edit",
      "context": "Qwen4 · Metal · 3.49× vs llama.cpp v1.2.0 (43.54 tok/s)",
      "url": "https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md"
    }
  ],
  "handoff": {
    "title": "Release idle memory on M4 Pro",
    "detail": "v0.9.0 · Qwen4 UD-Q4_K_S · separate opt-in test. The default timer is off.",
    "steps": [
      [
        "Generate",
        "4,096 → 64",
        "Uncached prompt"
      ],
      [
        "After generation",
        "14.28 GiB",
        "Median RSS"
      ],
      [
        "After eight seconds",
        "3.69 GiB",
        "Four-second release timer"
      ],
      [
        "Replay",
        "3/3",
        "Uncached results matched plain"
      ]
    ],
    "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
  },
  "platforms": [
    "Snapdragon X Elite · Linux",
    "Apple M4 Pro · macOS",
    "Apple M2 · Linux"
  ],
  "verification": "M4 Pro · 19,456/19,456 exact tokens across Qwen4 & MiniCPM5 (0 B Metal growth) · X Elite · 57/57 strict greedy comparisons (7,392 tokens, 0 B swap) · M2 · 780/780 greedy IDs vs plain"
}
```

## Methodology
### How we measured

For v0.9.9 we used three-run medians on [Snapdragon X Elite](https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md) and alternating runs on [Apple M4 Pro](https://github.com/oxstack/oxe/blob/v0.9.9/docs/lab-notes/V099-APPLE-M4-PRO.md), averaging four ABBA blocks for Qwen4 and two for MiniCPM5. Strict outputs matched plain decoding. W4A8 prefill can change output tokens.

#### Archived comparisons

These **v0.9.1 preview** runs compare the same hardware, model weights and prompts against [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf). Apple rates are three-pass medians in tok/s on oxe `8f76eb43`. Prefill covers the whole uncached prompt. Decode excludes prompt time. Warm edits repeat the cold request.

#### Snapdragon X Elite · Linux · 32 GiB

[Qwen4-35B-A3B UD-Q4_K_S](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-AGENT-TTFT.md) on 12 cores with Hexagon v73 HMX (`22d9b79c`) delivered the first token sooner on **8/8 turns**, a **2.74×–7.33×** speedup over native CPU llama.cpp. The 16K tool edit took **51.8 vs 368.6 s** to first content. The 8K and 16K prefill charts use server timings for the two cold prompts.

One pass per size with frozen prompt IDs, 20,480 context and up to 64 greedy outputs. Timing starts after readiness and excludes startup and prior slot save. The 16,456-token edit reused 8,192 tokens on oxe and zero on llama.cpp. Text and IDs matched across engines on three turns. The eight oxe receipts cover strict generation on oxe alone.

The [eight-core X Plus results](https://github.com/oxstack/oxe/blob/f71b1c1df6cfc5b9ae0fa21dfd891b7041c70c3e/docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md) cover v0.9.0.

#### Apple M4 Pro · macOS · 48 GiB

[Qwen4-35B-A3B UD-Q4_K_S on Metal](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M4-PRO-FINAL.md) led **7/7** rates. Warm edit was **3.49×** as fast with 985 vs 981 cached tokens. Median peak process RSS was 19.56 vs 23.91 GiB (4.35 GiB less), excluding some unified memory costs.

Q3_K_XXS with the UD-Q4_K_S second shard reached **649.5 tok/s** at 16K and **122.8 / 154.5 tok/s** on cold / warm edits. Each quant matched plain Metal on 21/21 requests including three seeded samples. A separate [Q4 numerical audit](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-M4-PRO-7FOR7-SWEEP.md) measured mean KL of 0.002503 from FP32 across 64 positions. Explicit `OXE_METAL_QWEN_PREFILL=1` opts into native dense Q3_K, Q4_K and Q4_0 projections.

Default Q4 won **5/8** agent turns, including restarts at 245 and 309 ms (8K and 16K). It trailed on both appends and the 16K edit. The opt-in 24K preview (`OXE_METAL_QWEN_LONG=1`) won **4/8**, with midpoint reuse bringing edits to 7.26 and 14.21 s. Each schedule matched its own plain replay on all eight turns.

#### Apple M2 · Linux · 16 GiB

[Omarchy CPU results](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md) led **10/10** rates with **0 B swap**. Both models together matched plain oxe on **780/780 greedy token IDs**. MiniCPM5 prefill ran at 2.42× llama.cpp and warm edit at 4.32×. Nanbeige reached 1.79× and 5.55× respectively with about 2.03 GiB less peak RSS. MiniCPM5 total peak RSS was 8.152 vs 7.986 GiB.

Prefill used 4,096 → 2 tokens. The short decode tests generated 32 tokens from 21/22/122 inputs for MiniCPM5 prose/code/edit and 22/24/123 for Nanbeige. Warm repeats reused the full prompt on oxe and all but one token on llama.cpp.

#### What’s new in v0.9.1

- On **Snapdragon X Linux**, oxe won [all eight agent turns](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-AGENT-TTFT.md). In a separate [Nanbeige scheduling test](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-PR315-LIVE.md), fair slicing cut interactive time to first token by 51% (462 → 227 ms) in one competing pair. With 16.56 GiB available, chat stayed resident through S2-Pro speech synthesis. The next chat streamed its first token in 441 ms without reloading.
- On **M4 Pro Metal**, oxe raised Qwen4 16K prefill over v0.9.0 by [64.4% on Q4 and 160.4% on Q3](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M4-PRO-FINAL.md). The [recurrent replay fix](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-M4-PRO-REBASE.md) removed a 143 ms reset delay seen with 23 accepted rows. Afterward all work outside timed engine calls took at most 2.42 ms in three diagnostics.
- On **M2 Linux**, oxe automatically chose lossless SAM under [MiniCPM5 memory pressure](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md). Median peak anonymous RSS fell from 1,322.5 to 574.6 MiB versus v0.9.0. Prose, code and cold edit ran at 6.04×, 4.11× and 3.12× their previous rates.
- **Coding agents** can connect in one click from [OXE Arcade](../apps/oxe-arcade/README.md) or via `oxe setup` followed by `claude-code`, `codex`, `cursor`, `opencode` or `continue`. [#330](https://github.com/oxstack/oxe/pull/330) fixes a Qwen4 warm-edit crash at a bucket boundary.
- **[Local images](IMAGES.md)** now include a 14-op diffusion transformer interpreter with CPU, Metal and Hexagon HMX paths.

Use the base model ID for **lossless LLM decoding**. Greedy verification keeps the target choice and rejection sampling preserves its distribution. On X Elite, experimental strict CPU [Qwen4 multi-root decoding](https://github.com/oxstack/oxe/blob/9904884430129bc3da78ba2abeaa161935eaac64/docs/lab-notes/V091-YOGA-PR314-REVERIFY.md) matched isolated calls on **760/760 full-vocabulary FP32 row hashes (0 ULP)**. For strict greedy requests, set `"exactness": true` for a [SHA-256 receipt](SERVE.md#strict-greedy-exactness-receipts) covering positions, token IDs and winning logits, or `"verify": true` to check it against plain replay.

The v0.9.0 regression check remains open. On Snapdragon X Elite, MiniCPM5 prose fell 1.6%, warm edit fell 4.4% and Nanbeige code fell 6.5%. Peak RSS rose 0.3% for Qwen4 and 0.4% for MiniCPM5. M4 Pro peak RSS rose on both quantizations and three rates dipped by up to 0.54%. M2 Nanbeige code fell 7.18%, with smaller declines in prefill and warm edit.

#### Generate images on Snapdragon X Linux

In an earlier Snapdragon X Elite Linux experiment, FLUX.2 Klein 4B at 512×512 used 72/80 HMX linear layers, parallel packing and cached conditioning and VAE stages. [Three paired HTTP runs](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-HMX-PARALLEL-PACK.md) gave medians of **21.26 s cold / 18.46 s warm**. A separate rebased warm run took **17.43 s**. On one card prompt, [PSNR against strict CPU](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-HMX-FLUX-72.md) rose from 21.141 to 22.092 dB (+0.95 dB) over the earlier HMX placement.

Klein defaults to `:fast`. Choose `:turbo` for speed or `:strict` for reference rendering. [Inspect and add models](IMAGES.md) before generating with `oxe image MODEL PROMPT OUTPUT.png`. Z-Image-Turbo requires a local manifest. FLUX.1 Schnell and Dev require manual fixed-prompt conditioning.

## Quickstart
### Install oxe and a model
#### macOS (Apple Silicon · recommended)

[Download OXE Arcade (.dmg)](https://github.com/oxstack/oxe/releases/latest/download/OXE-Arcade-darwin-aarch64.dmg) — signed and Apple-notarized disk image for macOS 15+ arm64. Drag **OXE Arcade** into Applications. The app bundles `oxe` and `oxe-server` with no GitHub CLI (`gh`), Homebrew, or Terminal setup required.

Inside Arcade, start the local engine, pull LLMs or **FLUX.2 Klein** in one click with live resumable download progress, and connect coding agents. Open **Settings** to add `oxe` to Terminal (`Install 'oxe' in Terminal`), enable login services, and install signed updates with **Install & Restart**.

#### Linux & CLI installer

[Download OXE Arcade for ARM64 Linux](https://github.com/oxstack/oxe/releases/latest/download/oxe-arcade-linux-aarch64.tar.gz) for the desktop app.

Use `oxe pull auto` to register a model and any required drafter, then `oxe run auto` to chat. Run `oxe start --check` to probe hardware and time a short reply. The `oxe serve` router handles concurrent requests and supports native Anthropic `/v1/messages` alongside OpenAI routes. Universal GGUF expands architecture support. Compatible Hugging Face safetensors and MLX-4bit checkpoints can also load from local directories.

For the command-line installer, install GitHub CLI with `gh attestation verify`. The installer verifies the latest stable archive and chooses a model for your RAM.

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh -s -- --with-model auto
oxe doctor
curl -fsS http://127.0.0.1:8090/v1/models
```

Automatic selection starts with Nanbeige at 8 GiB, MiniCPM5 at 15 GiB and Qwen4 at 30 GiB. [Check disk requirements](../README.md#models--companion-drafters). Use the base ID returned by the listener for strict chat. For example, on the Qwen4 preset run

```sh
curl -fsS http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","temperature":0,"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

- **Snapdragon X Elite and X Plus · Linux arm64** — The Open-LLVM Hexagon v73 build needs no vendor SDK. The device still needs firmware, the matching shell and FastRPC.
- **Apple Silicon · macOS 15+ arm64** — Use the [signed OXE Arcade DMG](https://github.com/oxstack/oxe/releases/latest/download/OXE-Arcade-darwin-aarch64.dmg) (no `gh` or Homebrew needed), or the standalone CLI archive without Homebrew dependencies. [Mac requirements](../README.md#macos-arm64)
- **Apple Silicon · Linux** — [Linux preview and setup](../README.md#apple-silicon-linux-preview)

#### Update or try the preview

Run `oxe update --check` to check or `oxe update` to install. Service installs check for idle updates every six hours unless you pass `--no-auto-update`. For the [signed rolling build](https://github.com/oxstack/oxe/releases/tag/dev), append `--channel dev` to the installer command or run `oxe update --channel dev`. Return with `oxe update --channel stable`.

#### Give Qwen4 a separate 1M-token context

On Linux with an NVMe SSD, add `long_ctx_1m = true` under `[models.qwen4]` in the model configuration file, before the allocation budget table. Free port 8090 by stopping the standalone service or install with `--no-service`. Start or restart `oxe serve` and select `qwen4:1m`. The separate strict worker pages cold KV to SSD and leaves the base window unchanged. [Context setup](SERVE.md#optional-1m-token-context)

#### Add images and audio

[Register image manifests](IMAGES.md) for generation and edits. The same listener supports experimental Fish speech and realtime sessions. Transcription accepts fixtures only. [Audio setup](SERVE.md#audio-preview-in-v071) · [Serving guide](SERVE.md) · [Build from source](../README.md#build-from-source)
