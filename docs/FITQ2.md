# GGUF vs FITQ 2.0 · When to Use Which

`oxe` supports both **GGUF** (the default production path across all platforms) and **FITQ 2.0** (Fewest-Instruction Trellis Quantization, an optional low-bit trellis format primarily targeting RAM-bound Apple Silicon Metal and GPU workloads).

## Quick Decision Guide

| Hardware & goal | Recommended format | Why |
|---|---|---|
| **Snapdragon X Elite / X Plus (Linux)** — all workloads | **GGUF** (`UD-Q4_K_S`, `Q4_K_M`, `Q6_K`) | **1.84–3.00×** (vs 1-PD) and **1.87–4.15×** (vs 2-PD) faster than FITQ 2.0 on physical Snapdragon X Plus across prefill and decode ([X Plus showdown](lab-notes/V012-FITQ2-VS-GGUF-X-PLUS-SHOWDOWN.md)), thanks to hand-written Oryon ARM64 `.S` kernels, Hexagon v73 HMX W4A8/W8A8 prefill, and compressed PLE tables. |
| **Apple Silicon (macOS Metal)** — model already fits in unified memory | **GGUF** | Fastest end-to-end serving path with full Metal prefill/decode, DFlash2/DSpark/MTP speculation, and universal weights. |
| **Apple Silicon (macOS Metal)** — RAM-constrained (24–48 GiB) needing sub-4-bit quality or longer context | **FITQ 2.0** (`3.0–3.75 bpw`, Metal opt-in) | Trellis quantization preserves higher fidelity per bit than scalar 2–3-bit quants, lowers resident memory footprint (measured at `15.90` vs `19.31 GiB` peak RSS on 32 GiB Linux for Qwen4-35B-A3B), and beats `Q4_K` by **1.13–1.47×** on isolated synthetic Metal `Fq3p5` GPU dispatches ([F4 Metal lab note](lab-notes/V012-F4-FITQ2-METAL-BATCH-1.md)). End-to-end production Metal checkpoint throughput remains unmeasured. |
| **Apple Silicon (Linux)** — daily use | **GGUF** | Default ARM64 CPU path; FITQ 2.0 Vulkan cooperative-matrix acceleration is available as an opt-in experimental GPU path. |

---

## Why FITQ 2.0 Exists (and What It Is *Not*)

### What FITQ 2.0 **is** built for
1. **Surviving the memory cliff at sub-4-bit rates (`2.5–3.75 bpw`).**
   When a 35B+ MoE model in 4-bit GGUF plus a long KV cache exceeds unified memory or VRAM, spilling to storage destroys throughput. FITQ 2.0 uses Hadamard-rotated trellis coding (`16×16` tiles) and mixed-precision sensitivity allocation (`oxe pack-fitq2` with KL/Hessian budgets) to keep models resident in less memory while avoiding the severe quality drop of legacy 2–3-bit scalar quants.
2. **Low-instruction GPU INT8 decoding (especially Apple Silicon Metal & Vulkan GPUs).**
   Unlike lookup-table trellis formats that bottleneck compute-constrained GPUs, FITQ 2.0 decodes branchlessly into INT8. On **Apple M4 Pro Metal** ([F4 Metal lab note](lab-notes/V012-F4-FITQ2-METAL-BATCH-1.md)), isolated synthetic `Fq3p5` GPU dispatches (`K=2048, N=65536`, excluding activation preparation, host submission and readback) beat `Q4_K` across all four tested widths:
   - `M=1`: `338.8 µs` vs `417.5 µs` (**1.23×**)
   - `M=4`: `585.9 µs` vs `660.3 µs` (**1.13×**)
   - `M=8`: `1051.9 µs` vs `1210.9 µs` (**1.15×**)
   - `M=25`: `2941.6 µs` vs `4336.7 µs` (**1.47×**)

   *(Scope caveat: CPU remained faster than Metal on the tiny 4-layer testkit fixture in F4, and full end-to-end production Metal throughput has not yet been measured.)*

   On **Apple M2 Linux** ([F7 Vulkan lab note](lab-notes/V012-F7-M2-VULKAN-COOP-FITQ2-1.md)), Vulkan cooperative-matrix FITQ 2.0 projections won **336/336** ABBA comparisons on the selected matrix shapes (`M=4` at `N<=2048` and `M=8`, `1.13–1.73×` over the prior Vulkan path, with `2,183,168/2,183,168` words bit-exact against scalar FP32), while the scalar Vulkan path remained faster on the other 240 blocks (`M=1` and `M=4, N=16384`).
3. **Full residency in tighter RAM budgets & fast RAM prefix resume.**
   In the [Snapdragon X Plus showdown](lab-notes/V012-FITQ2-VS-GGUF-X-PLUS-SHOWDOWN.md) (32 GiB RAM, 8,192 context, `MemorySwapMax=0`, `5f303dbb`), FITQ 2.0 kept all **256/256** experts per layer resident in **15.90 GiB** peak process RSS (`0 B` swap) versus **19.31 GiB** (`210/256` experts) for GGUF `UD-Q4_K_S`. In a separate Snapdragon X Plus preview with a 4 GiB streamed expert cache ([native parity lab note](lab-notes/V011-W3-FITQ2-NATIVE-PARITY-1.md)), FITQ 2.0 restored a parked 96-token prefix from RAM in **46.5 ms**.

### What FITQ 2.0 is **not**
- **Not a 2× raw speed multiplier over GGUF `UD-Q4_K_S`.**
  Quality-preserving FITQ 2.0 (`3.5–3.75 bpw` routed experts + `Fq6` core + `BF16` hyper-connections) only reduces active weight bytes per token by **~1.15–1.30×** compared to `UD-Q4_K_S` (~4.3–4.5 bpw). Memory-bandwidth physics caps the decode speedup well below 2× even on GPU.
- **Not faster than GGUF on Snapdragon X CPU/HMX.**
  In a physical head-to-head showdown on **Snapdragon X Plus** (8 Oryon cores, 32 GiB RAM, Hexagon v73 HMX, `5f303dbb`, 8,192 context, 2,048 ubatch, `:strict` greedy with MTP-5 + SAM + ToolSam, `1,758/1,758` plain-vs-spec parity, `0 B` swap, `0` CMA leaks; [full lab note](lab-notes/V012-FITQ2-VS-GGUF-X-PLUS-SHOWDOWN.md)), GGUF `UD-Q4_K_S` beat FITQ 2.0 3 bpw on every speed workload (and scored `4/5` vs `3/5` on the five-item quality probe):

  | Workload (`:strict`, Qwen4-35B-A3B) | FITQ 2.0 3 bpw (1-PD / 2-PD) | GGUF `UD-Q4_K_S` | GGUF advantage (vs 1-PD / 2-PD) |
  |---|---:|---:|---:|
  | Cold 4K prefill | `96.51` / `93.52` tok/s | **289.46** tok/s | **3.00× / 3.10×** |
  | Prose (128 tok) | `16.27` / `13.42` tok/s | **36.84** tok/s | **2.26× / 2.75×** |
  | Rust code (192 tok) | `16.45` / `16.49` tok/s | **38.62** tok/s | **2.35× / 2.34×** |
  | Cold edit (192 tok) | `42.27` / `41.71` tok/s | **77.98** tok/s | **1.84× / 1.87×** |
  | Warm edit (192 tok, 985 cached) | `54.64` / `27.52` tok/s | **114.07** tok/s | **2.09× / 4.15×** |

  Why the gap on Snapdragon: GGUF's production path combines hand-tuned Oryon `Q4_K`/`IQ4_XS` `.S` decode, Hexagon v73 HMX W4A8/W8A8 dense+MoE prefill, and compressed PLE tables, whereas FITQ 2.0 spends **59.3%** of 4K prefill in CPU packed (`31.9%`) and `BF16` (`27.4%`) projections and carries higher trellis decode overhead per byte on CPU.
- **Not the source of 2×–4× speculative decode speedups.**
  Large generation speedups come from speculative decoding (**DFlash2**, **DSpark**, **MTP-5**, **WorkspaceSAM**, **ToolSam**), which already run on **GGUF** by default.

---

## Using & Packing FITQ 2.0 (Mac / GPU)

- **Pack from BF16 safetensors with KL/Hessian allocation:** see `oxe pack-fitq2 --help` and [tools/oxe-calibrate-fitq/README.md](../tools/oxe-calibrate-fitq/README.md).
- **Recommended quality profile:** `3.50–3.75 bpw` with `Fq6` core/attention projections (avoids quality cliffs seen at aggressive `3.0 bpw` checkpoints).
- **Crate & kernel details:** [crates/fitq/README.md](../crates/fitq/README.md).
- **Lab notes:**
  - [Snapdragon X Plus · Qwen4-35B-A3B FITQ 2.0 vs UD-Q4_K_S showdown](lab-notes/V012-FITQ2-VS-GGUF-X-PLUS-SHOWDOWN.md)
  - [F4 · Batched FITQ 2.0 projections on Apple M4 Pro](lab-notes/V012-F4-FITQ2-METAL-BATCH-1.md)
  - [F7 · Vulkan cooperative-matrix FITQ 2.0 on Apple M2 Linux](lab-notes/V012-F7-M2-VULKAN-COOP-FITQ2-1.md)
  - [W3.1 · Native FITQ 2.0 parity & RAM prefix resume](lab-notes/V011-W3-FITQ2-NATIVE-PARITY-1.md)
  - [W3.2 · Mixed 3.0–3.5 bpw KL-calibrated budgets](lab-notes/V011-W3-MIXED-35BPW-KLD-1.md)
  - [F2 · Oryon ARM64 FITQ 2.0 kernels](lab-notes/V012-F2-FITQ2-ORYON-KERNELS-1.md)
  - [F3 · Hexagon v73 FITQ 2.0 prefill](lab-notes/V012-F3-FITQ2-HEXAGON-PREFILL-1.md)
