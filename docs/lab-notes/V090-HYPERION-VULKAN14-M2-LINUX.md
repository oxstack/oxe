# Vulkan 1.4 qualification on Apple M2 Linux

All 958,464 scalar projection outputs matched bit for bit across widths 1–8, seven synthetic formats and six real packed samples. The small hybrid graph preserved top-1 throughout but showed FP32 rounding differences. Keep it experimental. No Qwen4 shards were available to measure model-level quality or speed.

[Measurements and per-stage comparisons](V090-HYPERION-VULKAN14-M2-LINUX.json) · [Standalone harness](../../crates/vulkan/qualify.rs) · [Resident control](../../crates/vulkan/control.rs)

## Scope

The Linux-only lab runs outside the workspace and server. It follows the resident Vulkan device and fence pattern with a separate Vulkan 1.4 device for buffer device addresses, shaderFloat16 and shaderInt8. It requires coherent host-visible device-local memory and subgroup arithmetic. The M2 reported subgroup 32 and an 8,201,961,472-byte heap. One 8 MiB arena holds all GPU data. Admission rejects requirements over 16 MiB or 1/16 of the heap and checks for 1,600 MiB available system RAM. Driver allocations and concurrent workloads can still exhaust memory. No persistent state or prefix cache is involved.

One command buffer runs a 2,048 × 2,048 Q8_0 projection, uses its first 32 outputs per token for residual injection, applies four-stream RMSNorm and mixing, projects queries, runs gated delta recurrence and sparse attention, scores 256 experts, chooses eight, computes fused gate/up with SwiGLU, combines down projections and adds a residual. This is a reduced fixture with supplied mix coefficients, K/V, decay, beta and sparse indices. It uses 32-wide dense FP32 experts and tests packed formats separately. It omits model loading for a complete Qwen4 graph, learned HyperConnection coefficient generation, sparse index selection, token sampling and server integration. AMD, Intel and Adreno remain untested.

The tree uses parent slots floor(n/2) with zero as root. Each node writes a separate 32 × 32 snapshot. Runs cover widths 1 through 8 and a rewind to 3 with old snapshots poisoned. This exercises recomputation from the root. The optional subgroup 8 × 8 × 8 cooperative FP32 query projection runs separately at width 8.

## Numerical checks

The scalar reference unpacks each row and accumulates in increasing K order. The projection shader uses precise FP32 sums, signed byte conversion and binary16 scale conversion. R4 here means the 560-byte IQ4_XS four-row layout. The fixed-seed fixtures use random payloads and finite scales. Real samples use the first 2,048² packed coefficients of the first sufficiently large tensor of each supported type, reshaped into test rows. The JSON lists tensor names in argument order. These cover Q8_0, Q6_K and Q4_K from Nanbeige, its draft and MiniCPM5-15B-A2.5B. No cached MiniCPM5-1B was available.

Every stage rejects nonfinite results, top-1 changes or absolute error above 1e-4. Projections also require exact bits. The largest observed absolute error was 1.49e-8. Maximum row softmax KL(CPU || GPU) was below 9e-16 using binary64 diagnostics with negative roundoff clamped to zero. These are fixture vectors, including intermediate activations. Only the separate resident control checks full-vocabulary logits. The scalar reference uses the same format specifications as the shaders and does not establish equivalence to optimized CPU inference.

The timed build was [4f012ad9](https://github.com/oxstack/oxe/commit/4f012ad978c211be8d73970cb7aca4bc5485382b). A second run filled every checked output with NaNs before dispatch and kept an independent copy of projection inputs. All 222 comparison records were identical, including the cooperative projection and the short replay. The table retains the first timings. The timed modules used SPIR-V 1.6 with literal LocalSize. Pinning SPIR-V 1.5 for compiler portability reproduced all 222 records again on Vulkan 1.4.

## M2 timings

Median of five warm calls on fixed inputs. Vulkan measures submit through fence, excluding recording, compilation and transfers. CPU uses one scalar Rust thread including unpack and result allocation for projections. It is a correctness baseline. The tiny GDN and QSA calls favor CPU. GB/s is logical payload divided by elapsed time. It counts one packed matrix per batch, 2,144 floats per GDN node (state read/write and Q/K/V), and 1,088 floats per QSA query (16 selected K/V pairs, query and output). It excludes metadata, redundant reads and cache effects. No physical DRAM counter was sampled.

| Kernel | T | Vulkan µs | CPU µs | Vulkan GB/s | CPU GB/s |
|---|---:|---:|---:|---:|---:|
| GDN | 1 | 163.6 | 3.67 | 0.0524 | 2.3393 |
| QSA | 1 | 175.6 | 0.62 | 0.0248 | 6.9632 |
| GDN | 4 | 212.4 | 30.29 | 0.1615 | 1.1324 |
| QSA | 4 | 211.0 | 2.00 | 0.0825 | 8.7040 |
| GDN | 8 | 231.3 | 61.50 | 0.2967 | 1.1156 |
| QSA | 8 | 196.6 | 3.75 | 0.1771 | 9.2843 |
| Q8_0 | 1 | 1706.0 | 7832.22 | 2.6122 | 0.5690 |
| Q8_0 | 4 | 6984.3 | 19096.02 | 0.6381 | 0.2334 |
| Q8_0 | 8 | 8736.6 | 34021.49 | 0.5101 | 0.1310 |
| Q6_K | 1 | 3390.3 | 11622.84 | 1.0149 | 0.2960 |
| Q6_K | 4 | 9064.2 | 22684.81 | 0.3796 | 0.1517 |
| Q6_K | 8 | 17112.9 | 37953.32 | 0.2011 | 0.0907 |
| Q4_K | 1 | 5823.2 | 14908.81 | 0.4052 | 0.1582 |
| Q4_K | 4 | 13078.9 | 24521.48 | 0.1804 | 0.0962 |
| Q4_K | 8 | 25254.1 | 38613.29 | 0.0934 | 0.0611 |
| Q5_K | 1 | 3919.1 | 13606.55 | 0.7358 | 0.2119 |
| Q5_K | 4 | 14650.1 | 25360.56 | 0.1968 | 0.1137 |
| Q5_K | 8 | 28667.7 | 41370.12 | 0.1006 | 0.0697 |
| Q2_K | 1 | 4833.8 | 11272.64 | 0.2847 | 0.1221 |
| Q2_K | 4 | 8871.0 | 24766.44 | 0.1551 | 0.0556 |
| Q2_K | 8 | 16979.7 | 42698.66 | 0.0811 | 0.0322 |
| Q2_0 | 1 | 1519.5 | 9337.47 | 0.7763 | 0.1263 |
| Q2_0 | 4 | 4250.6 | 21775.94 | 0.2775 | 0.0542 |
| Q2_0 | 8 | 8262.8 | 36682.03 | 0.1428 | 0.0322 |
| IQ4_XS_R4 | 1 | 2876.7 | 14422.35 | 0.7974 | 0.1590 |
| IQ4_XS_R4 | 4 | 3198.2 | 25454.40 | 0.7172 | 0.0901 |
| IQ4_XS_R4 | 8 | 4929.8 | 40644.12 | 0.4653 | 0.0564 |

## Live control and resources

The existing resident backend ran Nanbeige4.3-3B Q6_K with FP16 KV and FP32 prompt operands. A fresh 64-token prompt (IDs 1024 through 1087) ran at 98.25 tok/s. Eight sequential greedy calls ran at 8.98 tok/s including host selection and logit copying. After truncation to 64, replaying prefixes of those eight IDs at widths 2–8 matched every sequential logit bit, hence every greedy winner. This is a single same-backend control. CPU versus Vulkan generation parity, sampled decoding and end-to-end Qwen4 verification remain open.

| Scope | Sampled peak RSS (KiB) | Cgroup peak (bytes) | GPU buffer bytes | Peak swap | Max sampled die °C |
|---|---:|---:|---:|---:|---:|
| Qualification | 62,128 | 54,657,024 | 8,388,608 | 0 B | 59.17 |
| Resident control | 5,862,800 | 6,043,926,528 | 4,439,117,700 | 0 B | 59.66 |

Read VmHWM and SoC die temperature roughly every 50 ms with a 95 °C stop threshold. GPU buffers can overlap RSS. Cgroup charging differs from process RSS for shared and file-backed pages. The qualification process accumulated zero user and system ticks over two seconds asleep with the device open (0.00% at tick resolution). Service idle CPU was not measured.

## Reproduction

Measured on 16 GiB Linux aarch64 with GPU sources from 47211758 using rustc 1.99.1, glslang 16.6.0 and cached release dependencies. The lab build accepts an optional matching release deps directory with one ash and one gguf rlib. The default builds dependencies from the locked workspace. Use a temporary filesystem with sufficient headroom and monitor die temperature throughout.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)"
trap 'rm -rf -- "$CARGO_TARGET_DIR"' EXIT
bash crates/vulkan/build.sh
export OXE_VULKAN_QWEN_STEP=1
systemd-run --user --scope -p MemorySwapMax=0 -p MemoryMax=1G \
  "$CARGO_TARGET_DIR/qualify" "$NANBEIGE" "$DFLASH" "$MINICPM"
systemd-run --user --scope -p MemorySwapMax=0 -p MemoryMax=6G \
  "$CARGO_TARGET_DIR/control" "$NANBEIGE"
```

Omit all GGUF arguments to qualify synthetic fixtures alone. The opt-in applies only to qualify. With no ICD the enabled harness exits with a loader error. Normal workspace builds have no dependency on the harness, Vulkan headers or shader tools.
