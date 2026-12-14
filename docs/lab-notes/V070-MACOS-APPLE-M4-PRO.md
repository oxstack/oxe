# v0.7.0 native macOS arm64

Apple M4 Pro (12c, 48 GiB unified RAM, macOS aarch64)

Measured on macOS 27.2.1 with Clang 21 and Rust 1.100.1. The build targets
`aarch64-apple-darwin` with macOS 15 as the deployment minimum. The address
wait and wake calls require that minimum. All rates below are microbenchmarks.
No production checkpoint was used for generation or end-to-end token rates.

## Run it

Use the native developer tools, a native Rust toolchain and Python 3.

```sh
sh install.sh --check
cargo build --release --locked --bin oxe --bin oxe-server
target/release/oxe-server --model /path/to/model.gguf --host 127.0.0.1 --port 8080
```

The default binaries use CPU kernels. The optional Flash graph and full
workspace tests also need CMake, Ninja and libomp in the default arm64 prefix.
Build the pinned dependency with this checkout. Rebuild older caches to turn
off Accelerate in ggml. Its small-row reduction changed the reference router
weights. Keep the qualified compiler flags too. A generic architecture flag
alone changed the GDN reference on this toolchain.

```sh
brew install cmake ninja libomp
export OXF_GGML_PROD="$HOME/.cache/oxe/ggml-prod"
bash tools/ci/build_ggml_prod.sh "$(mktemp -d)"
cargo build --locked -p server --features flash --bin oxe-server
cargo test --locked -p kernels-sys
cargo test --workspace --locked
```

The release packaging command for the default binaries is
`bash tools/ci/package.sh oxe v0.7.0 dist target oxe oxe-server`.
It produces `oxe-v0.7.0-darwin-aarch64.tar.gz` and a SHA-256 sidecar.
The installer selects the archive by OS and architecture and skips systemd.
Archive publication and signing are separate release steps.

## Execution and validation boundaries

* The two sysctl performance levels reported eight performance cores and four
  efficiency cores. Decode requests interactive QoS for the performance-core
  workers. Wide prefill and DiT can use all twelve. QoS is a hint and the
  scheduler chooses actual placement.
* Darwin uses host VM counters for headroom, process resource usage for RSS
  and SIGTERM for orderly shutdown. Linux cgroup swap enforcement and
  parent-death signals are Linux-specific. Darwin cannot guarantee zero swap.
  Flash workers use bounded positional reads without fixed registrations.
* All 19 assembly sources under `kernels-sys/csrc` build through nine
  translation units, including the separate Qwen graph object. Assembly
  entry points use Mach-O names. Linux Clang cross-assembly matched all nine
  baseline ELF objects byte for byte after spelling the original floating
  zero immediate as `#0.0` for Clang in both inputs. This checks code
  generation. Native Linux runtime performance needs separate measurements.
* The native kernel suite passed 64 active tests. The differential checks
  require bitwise equality with the local reference, including KV8 and F16.
  Q4_K, Q5_K, Q6_K and Q8_0 cover 1 through 128 lanes. Q3_K covers the same
  logical widths in calls of up to 16 lanes and checks rejection above 16.
  Separate Wave 5 assembly-on and assembly-off builds emitted identical
  4,998,016-byte snapshots with SHA-256
  `4ac1152e3fd7df0734d322ef2df29ded4bb1934e7412fb489f102463295ef934`.
* Quantized GEMV needs separate multiply and add. Attention score scaling
  needs the contracted operation on this build, including the short tail.
  The KV8 verification fixture exposed a mismatch at position 146 when
  those paths used different rounding. The long-context state fixtures use
  distinct native math-library and kernel fingerprints. The 0-ULP results
  apply to the tested paths within the native build. They do not establish
  identical full-model logits or transferable cached states across OSes.

## Reproduce the probes

```sh
bash tools/lab/macos/cpu.sh
sysctl hw.optional.arm | grep SME
cd tools/lab/macos
d=$(mktemp -d)
clang -march=armv9.2-a+sme -c sme.S -o "$d/sme.o"
clang++ -O3 -std=c++17 sme.cpp "$d/sme.o" -o "$d/sme"
"$d/sme"
clang++ -std=c++17 -fobjc-arc -framework Metal -framework Foundation metal.mm -o "$d/metal"
"$d/metal"
```

## HTTP smoke tests

The release server loaded the test kit's three-block MiniCPM5 fixture with
synthetic weights, a 512-entry test vocabulary, a chat template, context 1024
and speculation disabled. Its startup log reported eight decode and twelve
prefill workers. An HTTP/1.1 loopback client sent the same one-message
request (`hi`, temperature 0, eight output tokens) 31 times per mode.
All 62 requests returned 200 and every streamed response ended in `[DONE]`.
After excluding the first call in each series, the median elapsed time
through the complete body was 1.19 ms for JSON and 1.23 ms for SSE. These
include cached prompt reuse and synthetic-model execution. They cannot
isolate protocol overhead or predict large-model latency. Other tests
were running concurrently.

Peak RSS was 26.05 MiB. After two seconds of settling, RSS went from
26,640 to 26,656 KiB over ten idle seconds. Both samples reported 0.0% CPU
and 0.67 seconds of accumulated CPU time. This is a small-process idle check.
Darwin has no equivalent of a Linux `MemorySwapMax=0` cgroup.

`python3 -I tools/ci/test_images.py` with debug binaries exercised supervised
chat → image → chat switching, identical strict PNGs, JSON edits in fast
mode, multipart edits in turbo mode and rejection of an oversized manifest.
It uses the miniature image graph and a text stub. Testing production
Ideogram and FLUX weights remains separate.

## CPU methodology

The quantized harness uses seeded packed records with finite scales at
K = N = 2048 per worker. It rotates variant order across seven trials and
checks every output byte against the dispatched lane kernel. M = 1 traverses
four weight copies per worker. Effective GB/s counts packed weight bytes,
including scales, once per traversal. Cache hits contribute to this rate.
M = 128 uses one copy per worker and reports 2MNK operations per worker.
The reference dispatch processes that batch eight lanes at a time.
Worker counts use OpenMP without hard affinity.

The wide integer experiment uses packed 8 × 8 SMMLA tiles at M = 4096,
N = K = 4608. Timings include stores and omit packing and dequantization.
Every output must equal 9216. One warmup precedes seven timed runs.
The operation count is 173,946,175,488 per run.

## Accelerator methodology

The feature probes reported SME and SME2, with SME2.1 absent. FP32,
BF16-to-FP32, FP16-to-FP32, INT8-to-INT32 and INT16-to-INT32 outer
products were advertised. Direct FP16-to-FP16 and BF16-to-BF16 were absent.
The standalone SME program measured a 512-bit streaming vector length.
One thread performs 262,144 iterations of 32 FP32 FMOPA instructions across
four 16 × 16 accumulators, including mode switches and final stores.
It checks every result against 2,097,152.

The default Metal device reported unified memory and a recommended working
set of 40,200,896,512 bytes (37.44 GiB), distinct from physical capacity.
Each of 32,768 SIMD groups (width 32) executes 128 dependent half-precision
8 × 8 × 8 matrix multiply-accumulates. Every result must equal 16.
Command-buffer GPU timestamps exclude host submission and validation.
Both probes use one warmup and seven timings and count two operations per
multiply-add. These rates apply to different precisions and dependency
chains. Neither is a hardware peak or an inference backend.

## Results

Each value is the median of three run medians after the test jobs finished.
The variant generator replaces LDNP with LDP in the Wave 14 trial.
The stock column retains the original mix of loads. Hint columns add
PLDL1STRM one packed record ahead at the indicated byte spacing. The
128-byte Q8_0 variant also splits the integer accumulator chains.
VL is the production lane entry point. A dash means no trial for that leaf.

### Decode at M = 1, effective GB/s

| Workers | Format | VL | W14 stock | LDP | LDP + 64 | LDP + 128 | W12 | W13 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | Q4_K | 233.29 | 236.51 | 225.37 | 202.70 | 231.91 | 234.77 | 233.65 |
| 8 | Q5_K | 223.20 | 220.82 | 222.46 | 213.66 | 219.99 | — | — |
| 8 | Q6_K | 246.03 | 244.15 | 244.46 | 201.31 | 240.13 | 243.50 | 247.74 |
| 8 | Q8_0 | 243.93 | 247.15 | 235.44 | 247.37 | 240.03 | — | — |
| 12 | Q4_K | 203.66 | 200.94 | 197.79 | 172.11 | 199.06 | 200.05 | 202.83 |
| 12 | Q5_K | 174.21 | 174.05 | 173.85 | 173.21 | 173.23 | — | — |
| 12 | Q6_K | 197.46 | 200.86 | 199.02 | 164.69 | 194.81 | 193.54 | 194.93 |
| 12 | Q8_0 | 218.22 | 214.19 | 203.04 | 208.71 | 208.16 | — | — |

### Verify at M = 128, Gop/s

| Workers | Format | VL | W14 stock | LDP | LDP + 64 | LDP + 128 | W12 | W13 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | Q4_K | 2083.17 | 1104.07 | 1117.37 | 1111.10 | 1114.83 | — | — |
| 8 | Q5_K | 1595.37 | 715.86 | 707.32 | 686.42 | 697.79 | — | — |
| 8 | Q6_K | 1967.37 | 735.80 | 746.76 | 731.34 | 738.61 | — | — |
| 8 | Q8_0 | 2662.34 | 1787.54 | 1723.27 | 1718.29 | 1773.45 | — | — |
| 12 | Q4_K | 1636.34 | 962.71 | 888.92 | 848.11 | 894.03 | — | — |
| 12 | Q5_K | 1240.33 | 585.03 | 625.89 | 606.61 | 580.92 | — | — |
| 12 | Q6_K | 1604.28 | 653.94 | 645.42 | 634.47 | 659.64 | — | — |
| 12 | Q8_0 | 2063.62 | 1384.05 | 1421.21 | 1429.33 | 1368.68 | — | — |

### Matrix arithmetic

| Probe | Workers | Median ms | Rate | Range of run medians |
|---|---:|---:|---:|---:|
| INT8 SMMLA | 8 | 44.303 | 3.926 TOPS | 3.830–3.927 |
| INT8 SMMLA | 12 | 50.716 | 3.430 TOPS | 3.377–4.066 |
| FP32 SME FMOPA | 1 | 2.154 | 1.994 TFLOPS | 1.968–2.008 |
| FP16 Metal | 32,768 groups | 2.414 | 1.779 TFLOPS | 1.326–2.402 |

## Implications for Linux

1. Separate temporal loads from prefetch policy. At eight workers, Q6_K
   LDP and stock were within 0.2% of one another. Adding hints every 64 bytes
   reduced LDP throughput from 244.46 to 201.31 GB/s. The Darwin K = 2048
   path uses unhinted LDP. Keep the existing Linux sequence until local tests
   on each CPU show a benefit. Q4_K and Q8_0 also show why replacing LDNP
   globally would be premature.
2. For M = 128 the eight-lane VL loop beat each wide trial across all four
   formats. Keep the lane count, reduction order and cache traffic visible
   in Linux comparisons. Eight workers led on median throughput here, but
   twelve reached the best single SMMLA run. Static OpenMP partitioning,
   worker placement and unequal core speeds can affect the final barrier.
   Recheck whole-prompt throughput before tuning the wide pool.
3. Treat SME support and streaming vector length as runtime properties.
   A Linux prototype should validate OS support and ZA preservation, then
   measure mode changes, panel packing and stores with real shapes. The
   measured FP32 tile does not prove strict quantized parity.
4. For Vulkan, compare equivalent subgroup matrix shapes and precision
   only where the device exposes them. Include dispatch, synchronization
   and shared-memory traffic in a second wall-clock measurement. The wide
   Metal timing range and the dependent chain make extrapolating to GPU
   peak or CPU/GPU overlap unreliable. Keep strict CPU output comparisons
   and resident-memory measurements in any offload experiment.
