# v0.8.0 Track 1 · Persistent Core ML image projections on M4 Pro

16 December 2026 · preview based on [8f3a8b6](https://github.com/oxstack/oxe/commit/8f3a8b62027a07cf38b3f7e1625b935b73117cbd) · 48 GiB Apple M4 Pro · macOS 27.2.1 (26B131) · Rust 1.100.1

**Keep automatic routing off.** At 1024 rows, the Qwen3-VL gate took 17.823 ms on resident Metal, 15.516 ms on per-tensor W8 and 16.252 ms on per-channel W8. Per-channel scaling reduced relative L2 from 0.565% to 0.399%. At 512 rows its advantage over Metal was just 0.169 ms. Neither speedup covers a one-off compile. Even at 1024 rows, recovering the 624.791 ms per-channel setup cost at 1.571 ms saved per run takes about 398 uses against an already resident Metal baseline.

All whole FFNs were slower on this machine. Uniform 4-bit palettization also raised FFN relative L2 to about 15.3%. Only per-channel W8 is wired into the approximate image clients. `OXE_ANE=on` tries Qwen gate and up at 512 or 1024 rows. Adding `OXE_ANE_IMAGE_FFN=1` selects the slower whole-FFN experiment instead, including DiT. Both routes admit block zero only. A scan of every layer would otherwise evict the beginning of the model on every pass. Strict image paths, `off` and `auto` stay unchanged.

## Warm wall time

[All 48 measurements](V080-M4-ANE-PERSISTENT-IMAGE-FFN.csv) include setup, first prediction, warm median, speedup, maximum absolute error, relative L2, cosine, cumulative peak RSS in bytes, Mach port names and file descriptors. Count 1 means a single projection and 3 means one complete SwiGLU FFN. Widths 4096 and 4608 correspond to Qwen3-VL-8B and Ideogram 4.6 DiT. Both expand to 12288.

| K | Rows | Operation | Metal ms | Tensor W8 ms | Channel W8 ms | Palette ms | Channel speedup | Channel max abs | Channel rel L2 | Channel cosine |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 256 | Gate | 4.646 | 4.788 | 4.955 | 4.790 | 0.9376× | 0.0152327 | 0.399% | 0.999992056 |
| 4096 | 256 | FFN | 13.871 | 22.131 | 22.236 | 22.317 | 0.6238× | 0.0233235 | 1.661% | 0.999861984 |
| 4096 | 512 | Gate | 9.030 | 8.623 | 8.861 | 8.467 | 1.0191× | 0.0155083 | 0.399% | 0.999992042 |
| 4096 | 512 | FFN | 27.170 | 41.854 | 41.952 | 41.870 | 0.6477× | 0.0283002 | 1.661% | 0.999862129 |
| 4096 | 1024 | Gate | 17.823 | 15.516 | 16.252 | 16.228 | 1.0967× | 0.0166922 | 0.399% | 0.999992040 |
| 4096 | 1024 | FFN | 53.806 | 81.871 | 81.919 | 81.704 | 0.6568× | 0.0283002 | 1.664% | 0.999861622 |
| 4608 | 256 | Gate | 5.235 | 6.484 | 6.406 | 6.472 | 0.8173× | 0.0147130 | 0.399% | 0.999992037 |
| 4608 | 256 | FFN | 15.534 | 25.760 | 25.748 | 25.831 | 0.6033× | 0.0244275 | 1.663% | 0.999861652 |
| 4608 | 512 | Gate | 10.175 | 11.329 | 12.131 | 11.548 | 0.8387× | 0.0169780 | 0.399% | 0.999992052 |
| 4608 | 512 | FFN | 30.493 | 48.773 | 48.841 | 48.794 | 0.6243× | 0.0244275 | 1.661% | 0.999862049 |
| 4608 | 1024 | Gate | 20.065 | 21.663 | 22.407 | 22.389 | 0.8955× | 0.0169780 | 0.399% | 0.999992053 |
| 4608 | 1024 | FFN | 60.416 | 94.982 | 95.169 | 95.165 | 0.6348× | 0.0244275 | 1.660% | 0.999862144 |

## Measurement boundaries

Run from the repository root on Apple Silicon with the Apple SDK.

```sh
cargo +1.100.1 run --locked --release -p oxe-ane --features bench-image --example image > measurements.csv
otool -L target/release/examples/image
```

The [harness](../../crates/oxe-ane/examples/image/main.rs) generates deterministic FP16 weights with varying output-channel ranges and FP32 activations. The reference uses Accelerate SGEMM on the original weights expanded to FP32, with FP32 SiLU and multiply. Errors cover all output elements. These are synthetic shape tests. They establish neither checkpoint quality nor end-to-end image latency.

* Metal runs the repository's resident panel16 kernel with FP32 buffers and one synchronous command buffer, including a device SwiGLU kernel for the FFN. Setup includes pipeline creation, buffers and weight packing.
* Core ML setup starts from staged FP16 weights and includes compression, MIL serialization, model loading and compute-plan checks. This is an empty application cache. macOS framework caches may be warm. The first prediction includes lazy IOSurface allocation. File reads and GGUF dequantization are outside the timer.
* Both paths discard the first two calls and report the median of seven wall times. Each ANE call includes the LRU hit, token-major FP32 input conversion, synchronous prediction and FP32 output conversion into a reusable destination. Client-side output allocation, model identity lookup and lock acquisition are excluded. Metal starts and ends in shared FP32 buffers. Speedup divides like-for-like Metal time by ANE time.
* Per-tensor and per-output-channel W8 use symmetric signed codes. The 4-bit LUT holds 16 uniformly spaced values per matrix. One FFN prediction contains gate, up, SiLU, multiply and down. The plan must prefer ANE for all five operations. Core ML controls internal scheduling and memory traffic. One prediction does not prove a single hardware dispatch or on-chip residency.
* The bridge verifies the returned pixel buffer matches the supplied output backing. At 256×4096→12288→4096, passing the intermediate directly between two W8 projections matched separate FP32 readback and re-entry element for element. This isolates layout reuse from FFN math.

## Residency and release

The process shares a four-entry LRU with a 1536 MiB accounting limit. Each entry charges two dense FP16 copies of the weights, both IO buffers and three full hidden activations. Compiler temporaries and framework-private storage can exceed that estimate. A miss requires 2 GiB available for a projection or 4 GiB for an FFN. Qwen uses a SHA-256 digest of the immutable opened GGUF file stamp and projection roles. DiT assigns an identity per opened shard set, so reopening starts cold. Both include graph type, precision and shape. A busy cache, unsupported shape, missing device, rejected plan or failed prediction falls back to the existing implementation.

Peak RSS was 3,445,473,280 bytes (3.21 GiB) for the entire benchmark process, including synthetic weights, FP32 reference, Metal and Core ML. Each of five further cycles compiled six projection keys and made eight predictions per key. The harness touched the oldest key before eviction and checked which four survived. After each cache drop and 250 ms settle, all five samples showed **100 Mach port names, 7 open FDs and the same peak RSS**. That is zero observed net handle growth over the repeated cycles. Counts include macOS runtime resources. They cannot rule out every framework-internal reference. The release benchmark and debug Qwen and DiT executables linked only system libraries.
