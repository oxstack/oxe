# V011-HYDRA-OXEZ-PHOTON-1

Base `00cbddd2`. This branch is a qualification candidate. The image paths change execution. The codec and planner are independent libraries with offline tools. Neither changes target decoding, KV ownership or the on-disk GGUF loader.

## PHOTON

* The native Ideogram projection handles four input rows per weight load. Each dot retains eight independent FP32 sums, adds the tail to the same lanes and folds left to right in FP64 before the FP32 bias addition. Single-row embeddings partition output columns. The same arithmetic covers RMS normalization and four-key score batches. The existing relaxed kernels retain their own FMA and softmax policies. The compiler emitted paired NEON FMUL and FADD instructions in an optimized AArch64 assembly check.
* The strict QKV epilogue writes normalized, rotated keys and copied values to contiguous per-head planes. Device hooks still receive interleaved rows. After a declined relaxed device projection, the CPU packs once. For 1,024 rows and width 4,608, copying K and V once writes 37,748,736 bytes. Gathering once for each of 16 full query panels would write 603,979,776 bytes. This is layout arithmetic for the prior gather case. The original strict loop read strided rows. Below eight queries, above 64 MiB scratch or on reserve failure the CPU reads strided rows. Long grids retain the FP64 panel sum.
* Two-level SMMLA keeps 2×2 pair order through the integer subscale multiply-add. The shared vector epilogue retains the three rounding orders and strided accumulation. The Rust wrapper checks group, scale and output extents. Eligible Apple SME calls wait on the engine mutex. Measure contention and tail latency before deployment.
* Encoder tile I/O uses a persistent AArch64 team. The streamed encoder uses 64-column panels with a bounded last scatter. If a pool is unavailable these paths execute inline. The Apple DiT packer uses the existing persistent team.
* Klein projection, pointwise convolution and Winograd product use four SIMD groups per 32×32 tile. Each owns 16×16 and alternates two half-precision operand banks with FP32 MMA. Embedding tails retain global accumulation order. The 512-channel mid-block attention kernel computes each score once and broadcasts probabilities, scale and mass via 512 bytes of shared memory. Each group carries 32 FP32 numerator elements per lane, down from 128. Check actual register use with GPU counters.
* The Klein default constructor and unrecognized modes use FP32 projected storage. Only explicit `fast` and `turbo` requests on the existing resident route select the separately compiled FP16 projection pipeline. The projected allocation falls from 486 MiB to 243 MiB. Hidden state and MMA remain FP32. Rounding can accumulate over the full schedule. Compare final latents and pixels as well as individual blocks.

## OXE-Z v1

The dependency-free library encodes 1–2,048 complete blocks per page. Concatenate pages and consume them with `decode_next`. The single-page `decode` rejects trailing bytes. All multibyte integers are little endian. The page header contains ASCII OXEZ, version byte 1, GGML type byte and a 16-bit block count.

| Type | Bytes per block | Physical streams in block order |
| --- | ---: | --- |
| Q4_K | 144 | 4 scale bytes, 12 packed scale/min bytes, 128 bytes of nibble codes |
| Q6_K | 210 | 128 low nibble bytes, 64 high two-bit bytes, 16 subscales, 2 scale bytes |
| Q8_0 | 34 | 2 scale bytes, 32 signed codes |

Scale streams remain opaque. Gray coding each packed 2- or 4-bit field and zigzag coding signed bytes makes the central bins share high planes. Eight consecutive symbols form one byte per plane, least significant plane first. Each stream uses tag 0 for literal bytes, 1 for a repeated byte or 2 for rANS when smaller. Lengths follow from the block count and layout.

A coded stream has a 16-bit alphabet count, ascending byte and 16-bit frequency pairs totaling 4096, a 32-bit payload length, 32 initial 32-bit states and refill bytes. Lane i owns positions i modulo 32. Decode a group, then consume refills in increasing lane order until each state reaches 2²³. All states must finish at 2²³ with no remaining bytes. This layout targets SIMD32, four HVX workers or NEON lane groups. The current implementation is portable Rust. The format has no embedded integrity digest. Verify source bytes or an external digest when persisting pages.

```sh
cargo build --release --locked -p oxez -p hydra
target/release/oxez-census model.gguf 8
python3 -I crates/oxez/tests/synthetic_gguf.py > synthetic.gguf
target/release/oxez-census synthetic.gguf 4
```

The census reads little-endian GGUF v2/v3 by offset. It bounds metadata, validates block rows and processes at most two pages per requested worker per batch, up to 32 workers. The tensor total excludes known gaps. The file total includes unchanged header and alignment bytes. Unknown types pass through with their physical extent including any following padding. The packed byte count sums actual page lengths and unchanged bytes. This estimates storage savings before any external index or re-alignment. H0 is byte entropy averaged over coded tensors. Verified GB/s divides original coded bytes by decode wall time including thread startup and byte comparison. I/O, histogramming and encoding are excluded.

### Synthetic release measurement

An x86-64 development host processed 65,536 blocks per type, with one deterministic 2,048-block page repeated 32 times per tensor. The generator uses clipped Gaussian codes with standard deviations 2, 8 and 23 respectively. It exercises byte layouts without a trained model. Fixture SHA-256 is `6c88b01550ae03af043cc7e1b1ca6755326b4993dfde5f3da4b4372840a411c1`.

| Input | Original bytes | Packed bytes | Saved | Packed bits per weight |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 9,437,184 | 7,572,896 | 19.75% | 3.6110 |
| Q6_K | 13,762,560 | 12,132,736 | 11.84% | 5.7853 |
| Q8_0 | 2,228,224 | 1,798,080 | 19.30% | 6.8591 |
| Whole file | 25,428,128 | 21,503,872 | 15.43% | 4.8253 |

One worker measured 0.3251 GB/s in one run. Four workers measured 1.1556, 1.1662 and 1.1541 GB/s. Each run recovered all coded bytes. Physical bandwidth, model compression and inference speed remain open measurements.

## HYDRA

```sh
target/release/hydra-sim > synthetic.tsv
target/release/hydra-sim routes.tsv curve.txt l6.txt l8.txt
```

The implicit target root commits one token. Each edge adds its unconditional reach-and-accept probability. At each step the planner chooses the eligible edge with greatest marginal commits per microsecond, requiring a strict improvement over current commits per microsecond. Positive-mass free edges qualify. Cost includes the width-curve increment, one KV read, each new layer/expert pair and one GDN fork reload for each additional child of a parent. This is a greedy marginal optimizer. It does not certify a global optimum over all subsets.

The first trace row contains `- 0 1` followed by one field per layer. Subsequent rows contain parent index (or `-` for the implicit root), token, unconditional mass and layer fields. Node indices start at zero after the root. Each layer is a comma-separated list of expert IDs or `-` for dense. Parents precede children. Sibling masses must sum to at most their parent's mass. Curve files contain 36 whitespace-separated microsecond values, in order of per-expert cost, fork reload, KV read and 33 nondecreasing base times for widths 1–33. Avoid double counting these items in base times.

M is a draft-node budget. The union column measures the root and first M trace nodes. Active indices show the optimized subset of the entire proposal pool under that budget. Thresholds are the minimum masses at admission. Optional L6 and L8 files supply one updated mass per original node. At a checkpoint retain the actual dispatched prefix union and cost, scale the remaining width, fork and KV charges by the fraction of layers left, and reprice suffix experts. Dropped edges and their descendants cannot reappear. Callers must retain speculative KV privately until verification and discard pruned state.

Without files the simulator runs 384 illustrative cases across four chip labels, three model shapes and M from 1 to 32. The 32-layer generator retains each parent expert with probability 5/8, then fills distinct slots uniformly. At M=32 the mean unions including root were 122.281 for MiniCPM5 (160 experts, top 16), 87.531 for Qwen4 (256 experts, top 8) and zero for dense Nanbeige. Built-in latency curves are synthetic assumptions. Supply measured curves and router traces for chip decisions.

The strict walk follows only target-selected tokens and returns a mismatch or bonus token. Greedy ties take the lowest index. For proposals actually drawn from q, use independent uniforms for acceptance with min(1,p/q) and resampling from normalized positive p−q. Impossible proposals return errors. Identical distributions always accept. Use point or sibling coupling for deterministic candidates, including candidates selected using route information. Never reuse the unconditioned draft law after selection changes it.

## Verification and physical qualification

The development host ran 53 image tests, 40 GEMM tests and 27 encoder tests under AArch64 Linux emulation, with 13 ignored tests. Native x86-64 image execution reaches an architecture refusal stub. The host ran six planner/verifier tests and four codec tests, including every pair of three-token quarter-grid distributions, repeated pruning, SHA-256 checks using the system digest utility, lane tails, damaged framing and mixed GGUF accounting. Formatting, Clippy with warnings denied, environment documentation and repository scanning are release checks.

```sh
cargo fmt --check
cargo clippy --locked -p image-dit -p int8-gemm -p qwen3-te -p image-flow -p oxe-gpu -p oxez -p hydra --all-targets -- -D warnings
cargo test --locked -p image-dit -p int8-gemm -p qwen3-te -p oxez -p hydra
cargo test --locked -p gguf --test env_documented
python3 -I tools/ci/scan_tree.py
```

1. On Apple M4 Pro run the Metal image tests with the image feature, including the ignored `klein_precision_pipeline_creation`, plus `metal_klein` resident parity and the SME contention test. Check strict/fast/strict isolation, full-schedule drift, pipeline limits, memory growth and latency. Run the full ABBA fixture only with its documented memory headroom.
2. On Snapdragon X Elite and Snapdragon X Plus compare native strict Ideogram against the base on identical seeds, conditioning, grid and 12-step schedule. Record per-stage wall time, peak RSS and end-to-end output parity. Check the persistent I/O team on device, cancellation and graceful shutdown.
3. On Apple M2 Linux exercise native CPU projection and encoder dispatch with the available ISA. Verify partial tiles, worker counts, long grids and the strided path.
4. On all four systems repeat the census on real Qwen4, MiniCPM5 and Nanbeige files, keeping quantizations and model hashes fixed. Collect per-layer routes, held-out acceptance masses, width timings and KV/fork costs. Replay the same workloads and compare predicted and observed commit rates before adopting any shape. The local runs did not exercise physical accelerators or real checkpoints.
