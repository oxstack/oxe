# Oryon assembly lab on Snapdragon X Plus

The production change replaces one four-register load with two paired loads and a pointer increment in the Q4_K four-pair loop. This handles seven or eight tokens. On the eight-core X Plus it saved **8.7–10.0% of cycles per weight block** in the tested expert panels. The result applies to the CPU kernel. The [measurements](V090-NIGHT-ORYON-ASM-FORTRAN.json) separate this from server throughput.

Baseline [e71461ed](https://github.com/oxstack/oxe/commit/e71461eda40000093c9227f09175dd5d035081d9), Linux AArch64, 32 GiB, GCC 16.1.1 and Clang 23.1.5. Neither gfortran nor flang was available. No packages were installed. The server builds used the same release profile with Rust LTO and debug info disabled for build headroom. The native archives retain their project flags. Only the inline assembly in `oxe_vl_q4k_asm.inc` changes production code.

## Q4_K release objects

Each block represents 256 weights. Bandwidth counts the 144 packed bytes once per block, in decimal GB/s. This is useful throughput over reused panels. Actual memory-controller traffic was not measured.

| Shape | T | Base cycles | New cycles | Base GB/s | New GB/s |
|---|---:|---:|---:|---:|---:|
| Down | 7 | 60.21 | 54.80 | 5.65 | 6.20 |
| Down | 8 | 60.37 | 55.12 | 5.64 | 6.17 |
| Gate and up | 7 | 57.20 | 51.48 | 5.94 | 6.62 |
| Gate and up | 8 | 57.63 | 51.95 | 5.90 | 6.56 |

The harness links the baseline release archive and a renamed copy of the branch's compiled shim. Down uses 2,048 rows of width 512. The paired entry uses two 512 × 2,048 projections and includes SwiGLU and Q8_K quantization. Timings use the last randomized fixture. Each shape and T also compares 56 randomized matrix pairs and eight real expert pairs with fresh quantized activations. Real inputs come from layer 10 gate and up of Qwen4-35B-A3B UD-Q4_K_S, first shard, experts 0–7. Down reshapes those blocks to width 512. Its data does not come from a native Q4_K down tensor. The comparisons cover the full down outputs, the paired entry's final scratch panels and both quantized halves. Every compared byte matched. Repeating the deterministic suite does not add independent fixtures.

### What changed in the loop

`ExpertLayout::for_weight` selects Repack8x8 for Q3_K through Q6_K on AArch64. R4 applies to other formats. The Wave 10 gate/up path already interleaves the activation once across both projections. The change operates on the staged activation loads. The first pair reads offsets 0 and 16, the second reads 32 and 48, then the pointer advances 64 bytes. The same four vectors feed the same SMMLAs. No extra memory, alignment assumption, reduction, prefetch or floating-point operation is introduced. With seven tokens the last pair still duplicates the last token.

The broad experiment in `panels.sh sweep` switches Q3_K and Q5_K streaming L1 hints to L2 keep, and replaces four-vector LD1s with paired loads in Q4_K and Q6_K. It measures the verify-lane API at T=1–8, plus the existing paired Q4_K and Q6_K entries. There is no equivalent Q5_K gate/up entry in that dispatch. Some shapes take other specializations. A timing difference on those paths can reflect noise or layout. The production change is limited to the separately remeasured four-pair case.

## Other candidates

All additional assembly stays under [tools/night-oryon](../../tools/night-oryon). The harness compares bit patterns before accepting each run. Variants use GCC and Clang at `-O3 -mcpu=native`. The routed C++ loop retains FP contraction. The standalone ggml dot, GDN, WY and score comparisons disable implicit contraction and retain explicit NEON FMA intrinsics.

| Work per timing unit | GCC cycles | Clang cycles | Assembly cycles |
|---|---:|---:|---:|
| Q2_K routed, 256 weights, T=1 | 50.54 | 59.04 | 25.17 |
| Q2_0 routed, 64 weights, T=1 | 12.32 | 9.83 | 8.30 |
| Q2_0 routed, T=2 | 15.62 | 13.89 | 12.32 |
| Q2_0 routed, T=3 | 19.65 | 18.38 | 16.35 |
| Q2_0 routed, T=4 | 22.85 | 23.07 | 20.39 |
| Q2_0 routed, T=8 | 38.31 | 41.91 | 36.51 |
| GDN, four rows of width 128 | 279.28 | 283.87 | 211.55 existing, 210.89 unrolled |
| WY, 64 × 128 solve including reset | 30,200 | 30,361 | 23,091 |
| QSA, four widened keys × four heads | 142.29 | 140.07 | 138.69 existing |

* **Q2_K** uses four integer chains, paired activation loads, widening minima products and the same final FMUL, FNMSUB and FMADD sequence as GCC. The singleton specialization matched 16,384 row results. The large gain warrants a native checkpoint test.
* **Q2_0** loads 16 bytes once, expands four groups with TBL, shares them across lanes and combines integer sums with ADDP before two ordered FMADDs. The routed test covers 512 eight-row calls per T at widths from 64 to 2,048. The separate ggml dot accumulates four FP lanes and folds at the end. Its assembly matched 6,144 calls but did not beat Clang consistently. Substituting that reduction in the routed kernel would change rounding.
* **Weight coverage** includes 1,024 Q8_0 chunks from the Qwen4 layer 0 attention injection tensor, used as second operands and separately requantized into Q2 fixtures. The local Qwen4 GGUF shards had no native Q2_K or Q2_0 tensors. IQ2_M is a different format. No GSQ-RCO end-to-end claim follows.
* **GDN** compares 2,048 full 128 × 128 heads including state, output and delta. Full unrolling saves too little over the existing stack-free four-row path. The lab specializes the ordinary out-of-place store case. Journal replay and discard paths stay unchanged.
* **WY** doubles the column tile from 32 to 64, retaining the ordered FMLS chain. The 1,024 comparisons use contiguous synthetic input, fixed chunk size and explicit rounded initial multiply. The graph also supports strided input and short tails. This experiment does not establish whole-graph performance or equivalence under every contraction setting.
* **QSA** uses the existing score leaf and a matched NEON implementation for 1,024 synthetic cases. The four query loads have a 512-byte stride. Pairing adjacent registers there would read different values. The score leaf alone excludes sparse selection and paging.
* **Q6_K** compares partials and both endpoints on 4,096 native output rows with randomized activations. Replacing two ADDVs and a ZIP with two ADDPs and trying L1 keep, L1 stream and L2 keep gave small changes compared with variation between runs. The full certified scan was left alone.

## Release disassembly

In the four-pair `oxe_gu_panel<4>` Q4_K backedge, objdump shows 90 instructions at 0xa1274c–0xa128b0 in the baseline and 106 at 0xa1280c–0xa129b0 in the branch. Eight LD1s become 16 LDPs and eight ADDs. Both have 32 SMMLAs, eight FMLAs, zero SP-relative operations and no horizontal reductions in this inner loop. The larger instruction count still wins on the tested Oryon. The whole function has 210 SP-relative operations in both builds, including staging and other paths.

The static symbol counts in the JSON include all paths. The 8×8 Q3_K through Q6_K GEMM symbols contain 64, 64, 16 and 64 SMMLAs respectively. The Q3_K single-lane wrapper calls a separate dot leaf. The Q4_K through Q6_K GEMV symbols each contain 32 SDOTs. The Q2 row dispatcher stages sums on the stack when writing the output row. Those stores do not establish a spill on every K iteration. The plane interval leaf already has 14 paired vector loads and two L1 keep hints. The GDN slab, pending replay and QSA score leaves have no SP-relative accesses. The pending journal and FFN scheduling code reach these native kernels through separate dispatch paths. No aliasing or prefetch change was justified by instruction counts alone.

## Live strict controls

The isolated CPU server used 127.0.0.1 port 18093, cores 4–5, context 1,024, private HOME, two OpenMP threads, no idle reprefill, echo off and zero parked session RAM. Each main/branch pair started fresh processes with an existing private weight cache. Three pairs per model used the same prompt “The sequence of the first ten prime numbers”, temperature zero, 32 generated tokens, no prompt reuse and returned token IDs. Throughput uses server timings. The host ran concurrent builds and tests.

| Model | Input tokens | Main prefill tok/s | Branch prefill tok/s | Main decode tok/s | Branch decode tok/s | Peak VmHWM MiB main / branch |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5-1B Q4_K_M plain | 8 | 45.24 | 46.19 | 28.76 | 28.50 | 789.75 / 789.75 |
| Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M, depth 7 | 9 | 18.28 | 14.97 | 10.74 | 10.91 | 4,953.12 / 4,892.99 |

All three pairs matched exactly for each model. All six Nanbeige outputs also matched independent plain greedy decoding on the branch with speculation disabled. The JSON records a digest per token sequence, per-run timings and draft counts. The two short prompts are controls. These runs do not establish an end-to-end speedup, especially for Qwen4 routed experts. The Nanbeige prefill median fell and MiniCPM5 decode ranged from 25.03 to 33.16 tok/s. No server-side trace established how often the four-pair specialization ran.

All 12 measured processes reported VmSwap 0 B with MemorySwapMax=0. Each had zero additional user and system CPU ticks over a three-second idle window starting 400 ms after the response, or 0.00% at that resolution. Host swap was already in use. The first Nanbeige cache build hit the isolated 6,500 MiB cgroup limit after writing the cache. Subsequent launches used that completed cache under the same limit. The peak figures above describe those launches only. The live service on port 8090 was excluded from every benchmark.

## Reproduction on Linux AArch64

Use an isolated target directory and a separate checkout of the pinned baseline. Save its archives before building the branch. Use the same toolchains on both sides. The input script expects the first Qwen4-35B-A3B UD-Q4_K_S GGUF shard. Keep the resulting tensor excerpts private and remove the target directory after the run.

```bash
export CARGO_TARGET_DIR="$(mktemp -d)"
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_LTO=off
d=$CARGO_TARGET_DIR
(cd "$BASELINE_CHECKOUT" && cargo build --release --locked -p server --features flash,resident)
mkdir "$d/base-archive"
cp "$d"/release/build/kernels-sys/*/out/liboxe*.a "$d/base-archive/"
cp "$d/release/oxe-server" "$d/baseline"
cargo build --release --locked -p server --features flash,resident
lab=tools/night-oryon
python3 -I "$lab/inputs.py" "$SHARD"
bash "$lab/build.sh"
python3 -I "$lab/audit.py" "$d/baseline" "$d/lab" > "$d/before.json"
python3 -I "$lab/audit.py" "$d/release/oxe-server" > "$d/after.json"
bash "$lab/panels.sh" sweep
for i in 1 2 3; do
    taskset -c 6 "$d/panels" > "$d/sweep$i.csv"
    taskset -c 6 "$d/lab" "$d/rows" "$d/plane" > "$d/final$i.csv"
done
bash "$lab/panels.sh"
for i in 1 2 3; do
    taskset -c 6 "$d/panels" "$d/gate" "$d/up" > "$d/actual$i.csv"
done
for group in actual sweep final; do
    python3 -I "$lab/summarize.py" "$d"/"$group"*.csv
done
```

Each microbenchmark runs one warm-up round and 15 measured rounds with rotating variant order. The summary takes the median of three run medians separately for cycles and GB/s. Linux perf_event_open counts user CPU cycles for the pinned thread. CLOCK_MONOTONIC_RAW includes descheduling. The shared host was busy and frequency was not locked. Different experiments can have different effective clocks. GB/s uses the logical byte counts in the harness and excludes extra traffic such as staging, cache refills and the WY reset copy. For GDN it counts state input and output only.

## Workspace checks

Formatting, workspace Clippy with warnings denied, and the SDK tree scan passed. The final locked workspace test run passed 1,912 tests with 120 ignored. The memlat differential fixture mounts an empty /tmp inside Bubblewrap. Its first run could not see the target binary. For the complete rerun, the Cargo output path resolved through a temporary symlink to a byte-identical copy outside /tmp. The test, sandbox and oracle stayed unchanged. All 52 fixture steps passed.
