# V011-SUPERNOVA-3 on Apple M4 Pro

Development measurements on Apple M4 Pro with 48 GiB unified memory.
The retained changes cover SME concurrency and three image kernels.
MiniCPM5 arithmetic, request-mode selection and disk caches are unchanged.

## Concurrent SME

The production change removes process-wide serialization from packed INT8
SMOPA. The router uses up to eight independent scratch leases. Both ACLE
entry points own private ZA state. The router reserves at most
`(80 × 4096 + 512) × 4` bytes per call, just over 10 MiB across all eight
slots. A ninth caller finding every slot busy waits on slot zero and stays
on SME. The packed path allocates no extra scratch.

Each cell below is elapsed milliseconds for 32,768 panels split evenly
between callers, K = 256, square output of the indicated side. Each worker
warms once, synchronizes on a barrier, checks every return and verifies the
final output against 4.0 for constant 0.125 inputs. Report the longest
worker interval. The release diagnostic is `apple::sme_contention` in
`int8-gemm` (ignored by default). Use an idle host and run the test with
`--ignored --nocapture --test-threads=1`. A uses the original blocking
mutex. Each block uses fresh test processes in A, B, B, A order. This is
aggregate throughput at fixed work. Model-level performance remains unmeasured.

### B with eight router slots

| Operation | Callers | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|---:|
| SMOPA 32 | 1 | 13.923 | 10.276 | 10.275 | 13.088 |
| SMOPA 32 | 2 | 18.384 | 10.140 | 10.215 | 18.751 |
| SMOPA 32 | 4 | 36.381 | 6.830 | 7.017 | 38.214 |
| SMOPA 32 | 8 | 37.702 | 4.628 | 3.649 | 35.327 |
| SMOPA 128 | 1 | 171.722 | 164.549 | 163.245 | 167.807 |
| SMOPA 128 | 2 | 226.043 | 86.287 | 86.767 | 199.961 |
| SMOPA 128 | 4 | 240.696 | 76.082 | 76.202 | 239.565 |
| SMOPA 128 | 8 | 243.300 | 61.396 | 61.228 | 240.700 |
| FMOPA 128 | 1 | 645.232 | 637.299 | 645.541 | 643.112 |
| FMOPA 128 | 2 | 744.781 | 384.564 | 386.557 | 726.256 |
| FMOPA 128 | 4 | 757.341 | 325.802 | 310.055 | 799.491 |
| FMOPA 128 | 8 | 787.905 | 255.576 | 256.502 | 782.553 |

### B without any leases

Rejected because simultaneous router scratch would scale with caller count.
The bounded variant preserves the gains at eight callers. Single-caller
router times are noisy.

| Operation | Callers | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|---:|
| SMOPA 32 | 1 | 14.361 | 10.283 | 10.282 | 13.539 |
| SMOPA 32 | 2 | 18.698 | 9.905 | 8.559 | 17.907 |
| SMOPA 32 | 4 | 38.313 | 5.924 | 5.368 | 36.269 |
| SMOPA 32 | 8 | 36.025 | 4.525 | 3.741 | 36.934 |
| SMOPA 128 | 1 | 172.291 | 162.489 | 164.871 | 169.244 |
| SMOPA 128 | 2 | 201.683 | 88.758 | 89.059 | 216.788 |
| SMOPA 128 | 4 | 238.705 | 75.362 | 74.364 | 244.496 |
| SMOPA 128 | 8 | 242.795 | 62.051 | 62.335 | 241.192 |
| FMOPA 128 | 1 | 639.046 | 644.435 | 672.947 | 649.389 |
| FMOPA 128 | 2 | 750.941 | 383.447 | 381.837 | 742.146 |
| FMOPA 128 | 4 | 806.873 | 321.596 | 311.826 | 765.638 |
| FMOPA 128 | 8 | 784.421 | 256.129 | 258.439 | 793.899 |

## Binary archive trial

A standalone Objective-C++ driver used the strict compact image library
(21 functions) and narrow MiniCPM5 library (56 functions, panel four,
single span) from the SUPERNOVA-2 experiment. Each fresh process started
timing before device initialization and stopped after constructing all
compute pipelines. A used the direct function API. B loaded a serialized
archive and required every descriptor to succeed with
`MTLPipelineOptionFailOnBinaryArchiveMiss`. Both compiled the library
from source. No system cache was cleared. Creation including serialization
took 1167.76 ms for MiniCPM5 and 414.04 ms for images.

| Library and pass, ms | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| MiniCPM5 first | 671.94 | 35.58 | 35.13 | 35.21 |
| MiniCPM5 repeat | 337.17 | 34.16 | 33.08 | 34.81 |
| Image first | 243.97 | 31.97 | 32.55 | 34.05 |
| Image repeat | 33.38 | 31.50 | 32.77 | 34.11 |

The first MiniCPM5 repeat spent 333.04 ms through library creation alone,
before the archive could participate. The sub-50 ms runs measure pipeline
setup only. Warm direct controls also reached that range. Drop the trial
because it did not isolate a repeatable large benefit over Metal's own
cache and would add first-run work and persistent files.

## PHOTON image qualification

The synthetic full-depth Klein 4B fixture has five double and twenty single
blocks. The 1024² trajectory uses 512 text and 4096 image tokens, four
Flux2 steps with Euler updates, and a fresh graph per arm. Setup and weight
conversion are excluded. These are the original PHOTON kernels on
`3e17837f` before the paired-stripe change. Strict stores projections in
FP32. Fast and turbo share the FP16 projection pipeline. The inputs to
matrix multiply are FP16 and accumulation is FP32 in both variants.

| 1024² | Step 1 ms | Step 2 ms | Step 3 ms | Step 4 ms | Wall s |
|---|---:|---:|---:|---:|---:|
| Strict | 14439.188 | 14348.354 | 14332.646 | 14346.477 | 57.46841 |
| Fast | 14505.194 | 14430.173 | 14410.611 | 14388.093 | 57.73563 |
| Turbo | 14829.732 | 14577.342 | 14392.591 | 14374.693 | 58.17601 |
| Strict | 14448.601 | 14349.553 | 14671.946 | 14720.954 | 58.19268 |

All outputs were finite. Repeated strict and the two relaxed arms each
matched within their precision class. Final latent strict versus relaxed
L2 was 1.4833344, maximum absolute difference 0.0110300 and PSNR 63.561 dB.
Each arm showed 0 B net live Metal growth. No consistent speed benefit
from FP16 storage. The [earlier four-step result](KLEIN-M4-W5-6M.md)
was 31.696 s. This checkout missed it. Builds were running during parts
of this qualification, so historical differences cannot be attributed
to a single change.

### Reduced shape trial

The production resident graph accepts only 4096 image tokens. A separate
test binary reduced the native image plane to 1024 tokens, the attention
length to 1536 and the scheduler input to 1024. It consumed the leading
1024 image tokens and corresponding positional rows from the larger
fixture through the unchanged Rust interface. This exercises the 512²
compute shape. It does not validate a 512² production image or its 2D
positional grid. Two attempts under the real-weight file cap produced
no usable samples. The synthetic rerun without that cap completed.

| 512² shape | Step 1 ms | Step 2 ms | Step 3 ms | Step 4 ms | Wall s |
|---|---:|---:|---:|---:|---:|
| Strict | 4521.190 | 4554.970 | 4435.708 | 4378.459 | 17.89193 |
| Fast | 4475.948 | 4410.720 | 4392.053 | 4391.635 | 17.67192 |
| Turbo | 4478.021 | 4397.164 | 4392.554 | 4392.456 | 17.66172 |
| Strict | 4456.942 | 4377.360 | 4376.830 | 4380.540 | 17.59320 |

All four results were finite with 0 B net growth. Within-class repeats
were equal. Across classes, the active 1024 × 128 latent elements gave
L2 0.764658 and maximum difference 0.0100871.

### VAE

The original synthetic 1024² VAE compared mixed decode (A) to a reusable
resident plan (B) after a warmup. Each arm measured 0 B net live growth.

| Seconds | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Decode | 4.34800 | 2.46904 | 2.44472 | 4.28249 |

Repeated resident RGB was equal and finite. Against mixed decode L2 was
2.989696 and max difference 0.013671875. The previous resident result
was about 2.34 s.

The 512² synthetic decoder used its mixed Metal path because the full
resident decoder fixes the latent grid at 64 × 64. CPU (A) and mixed
Metal (B) decoded the same 128 × 32 × 32 latent with eight workers.

| Seconds | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 512² decode | 3.25709 | 0.95451 | 0.92791 | 3.14976 |

Both implementations repeated exactly with finite RGB and 0 B net
growth. Across implementations L2 was 0.862199 and maximum difference
was 0.00668989. This comparison measures the two decoder paths.

### Paired K stripes

A is the original runtime-indexed double buffer. B unrolls the loads of
two adjacent eight-wide stripes, then consumes both banks in order.
Fixed Klein dimensions and validated pointwise and Winograd channels
are multiples of 16. Embedding projections retain the original FP16
tail correction. The 128-thread dispatch and scratch sizes are unchanged.

The standalone strict probe uses one warmup and the median of five GPU
command-buffer times per cell. It checks the last output in each arm for
finiteness and byte equality against A1, plus the device allocation delta.
Winograd covers all sixteen transform planes.

| Kernel (M × K × N), ms | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Klein 4608 × 3072 × 3072 | 37.7091 | 29.8726 | 29.8647 | 37.6960 |
| Pointwise 16384 × 512 × 1536 | 20.0475 | 7.9954 | 8.0010 | 20.2463 |
| Winograd 4096 × 512 × 512 | 11.7585 | 9.0860 | 9.0869 | 11.7607 |

All three comparisons had L2 and max difference zero and 0 B net growth.

Double-buffering the probability and normalization state in mid_flash
removed the second barrier per key tile. The first probe stopped after
the opening control (228.9129 ms). A fresh 16384-position ABBA with
512 channels gave 229.7575, 230.0574, 228.6148 and 229.7394 ms, with
identical finite results and zero live growth. Drop it because the first
leg regressed.

### Full-graph confirmation on the final branch

Two release binaries used the same SME changes and the same synthetic
fixtures on `f99e1a4e`. Only the image shaders changed. Each arm was a
new process. A used the original shaders and B used paired stripes.
The DiT timer covers one full-depth strict forward at the fixture
timestep. The VAE timer covers one resident decode of a separate fixed
latent. Graph construction is outside both intervals.

| 1024² wall seconds | A1 | B1 | B2 | A2 | Mean reduction |
|---|---:|---:|---:|---:|---:|
| Strict Klein forward | 14.49570 | 11.91732 | 11.92578 | 14.45824 | 17.65% |
| Resident VAE | 2.48329 | 2.00907 | 2.01714 | 2.47841 | 18.85% |

Every output was finite. Each subsequent FP32 output buffer matched
the A1 bytes (L2 = 0, maximum difference = 0) for both graphs. Every
interval showed 0 B net Metal growth. These times support the three
kernel changes. The single forward does not establish a new four-step
trajectory time.

## MiniCPM5 target experiments

Trials used the three owned Metal files at `db47fb10` (including
`b05beea2`) on `3e17837f`. The inherited linear probe also changed the
Rust ABI in SUPERNOVA-2. Copying just its native half broke the packed
stripe test. The final branch uses the matched pair from main and carries
no SUPERNOVA-2 source changes.

The timing driver used MiniCPM5-15B-A2.5B Q4_K_M, FP16 KV, 4352 capacity,
the 4096-token generated Rust prompt from mini_decode, greedy head and
eight-row expert panels in both arms. Each cell is the median wall time
in ms of eight verifies after one warmup. Each arm starts a fresh process
and checks repeat winners within the arm. These include submission and
wait time, unlike the earlier GPU-only 42.22 ms result. The first timing
run reused a log filename. The complete blocks below were rerun with
separate logs.

| B variant | Width | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|---:|
| Q4_K trunk and Q6_K head | 1 | 14.603 | 13.916 | 14.232 | 14.043 |
| Same | 5 | 37.850 | 37.038 | 37.662 | 36.901 |
| Same | 6 | 43.891 | 41.194 | 42.104 | 43.106 |
| Same | 7 | 47.796 | 44.406 | 45.501 | 47.541 |
| Same | 8 | 52.044 | 48.606 | 49.827 | 53.886 |
| Routed pair and down | 1 | 14.371 | 15.042 | 13.788 | 14.308 |
| Same | 5 | 38.543 | 36.313 | 34.490 | 35.916 |
| Same | 6 | 46.385 | 41.048 | 39.642 | 42.135 |
| Same | 7 | 53.124 | 43.949 | 42.896 | 45.976 |
| Same | 8 | 59.733 | 46.716 | 46.737 | 49.533 |

The trunk trial decoded each packed stripe directly to FP16 matrix
operands, multiplied by eight FP16 activation rows, and accumulated into
FP32. A second arithmetic trial added another MMA per stripe for
`half(x - float(half(x)))`. The expert trial separately applied the
matrix path to panels with five to eight live slots and kept the
gate/up activation and original slot indices. The expert timings show
substantial drift in the controls. Do not add the two speed differences.

All three builds passed widths 1–4 and failed the bitwise logits/taps
check at width 5, lane 0. The low term cannot recover the SIMT reduction
order or the original Q4_K scaling and bias arithmetic. Stop the split
trial at this correctness gate. No FP64 KL qualification is claimed.
The native target receives no per-request fast-mode field. A process
flag or a width check cannot safely distinguish relaxed verification
from strict replay. No matrix replacement ships for any mode.

### Final strict replay on main

On `f99e1a4e` plus this change, the stock mini_decode driver passed
16/16 widths with finite bitwise logits, taps and serialized state,
greedy winner and top-two checks, multi-span, tree, restore, copy,
partial commit and prefix continuation. Width eight had **0 B** net
Metal growth over 64 verifies (39.448 ms per verify at the short test
prefix). Live bytes were sampled at synchronous boundaries.

A Metal-only adaptation of the same example compared the first 64
greedy IDs from each DSpark tree run against plain decoding on the
same backend. It explicitly enabled Metal verification, required
nonzero Metal draft rounds and reused the packed target.

| Workload | Matched | Metal draft rounds |
|---|---:|---:|
| Generated Rust prefix, 128 tokens | 64/64 | 16 |
| Generated Rust prefix, 256 tokens | 64/64 | 15 |
| Duplicate search, 32 tokens | 64/64 | 21 |
| Prose, 18 tokens | 64/64 | 39 |
| Restored 512-token prefix and 32-token edit | 64/64 | 31 |

Total 320/320. These checks cover the retained strict implementation.

## Reproduction and scope

Build with `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_RELEASE_LTO=off` and
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`. Use the existing packed target
and protect real-weight runs with a file-size cap that prevents a repack.
The image measurements use deterministic synthetic weights and exclude
text encoding, checkpoint mapping and PNG export. The numerical differences
above compare implementations. Trained-model quality remains unmeasured. The isolated
timing drivers and rejected kernels were temporary.

- Run `cargo fmt --check` and
  `cargo clippy --locked -p oxe-metal -p oxe-gpu -p int8-gemm --features oxe-gpu/image --all-targets --no-deps -- -D warnings`.
- Run `cargo test --release --locked -p oxe-metal --lib -- --include-ignored --test-threads=1`
  (6 passed) and `cargo test --release --locked -p oxe-gpu --features image --lib image::metal -- --include-ignored --test-threads=1`
  (10 passed). The default GPU library suite passed seven tests. A broad
  run including ignored Vulkan probes failed twelve tests on this Metal
  host. The separate MLX integration fixture had no local checkpoint.
- Run `cargo test --release --locked -p int8-gemm --lib -- --test-threads=1`
  (42 passed, 5 ignored), including the twelve-caller stress test and
  bitwise SMMLA comparison. Run the contention benchmark separately.
- Run `cargo test --locked -p gguf --test env_documented` (2 passed)
  and `python3 -I tools/ci/scan_tree.py` (0 findings).
