# Q6_K CPU vocabulary selection

The production head consumes the exact winner, runner-up and any watched
speculative candidates. Only an argmax request can skip the dense result.
Sampling, logprobs and other consumers of full rows keep their exhaustive
dispatch. Qwen also retains the normalized input for lazy snapshot export.
The head does not decide speculative acceptance.

The first eligible call converts the existing 8×8 repack to two disjoint
streams in a model-owned, unnamed disk file. Conversion uses a 64-row tile.
The original repack remains available to other consumers. Budget about
398 MiB of temporary disk space for Qwen4-35B or 210 MiB for MiniCPM5-15B,
plus cold conversion time. Clean pages can be reclaimed. Read-only HOME,
unsupported filesystems, failed writes, incompatible FP state and invalid
bounds fall back to the exhaustive path. Set `OXE_PLANE_HEAD=off` before
starting the process to avoid conversion. Building with
`OXE_ASM_KERNELS=off` retains the C++ plane implementation.

## Exactness checks

The high stream holds the signed multiple of four in each weight. Within
one group of 16, the missing contribution before scaling lies between three
times the sum of negative activations and three times the sum of positive
activations. The scan orders the endpoints after applying signed scales.
It uses the same rounded multiplier, signed integer conversion, product
and ordered addition as the full kernel. The single-lane scan compares
the upper endpoint to the predecessor of the cutoff, equivalent to
expanding that endpoint up one ULP. A watched row
always receives an exact score. Refinement adds the missing integer dot
before conversion.
Equal scores favor the smaller vocabulary index.

For multiple verify lanes, the engines prefer wide GEMV when available.
For a full-vocabulary plane merge, the engines call `oxe_plane_topk_global`.
Workers with byte-identical Q8_K batches on the same mapping share one
atomic cutoff per lane. Each published cutoff has two distinct exact
witnesses in one partition. It cannot exceed the global runner-up. A
stale read can only increase work. Workers still fill two slots before
pruning, and ties are refined. Only the merged result is guaranteed
exact. Call `oxe_plane_topk` for a standalone partition. See the
[X Plus measurements](lab-notes/X-PLUS-WAVE3-SHOWDOWN.md) for timing.

Run from the checkout root with Arm GNU 14.3.1 and QEMU 11.1.3. The
`--production` test requires a writable disk-backed HOME.

```sh
python3 tools/tsunami4/plane_survival.py
python3 tools/tsunami4/plane_survival.py --production
python3 tools/tsunami4/plane_survival.py --qemu /tmp/oxe-arm14
python3 tools/tsunami4/plane_survival.py --qemu /tmp/oxe-arm14 --cpp
python3 tools/tsunami4/plane_survival.py --qemu /tmp/oxe-arm14 --production
```

Native x86-64 uses an independent GGUF reference. ARM uses repacked GEMV
and checks the lane kernels too. The 10,048 synthetic cases covered 112,496
upper bounds with zero false prunes or ID/score-bit differences. The mapping
test checks a full scan of each production shape with a zero prefix and
128 randomized tail rows. It also checks top-1, top-2, top-32 and watched
logits on those tail rows for each lane count from 1 through 16. The ARM
driver checks the four assembly functions for stack references with objdump.

Additional local QEMU checks used synthetic data at the production head
sizes. A Qwen graph operation with 64 randomized tail rows matched both
winning scores and reconstructed all 248,320 logits bit-for-bit through
`fg_verify_copy_row`. A three-layer MiniCPM5 fixture based on the testkit
writer, widened to 2,048 hidden units and 130,560 vocabulary entries,
matched exhaustive top-two scores and winners for tokens 7, 12 and 2024
in a single three-lane verify. In a separate run, one greedy call followed
by a full-row call matched every logit on the second call, with the process
switch both enabled and disabled. These checks cover head dispatch and
row recovery on synthetic fixtures. They do not measure model quality.

## Guest instruction and weight-load trace before X Plus tuning

Use dynamic qemu-aarch64 with the matching plugin headers and glib development
files. Run the following command once as shown and once with `--cpp`.

```sh
python3 tools/tsunami4/plane_survival.py --qemu /tmp/oxe-arm14 --trace-lines \
    --rows 8192 --width 2048 --count 2 --k 2
```

The original totals for two synthetic single-lane vectors, one worker, seed 42, with a
fresh line set for each vector follow. GEMV writes the full row. Each plane
pass includes top-two selection. Counts include dispatch and timing overhead
between markers and exclude repacking, quantization and shadow verification.

| Path | Unique cold 64-byte weight lines | Guest instructions |
|---|---:|---:|
| Standard Q6_K GEMV | 430,082 | 22,608,226 |
| C++ planes | 338,226 | 37,512,032 |
| Assembly planes | 338,226 | 27,634,235 |

Both plane paths touched 21.36% fewer weight lines than GEMV. Assembly
executed 26.33% fewer instructions than C++ planes and 22.23% more than
GEMV. Survival depends on the weights, hidden state, partitioning and lane
count. These guest counts establish neither Oryon latency nor physical
memory-controller traffic.

## Resident Metal screen

On Apple Silicon, Qwen4 screens strict greedy step heads with Q5_K,
Q6_K or Q8_0 output weights by default. Set `OXE_METAL_CERT_HEAD=off`
or `0` to disable screening. Sampling, logprobs, explicit full rows and unsupported
layouts retain dense projection. `OXE_METAL_HEAD_AUDIT=1` runs both paths
and checks the winner, winning bits, runner-up value and watched bits.
Audit requires every row. In normal verification at width four and
above, the first wave evaluates two rows. The first matching child
determines the only reachable subtree. Until that child has a score,
all its descendants remain candidates. Evaluate those rows densely
at their original offsets and reject requests for skipped rows.

The screen reads 768 weights per output and caches five independent
256-element L2 norms of the remaining weights. It computes activation
norms once per token. All inputs use the same half unpack as the dense
kernel. For each output let M be the absolute product sum of the prefix
and R the sum of the five products of norms. Cauchy-Schwarz bounds the
absolute tail by R. The interval is centered on the rounded prefix with
radius R plus (M + R) times 2^-12 plus 1e-10.

The shader uses safe math. Each FP32 term passes through a float4 dot,
at most 16 lane additions and a 32-lane reduction. A path of 128 rounded
operations covers even a serial reduction. With unit roundoff 2^-24,
gamma(128) is below 7.7e-6. Allowing eight such errors covers the prefix
and full dots, the absolute sum, both squared norms and square roots,
group additions and endpoint rounding. The 2^-12 margin exceeds this
allowance including conversion from computed to exact mass. Nonzero
half weights have normal FP32 squares. Flushed activation squares cost
at most 5 × sqrt(256 × FLT_MIN) × 16 × 65504, below the absolute floor
even including flushed dot products. Activations above 2^55 in magnitude
disable elimination for the entire token before squared sums or products
could overflow. Any nonfinite interval also forces exhaustive evaluation.

One token uses the largest lower endpoint. Multiple tokens use the
second largest, counting equal maxima separately. Only strict inequality
can discard a row. The next speculative ID is always evaluated. Survivors
repeat the full lane sequence and the existing lowest-ID reduction.
If more than one quarter of the vocabulary survives, the shader
sets the cutoff to negative infinity, so every score is computed.
A first-row miss also selects the tiled dense kernel for subsequent
calls on this tensor. This cap never truncates the candidate set.
A later full-row export of a screened row reruns the single-row Metal projection from
the retained mixed activation without advancing recurrent state.

Run `bash crates/qwen4exp/tests/metal_step.sh --full-head` for packed
weights and adversarial inputs. With the local model configured, run
`OXE_METAL_CERT_HEAD=on cargo test -p server --features flash --lib native_metal_progressive_head_bits -- --ignored`
for dense replay after single-token, linear and tree calls.
