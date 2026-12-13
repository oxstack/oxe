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
