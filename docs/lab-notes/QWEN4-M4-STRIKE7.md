# Qwen4 Metal step attention and hyperconnections on Apple M4 Pro

Apple M4 Pro (16 GPU cores, 48 GiB), local Qwen4-35B-A3B UD-Q4_K_S and
the existing 18.06 GiB R4 sidecar. [Strike #6 baseline](https://github.com/oxstack/oxe/commit/5755449baeaf64ff468fd6c0939acf80b25761db)
and [run data, step timings and parity hashes](QWEN4-M4-STRIKE7.json).

**Opt-in only.** Set `OXE_METAL_STEP_TILES=1` before server startup.
Cold edit gained 6.93% and warm edit won all eight pairs. The short
seed-42 sample fell 2.06% and lost five pairs, so the original dispatch
remains the default. The candidate missed the targets of 85 tokens/s
on prose and code, 135 on cold edit and 165 on warm edit.

## Where the step time goes

Each hyperconnection mixes four 2,048-element streams. A Q8_0 down
matrix and its raise matrix contain 2 × 8,192 × 256 weights per mix.
At 34 bytes per 32 weights, the 80 layer mixes plus the final mix
account for 344.25 MiB before injection. Even one read at 273 GB/s
would take about 1.32 ms. The norm pass group also includes recurrent
normalization and initialization. Its time cannot be attributed to
reading RMSNorm weights alone.

Production uses concurrent dispatch with explicit buffer barriers.
GDN QKV and Z can overlap, as can the independent attention and
index projections. The isolated profiler inserts serial encoders and
event waits. The difference between the pass sum and GPU span includes
these waits. Removing production barriers based on that difference
would risk ordering errors. Head screening is an optional audit after
the full head, so a zero screen time is expected.

The original attention dispatch gives each KV head one SIMD group
per token. It loops over the selected context in 32-key chunks.
The six-row probe includes the 985-token edit prompt, while the
four-row probe uses short prose. Width alone does not explain the
difference.

## Changes

- Compute eight-key score fragments independently, keeping the same
  32 matrix accumulations per fragment. Store FP32 scores in lane order
  in the idle logits buffer. Each row needs at most 2 × 260 × 64 floats
  within the 248,320-float allocation. Pad only the final 32-key chunk.
- Give each SIMD group 32 value channels. Each group visits keys in
  the original order with the same online maximum, FP32 mass, half
  probabilities and FP32 value recurrence. Fuse the output gate into
  writeback. The pair still uses two dispatches.
- For Q8_0 HC down and injection, load scales directly and unroll the
  single-row loop in groups of eight. Use that kernel for each row at
  widths five and nine through 25. Keep the other multi-row tiles,
  including the six-row projection. Raise and prefill stay unchanged.

An exploratory six-row, four-channel Q8 projection increased the
isolated M=6 GDN QKV median from 3.73 to 6.48 ms. Direct scales with
eight-way unrolling at M=4 increased HyperDown from 2.43 to 3.47 ms.
Both changes were dropped. These are exploratory observations with
multiple changes in the same binary.

## Live strict comparison

A is Strike #6. For the `--defaults` run B enabled the candidate by
default. After measurement the only production change was switching
the startup flag to opt-in. To reproduce B, use
`return !v || !strcmp(v,"1");` in `stepTilesEnabled()` for the trial
build. The harness clears inherited engine overrides. Build each
revision with Rust 1.100.1 and the pinned production ggml archives.
Retain both binaries and run from the repository root.

```sh
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --release --locked -p server --bin oxe-server --features flash
python3 tools/lab/m4-night/strike4.py "$BASE" "$TRIAL" "$LOCAL_SHARD_ONE" "$RESULTS" --blocks 4 --defaults
```

Four ABBA blocks give eight adjacent pairs. The harness uses fresh
process homes and caches, a warm OS file cache, context 21,504, native
MTP depth three, repeat penalty one, reasoning off and idle reprefill off.
The fixture uses source from v0.5.18. Only warm edit reused KV, covering
all 985 prompt tokens. All 16 processes reported 256 resident expert
slots per layer and 9 logged full prewarm. All runs are included.

Rates are arithmetic means in tokens/s for whole prompts on 4K and
16K and for generation elsewhere. Changes use trial/baseline ratios
within adjacent pairs. Sampling used temperature 0.6 and seed 42.
The step change leaves prefill kernels untouched. Treat prefill
variation as a control. For example, the second baseline process took
25.79 s in the 16K GPU chain versus about 21.45 s for each of the
other three runs in its block.

| Workload | A | B | Mean change | Median change | B wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K prefill | 682.60 | 701.41 | +3.07% | +0.78% | 5/8 |
| 16K prefill | 695.86 | 717.35 | +3.45% | +0.43% | 5/8 |
| Prose | 74.68 | 75.88 | +1.63% | +0.92% | 6/8 |
| Code | 79.92 | 81.22 | +1.64% | +1.58% | 6/8 |
| Cold edit | 120.59 | 128.17 | +6.93% | +5.29% | 5/8 |
| Warm edit | 149.88 | 155.63 | +3.90% | +3.06% | 8/8 |
| Sampled | 77.39 | 75.76 | -2.06% | -1.89% | 3/8 |

In two additional ABBA blocks each process ran prose and code, then
seeds 42 through 53 in order on the 44-token sampling fixture with
temperature 0.6, 48 output tokens and no prompt KV reuse. The 12 seeds
produced 11 distinct sequences. Every sequence matched across all
eight processes. Averaging the 12 rates per process gave 87.95 and
86.62 tokens/s (-1.50% paired mean, 1/4 wins).
These requests share process history.

## Isolated GPU passes

Use `OXE_METAL_STEP_PROFILE=isolated`. Follow Strike #6 with 32 plain
prose outputs at M=1, 128 prose outputs at default MTP depth at M=4,
then code, cold and warm edits requesting 192 outputs each with draft
maximum five at M=6. Keep valid samples of the specified width after
the first valid one. Independent medians in milliseconds need not sum.
Adaptive scheduling changes the positions and routes sampled.
Compilation on the host overlapped some profiling runs. Use the
separate uninstrumented comparison for end-to-end performance.

| Phase | M=1 A | B | M=4 A | B | M=6 A | B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Steps used | 29 | 29 | 32 | 20 | 7 | 7 |
| gpu | 24.064 | 23.273 | 34.154 | 33.415 | 50.158 | 49.079 |
| Norm | 1.462 | 1.425 | 1.227 | 1.525 | 3.741 | 3.531 |
| HyperDown | 1.361 | 1.126 | 2.432 | 2.433 | 4.182 | 4.204 |
| HyperRaise | 1.140 | 1.131 | 1.547 | 1.536 | 2.186 | 2.406 |
| Attention | 0.504 | 0.135 | 0.817 | 0.159 | 3.784 | 0.627 |
| GdnQkv | 2.325 | 2.279 | 2.506 | 2.492 | 3.734 | 3.737 |
| Z | 1.218 | 1.196 | 1.367 | 1.359 | 2.056 | 2.118 |
| Output | 1.811 | 1.807 | 1.870 | 1.859 | 2.978 | 2.995 |
| Head | 1.822 | 1.810 | 2.453 | 2.450 | 3.965 | 3.970 |
| pass_sum_less_gpu | -4.098 | -4.069 | -4.712 | -3.279 | -1.917 | -3.755 |

At M=1 HyperDown fell 17.3%. At M=4 and M=6 the three norm and
hyperconnection medians summed to slightly more time on B. Attention
provided the clearest improvement at those widths. At M=6 the
attention median fell 3.16 ms and the total GPU median fell 1.08 ms.
The gaps and sample mix limit attribution of the end-to-end change.

## Correctness

The live harness matched 848 emitted IDs, all seven input hashes and
all six greedy score digests in every process. Separate diagnostic
builds used plain decoding with `--spec-type none` and fixed MTP costs
of 1.5 ms per draft, 3 ms for planning and 19 + 3 × width ms per
verification. Each step recorded position, row count, evaluated mask,
tree flag, token IDs, optional parents and all 248,320 FP32 logits per
evaluated row. The JSON includes SHA-256 hashes of the little-endian
traces. The live comparison used neither capture nor fixed costs.

Both traces matched byte for byte between revisions, with all values
finite and 0 ULP difference. Plain covered 841 rows in 841 calls and
MTP covered 1,132 rows in 205 calls. Following accepted children by
parent and token also matched all 841 plain rows on both builds.
This excludes the first prediction from prefill and measures parity
against the same backend, without an independent accuracy reference.

The model-free test compares the fused result with the original
attention plus gate across ten mask lengths from 1 to 2,051. It also
checks HC down, injection and stream mixing against separate kernels.
Run `bash crates/qwen4exp/tests/metal_step.sh --full-head` and
`bash crates/qwen4exp/tests/metal_window.sh` on Apple Silicon.
