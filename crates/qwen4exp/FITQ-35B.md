# FITQ2 Qwen4-35B experiments

These switches are opt-in. Build both examples on Linux ARM64 with the device toolchain.

```sh
cargo build --release -p qwen4exp --features npu-device \
  --example fitq-qwen4 --example fitq-head-export
bench=target/release/examples/fitq-qwen4
```

## Greedy context copy

Use a prompt containing a source file and the start of an edited version. Compare the complete `ids` lines with the switch off and on.

```sh
for copy in off on; do
  "$bench" --model "$MODEL" --threads 8 --placement all --warmup on \
    --text "$(cat "$EDIT_PROMPT")" --gen-tokens 257 --context-copy "$copy"
done
```

Call `set_context_copy(true)` before prefill. Pass the pending greedy winner, remaining output budget and MTP depth to `context_copy_step_with`. Append the returned IDs and pass the final ID back as the next pending winner. Reset clears history and counters. Only committed prompt and generated inputs enter history.

The lookup uses a six-token suffix including the pending winner. It prefers a longer matching prefix and searches again after edits. A candidate needs at least three quarters of the requested window left before it reaches the end of committed history. Verification starts at 16 rows and doubles through 32, 64 and 128 on clean bursts. A miss or rejection resets the ladder. Each batch includes the pending input, so 128 rows verify 127 proposals and predict a bonus. A rejected burst restores recurrent and attention state, then replays the consumed inputs. Full vocabulary scores cost up to 121.25 MiB for 128 rows. The example reports attempts by ladder level, including clipped tails, and accepted proposals.

On a lookup miss the default is one ordinary step. Add `--mtp on --draft-k 3` for native CPU fallback. For resident hybrid verification use `--npu on` with or without MTP. Copy verification requires the scaled A8 path. Keep the same executor for prefill and verification. Eligible expert buckets with at least 64 rows can use HMX. Check `decode_fused_commands` separately from prefill. PLE gathers run concurrently with layer zero, so the PLE profile measures the projection and injection work after the join.

## Dense prefill

With a v73 device and an F13 or newer skeleton, compare the same prompt with and without `--qfloat-min-n`.

```sh
"$bench" --model "$MODEL" --threads 8 --placement all --npu on \
  --qfloat-min-n 512 --prompt-tokens 1024 --gen-tokens 32 --warmup on
```

The threshold controls the output width of FQ6 dense projections for batches of at least 64 tokens. At 512 the 35B graph sends all 140 attention projections to Hexagon. At 1024 the narrow QSA projections can run on CPU while the wide query projection runs on Hexagon. GDN gates can also overlap. The shared expert stays in the MoE schedule. With the flag omitted, Hybrid uses scaled A8 on wide projections and keeps ordered BF16 panels on CPU. The standalone Hexagon executor retains Scaled output.

On Linux ARM64, selecting a QFloat width in this example enables the turbo graph, including BF16 HMX and no-history MoE. QFloat rounds differently. The engine tags this prefill state with the selected threshold. Test greedy IDs on each workload before drawing conclusions about agreement with CPU.

## SVD draft proposals

The offline exporter expects an **immutable, previously verified** FITQ2 checkpoint. It uses native A8 basis projections, including both rotations. The builder needs NumPy and about 4 GiB of available RAM. Choose a new sidecar filename.

```sh
OPENBLAS_NUM_THREADS=8 python3 crates/qwen4exp/examples/fitq-head-svd.py "$MODEL" "$HEAD_FILE"
"$bench" --model "$MODEL" --threads 7 --placement quiet --mtp on --draft-k 4 \
  --draft-head "$HEAD_FILE" --prompt-tokens 256 --gen-tokens 32 --warmup on
```

Omit `--draft-head` for the full-head control. The sidecar contains a version tag, the manifest head digest, a SHA-256 payload digest, a 256 × 2048 FP32 basis, FP32 row scales and 248320 × 256 offset-binary Q8 weights. All fields have fixed sizes and use little-endian encoding. The loader checks the manifest identity and payload integrity. Use trusted artifacts.

Only recursive greedy proposals read these factors. Verification, replay, single-step sampling and plain generation use the original full head. Measure acceptance alongside throughput because rejected proposals trigger replay. Timings report milliseconds per input or decoded token. Decode excludes the first token returned by prefill.

For a separate shortlist experiment, add `--draft-rerank on`. The draft scores the first 8192 BPE IDs and 64 additional 128-row blocks selected by peak SVD score with the original projection. This costs 16384 full-width rows per proposal. The repeated counting workload favors this policy because all its winners are in the low-ID set. Report it separately from pure SVD. The proposal timer includes selection. The head stage includes projection work during target verification and rollback replay.

Run the null-reasoning template regression with `python3 crates/qwen4exp/tests/test_fitq_chat.py` using MiniJinja 3.1 Python bindings.

## M1 scheduling and verification

The caller reuses bounded mix, projection and expert buffers across layers. The benchmark prints Linux process minor faults over the prompt interval. Compare the warm pass with the same prompt length, placement and thread count. Minor faults can also come from mapped weights.

QSA appends the cache in sequence and restricts each query to completed four-token pools and its causal tail. Up to 4096 cached tokens, a prompt chunk shares transposed keys and expanded values across queries. Longer prefixes use up to eight independent selections at once, each with at most 513 pools. Four-head ARM64 kernels keep FP32 multiplies and adds separate and ordered. An integer SDOT reduction would require a new quantization of the FP32 queries and softmax probabilities and would change this arithmetic.

Hybrid prefill assigns experts with at least 64 rows to successive bounded fused commands. Each command has its own 2048 padded rows and 64 MiB weight budget. The shared expert fills one command at 2K. Other eligible experts continue in subsequent commands. Smaller buckets run concurrently on the CPU team. The benchmark counts successful commands, expert instances across layers (including the shared expert), and unpadded rows. A repeated prompt can activate only a subset of the 256 routed experts.

Use `--routed-stripes N` with QFloat for a deterministic CPU/DSP split. N is the maximum number of 64-row stripes assigned to routed experts per layer, from 1 to 256. The scheduler visits eligible buckets in decreasing row count and sends whole buckets that fit to Hexagon. Remaining buckets run on CPU. The shared expert has a separate allowance. The engine includes both the width threshold and the stripe limit in its prefill identity. Omitting the limit keeps every eligible bucket on Hexagon.

The Adreno option uses a single resident four-row plan. Short tails repeat a valid activation block in the unused rows and discard their logits. The CPU and Hexagon paths do not require Vulkan.

For the K=5 check, run the following command with the same immutable checkpoint and draft sidecar as above.

```sh
"$bench" --model "$MODEL" --threads 7 --placement quiet --mtp on --draft-k 5 \
  --draft-head "$HEAD_FILE" --draft-rerank on --prompt-tokens 256 \
  --gen-tokens 32 --warmup on
```

Compare the full ID list with plain CPU and with full-head MTP. Repeat with `--text` for natural language and code. The benchmark checks the scalar fallback counter separately after prefill and generation.

### M1 preview measurements

Snapdragon X Plus, 32 GiB, Linux ARM64, resident Qwen4-35B-A3B FITQ2 3 bpw, F13 v73 skeleton. The benchmark repeats the counting seed, resets session state for each pass, and reports the second pass with warm weights. These are individual whole-prompt measurements with 32 generated IDs and 2000 µs worker spin. The comparison uses archived F14A runs at `7240a3ce`. Host activity during those earlier measurements is unknown.

Prefill uses eight threads with `--placement all --npu on`. Both builds use the indicated QFloat width. Only M1 sets the routed stripe limit. The 32 IDs matched the corresponding F14A counting runs. QFloat has a separate numerical identity and these matches do not establish general strict CPU equivalence.

| Input | Min N | Routed stripes | F14A tok/s | M1 tok/s | Fused commands | Expert instances | Fused rows | Minor faults |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 512 | 8 | 55.88 | 116.04 | 40 | 141 | 26,327 | 167 |
| 1024 | 1024 | 32 | 70.17 | 122.28 | 80 | 182 | 118,687 | 22,831 |
| 2048 | 512 | 64 | 63.09 | 114.80 | 153 | 186 | 241,083 | 51,995 |

At 2048 tokens the unrestricted run sent 1,551 expert instances and 709,268 rows through 445 commands. That run reached 86.47 tok/s and spent 5.360 ms/token in experts. The limited run leaves more work on the CPU during each RPC. These counts include the shared expert once per layer.

Exclusive stage times in ms/token follow. Other is the wall time left after subtracting the seven measured stages.

| Workload | GDN | QSA | Exact | Packed | Experts | PLE | Head | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F14A 256 | 1.441 | 3.559 | 2.981 | 2.506 | 4.557 | 0.072 | 0.033 | 2.745 |
| M1 256 | 0.718 | 0.210 | 2.561 | 1.927 | 2.490 | 0.071 | 0.023 | 0.618 |
| F14A 1024 | 1.479 | 1.796 | 2.684 | 2.608 | 2.808 | 0.073 | 0.006 | 2.798 |
| M1 1024 | 0.794 | 0.457 | 2.513 | 1.486 | 2.287 | 0.093 | 0.006 | 0.542 |
| F14A 2048 | 1.471 | 3.958 | 2.518 | 2.356 | 2.722 | 0.072 | 0.003 | 2.750 |
| M1 2048 | 0.818 | 0.900 | 2.597 | 1.474 | 2.274 | 0.097 | 0.003 | 0.548 |
| M1 T=1, 8 threads | 3.709 | 2.088 | 17.712 | 28.958 | 17.954 | 0.078 | 6.068 | 4.635 |
| F14A K=5, 7 threads | 2.105 | 2.602 | 8.762 | 9.452 | 11.955 | 0.093 | 4.614 | 6.432 |
| M1 K=5, 7 threads | 2.701 | 1.766 | 12.324 | 10.745 | 12.959 | 0.092 | 4.802 | 10.693 |
| M1 K=5, 8 threads | 1.717 | 1.248 | 7.271 | 8.243 | 10.227 | 0.086 | 4.237 | 6.185 |
| M1 K=5, 8 threads, 127 steps | 1.465 | 1.069 | 6.855 | 6.837 | 8.870 | 0.075 | 3.882 | 5.244 |

Decode measurements use CPU prefill on 256 counting tokens, followed by greedy generation. The eight-thread runs use all cores. T=1 reached 12.32 tok/s. K=5 SVD reranking reached 25.50 and 25.64 tok/s on two 31-step runs, accepting 25/28 proposals each. Draft time including selection was 2.543 and 2.540 ms per proposal. A separate 127-step run reached 29.16 tok/s with 105/108 accepted. The counting seed favors the shortlist. These rates do not predict acceptance on arbitrary prose or code.

The F14A K=5 baseline used seven quiet threads and reached 21.73 tok/s at 2.598 ms per proposal. M1 seven-thread runs varied from 17.83 to 23.85 tok/s on 31 steps, with 24.45 tok/s on 127 steps. The eight-thread gain includes a placement change. The proposal timings alone do not isolate the benefit of scratch reuse.

On the seven-thread CPU path, full-head MTP and K=5 SVD reranking each matched plain greedy decoding on 32/32 IDs for each of the counting, English and Python prompts. The English prompt was `The capital of France is`. The Python prompt was `def square(x):` followed by an indented docstring asking for the square of x. All measured runs reported zero scalar fallbacks.

On eight threads, the 32- and 128-ID K=5 counting runs also matched the corresponding plain CPU outputs in full.

## C2 preview on Snapdragon X Plus

Build the server with `cargo build --release -p server --features flash-npu-device,qwen4exp/fitq-adreno`. With the device runtime and v73 skeleton installed, `--engine fitq2` uses checkpoint discovery, tries device prefill and probes the GPU head when memory allows. Use `--oxe-npu-prefill none` to disable device prefill. MiniCPM5 and Nano use their native target engines and require compatible tokenizer sidecars. Recursive MTP, suffix lookup and the shared BF16 banks apply to Qwen4.

Strict and fast use the same ordered BF16 and scaled A8 graph. Fast keeps exact target verification. Only turbo requests use HMX half rounding, QFloat scaling and no-history fused experts. Turbo snapshots cannot restore into either other mode. The server keeps the CPU panels resident. The additional BF16 allocation is 695.5 MiB in 11 banks plus 128 MiB of scratch, 2 MiB for the optional MTP key and a twelfth 40 MiB bank for PLE when admitted. This uses 17 or 18 slots including FITQ. MTP can use ordered exact BF16 for its key projection in all modes.

### Server checks

A local test-profile server with a 2048-token context and a sibling DSP directory loaded the real checkpoint with accelerator environment variables unset. It reported automatic Hexagon prefill, Adreno enabled and MTP depth five. Under memory pressure it skipped the BF16 banks. With more free RAM it admitted all banks including PLE. Both sessions served strict → turbo → fast → strict requests with a 102-token counting prompt and 12 greedy completion tokens per request. All returned the same text and reported zero cached prompt tokens. Separate fixture tests check that turbo snapshots cannot restore into either exact mode and that continuing or resetting after a rewind agrees with plain decoding.

### Whole-prompt measurements

Linux ARM64, 32 GiB, eight threads on all cores, 2000 µs spin, resident Qwen4-35B-A3B FITQ2 3 bpw. The open ABI v73 skeleton was built at `44d2f1ad`. Each run repeated the counting seed, reset KV and generated 32 IDs. The table shows the second pass with warm weights. These are engine runs with full-head K=5 MTP, unrestricted expert routing and a CPU vocabulary head. Fast is a separate run of the same exact graph as strict. Background compilation overlapped some runs, particularly fast. Differences between strict and fast show run variability.

| Prompt tokens | Strict tok/s | Fast tok/s | Turbo tok/s at min N 512 |
|---:|---:|---:|---:|
| 256 | 36.70 | 34.00 | 107.75 |
| 1024 | 37.71 | 35.08 | 98.23 |
| 2048 | 36.01 | 34.29 | 98.32 |

All 18 passes reported zero scalar fallbacks. Agreement on this repetitive prompt does not establish numerical equivalence of turbo and strict.

Build the example with `cargo build --release -p qwen4exp --features npu-device,fitq-adreno --example fitq-qwen4`. The following run checks the serial and overlapped schedules on the same prefix, measures sampled decoding, restores the pre-sample state and then runs greedy MTP.

```sh
target/release/examples/fitq-qwen4 --model "$MODEL" --threads 8 --placement all \
  --npu on --adreno on --mtp on --draft-k 5 --diagnostics on \
  --prompt-tokens 256 --gen-tokens 128
```

### Matched M1 settings

These runs use the same counting seed, sizes, routing limits and width thresholds as the M1 prefill table above. MTP and GPU were disabled for this comparison. C2 adds resident BF16 HMX and no-history MoE to the approximate graph. Each result is one warm pass. The server defaults to width 512 and chooses one routed stripe per 32 rows of the first prompt chunk, rounded up.

| Tokens | Min N | Stripes | M1 tok/s | C2 turbo tok/s | Change |
|---:|---:|---:|---:|---:|---:|
| 256 | 512 | 8 | 116.04 | 148.34 | +27.8% |
| 1024 | 1024 | 32 | 122.28 | 150.22 | +22.9% |
| 2048 | 512 | 64 | 114.80 | 157.67 | +37.3% |

### Concurrency and rollback

The diagnostic run compared the complete FP32 logit bytes for each pair of schedules after restoring the 256-token prefix. Adreno executes the vocabulary projection in tiles of up to 64 rows. During the first tile, Hexagon computes the ordered BF16 MTP key while CPU workers compute the value and index projections. Times cover the vocabulary head and draft catch-up, including the fence and inverse transform. They exclude the preceding target layers. Each row is one serial measurement followed by one overlapped measurement. The first run before tuning short bursts saved 22.51, 31.02, −6.04, 66.32 and 102.46 ms respectively. The table shows the final run.

| Rows | Serial ms | Overlapped ms | Saved ms |
|---:|---:|---:|---:|
| 8 | 48.73 | 21.58 | 27.15 |
| 16 | 61.95 | 36.22 | 25.73 |
| 32 | 93.48 | 64.37 | 29.11 |
| 64 | 175.29 | 122.12 | 53.17 |
| 128 | 334.59 | 235.67 | 98.92 |

At temperature 0.7 with identical draws, one full-softmax step took 363.47 ms with one CPU worker and 183.39 ms with the eight-worker team. Both selected token 13. Restoring the retained boundary took 10 µs. A synchronous five-input replay took 186.15 ms. The server restores the boundary on stop and defers those inputs until continuation. Reset discards them. The checkpoint copy during verification and replay on continuation still cost time. An earlier run measured 280.64 ms, 96.27 ms, 5 µs and 144.00 ms respectively.

### Greedy K=5 decode

Each run used a 256-token counting prompt and 127 decode steps. Both final configurations accepted 105 of 108 proposals, generated the same 128 IDs as plain greedy decoding after strict hybrid prefill and reported zero scalar fallbacks. The CPU reranking result is the second pass with warm weights. The full-head result follows the diagnostic sequence above.

| Configuration | M1 tok/s | C2 before short-burst tuning | C2 final tok/s |
|---|---:|---:|---:|
| CPU prefill and SVD reranking | 29.16 | 24.49 | 30.61 |
| Strict hybrid prefill, Adreno and full-head MTP | — | 21.77 | 18.39 |

The warm SVD run improved by 5.0% relative to M1. Its first pass reached 21.62 tok/s. These single runs are sensitive to system load. The three-tier prefill and matched M1 prefill tables were collected before the final short-burst adjustment.
