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

On a lookup miss the default is one ordinary step. Add `--mtp on --draft-k 3` for native CPU fallback. For resident hybrid verification use `--npu on` without MTP or QFloat. Keep the same executor for prefill and verification. Eligible expert buckets with at least 64 rows can use HMX. Check `decode_fused_commands` separately from prefill. PLE gathers run concurrently with layer zero, so the PLE profile measures the projection and injection work after the join.

## Dense prefill

With a v73 device and an F13 or newer skeleton, compare the same prompt with and without `--qfloat-min-n`.

```sh
"$bench" --model "$MODEL" --threads 8 --placement all --npu on \
  --qfloat-min-n 512 --prompt-tokens 1024 --gen-tokens 32 --warmup on
```

The threshold controls the output width of FQ6 dense projections for batches of at least 64 tokens. At 512 the 35B graph sends all 140 attention projections to Hexagon. At 1024 the narrow QSA projections can run on CPU while the wide query projection runs on Hexagon. GDN gates can also overlap. The shared expert stays in the MoE schedule. With the flag omitted, Hybrid keeps dense projections on CPU. The standalone Hexagon executor retains Scaled output.

QFloat rounds differently. The engine tags this prefill state with the selected threshold. Test greedy IDs on each workload before drawing conclusions about agreement with CPU.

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
