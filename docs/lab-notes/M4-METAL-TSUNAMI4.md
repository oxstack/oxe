# Resident experts and vocabulary screening on Apple M4 Pro

Both experiments default to off. The Nano test uses a miniature model.
The Qwen4 screen retained every output on the two live prompts and cost
more than exhaustive projection. These are engineering measurements on
48 GiB unified memory. They do not change published release benchmarks.

## Qwen4-35B-A3B UD-Q4_K_S

Use the pinned ggml build and
`cargo build --locked --release -p server --features flash --bin oxe-server`.
Start a fresh loopback server per arm with isolated HOME and XDG cache,
`OXE_METAL=auto`, context 16384, ubatch 2048, eight Flash threads for both
decode and batch, no idle reprefill and all 256 expert slots per layer
resident from the R4 sidecar. A sets `OXE_METAL_CERT_HEAD=off` and B sets
it to `on`. Use the default speculative schedule. The two prompts are
single user messages with thinking off via the template endpoint.

1. Describe how a sailing boat can travel upwind. Give a detailed example of tacking.
2. Write a Python function to perform stable merge sort. Include a short explanation and tests.

Wait two seconds after prompt preparation. Request 64 tokens at temperature
zero with token IDs returned and prompt caching disabled. Server strict
decode rates exclude prefill. All 128 output IDs matched plain decoding
with speculation disabled. The timed comparison exercises verification.
A separate check after the server eligibility change exercised 126
single-token screened calls with speculation disabled. Both output
sequences matched. The live replay test compared every FP32 bit after
single-token, linear and tree verification.

| Strict decode in tok/s | A | B | B | A |
|---|---:|---:|---:|---:|
| Sailing, 41 input tokens | 54.38 | 40.58 | 41.09 | 53.63 |
| Merge sort, 40 input tokens | 80.73 | 57.19 | 56.61 | 83.19 |

Separate ABBA processes used `OXE_METAL_STEP_PROFILE=isolated`.
Compare the median sum of Head and Argmax with Screen, which includes
the reductions. Compilation overlapped some diagnostic processes.
The counters measure GPU passes and introduce extra synchronization.
The two B processes retained 98,086,400 of 98,086,400 scores. A separate
`OXE_METAL_HEAD_AUDIT=1` run checked 53 calls and 196 token rows with
zero mismatches. The five grouped tail norms cannot capture cancellation
within each 256-weight dot.

| Tokens in step | Dense ms | Screen ms | Dense calls | Screen calls |
|---:|---:|---:|---:|---:|
| 1 | 1.855 | 4.324 | 2 | 2 |
| 2 | 1.935 | 8.169 | 8 | 8 |
| 3 | 2.292 | 11.933 | 10 | 12 |
| 4 | 2.479 | 15.761 | 82 | 79 |
| 5 | 5.014 | 19.648 | 2 | 3 |

The [screen derivation and tests](../plane-head-asm.md#experimental-resident-metal-screen)
cover finite intervals, overflow fallback and full-logit replay.

## Nano miniature fixture

No NemoChonk checkpoint was available. Use
`cargo test --locked -p nemoexp --lib metal_decode_parity -- --ignored --nocapture`
for isolated CPU and Metal runs. For ABBA, run the same test binary with
`metal_sequence --ignored --nocapture`, `OXE_NEMO_METAL=on` and
`OXE_NEMO_METAL_ASYNC` set to off, on, on, off. Each process prefills
four tokens per sequence and times eight greedy and eight fixed-draw
decode calls in total. Overlap sums the intersection of the host mixer
and shared FFN interval with the Metal command's GPU timestamps.
It includes any host waits inside that interval. Test builds collect
timestamps only on the asynchronous path.

| Miniature test build | A | B | B | A |
|---|---:|---:|---:|---:|
| Decode tok/s | 135.70 | 166.25 | 166.31 | 147.46 |
| Overlap µs per decode token | 0 | 164.758 | 140.016 | 0 |
| Async calls including prefill | 0 | 406 | 406 | 0 |

The two Metal paths produced identical IDs and zero ULP difference in
all recorded logit rows. The fixture cannot establish large-model
bandwidth, cache residency or production decode speed.
