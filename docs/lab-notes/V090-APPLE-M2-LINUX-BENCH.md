# Apple M2 Linux · v0.9.0 preview

**Keep CPU defaults.** On Nanbeige4.3-3B Q6_K the resident Vulkan control reached 98.80 tok/s prefill but diverged from plain CPU at greedy token 22. The default CPU server showed mixed changes from v0.8.0. These are development measurements at `a1c48139`.

## Three distinct requests

One run per prompt and build, in table order, with 96 output IDs per request. Rates are whole-prompt prefill and server-reported decode in tok/s. Wall time runs from the client request through the complete response.

| Prompt | Input | v0.8.0 PP / decode | Candidate PP / decode | v0.8.0 / candidate wall s | Candidate plain decode |
|---|---:|---:|---:|---:|---:|
| Sky color | 24 | 46.69 / 8.51 | 47.08 / 9.13 | 11.80 / 11.03 | 7.55 |
| Python merge | 25 | 41.45 / 10.55 | 41.41 / 10.22 | 9.70 / 10.00 | 7.45 |
| Winter energy | 23 | 31.56 / 14.24 | 31.52 / 14.38 | 7.47 / 7.41 | 7.36 |

Start a fresh server per column configuration and prompt set with only `--model` and a loopback port. Both defaults discovered Nanbeige DFlash2 Q4_K_M with depth seven, tree verification and SAM, four decode threads, eight prefill threads and 16,384 context. Plain adds `--spec-type none`. Send the JSON prompts to non-streaming `/completion` at temperature zero, with EOS ignored, token IDs returned and prompt caching disabled. All requests reported strict mode and zero cached tokens. The fixed set ran candidate, baseline, plain. The distinct set ran baseline, candidate, plain. No other benchmark ran concurrently.

For the three distinct candidate requests, wall time minus server prefill and decode was 0.91–1.06 ms. This includes client and HTTP overhead. Streaming, chat templates and proxies were outside the test.

Each default build matched plain CPU on **480/480 greedy IDs** across six requests, including 288/288 on the three distinct prompts. All six server processes recorded 0 B peak cgroup swap, zero OOM kills and 0.00% idle CPU at 100 Hz tick resolution. The candidate default peaked at 4.98 GiB sampled VmHWM and 81.92 °C. No sampled decoding was tested.

## Fixed prompt and replay

Each server received the same 64 input IDs (1024–1087) three times and returned 64 IDs each time. All nine responses matched all 64 plain CPU IDs. Rates below are server tok/s. Wall time covers the first complete loopback HTTP response, including transfer.

| CPU server | First prefill | First decode | Repeat decode 2 / 3 | First wall s |
|---|---:|---:|---:|---:|
| v0.8.0 default | 50.45 | 11.04 | 38.41 / 38.39 | 7.07 |
| Candidate default | 74.28 | 10.66 | 38.44 / 38.45 | 6.87 |
| Candidate plain | 26.53 | 7.16 | 7.12 / 7.50 | 11.35 |

The candidate accepted 40 of 114 draft tokens on the first request and 62 of 62 on each repeat. Speculative history can warm despite zero prefix-cache hits. The repeated rate should stay out of general decode claims. First-request prefill also varies with file residency.

| Direct engine, three fresh processes | Median prefill tok/s | Median decode tok/s | Greedy agreement with plain CPU |
|---|---:|---:|---:|
| CPU, four performance cores | 51.61 | 7.14 | 64/64 each |
| Resident Vulkan | 98.80 | 9.11 | 21/64 each |

At output **22** (one-based), Vulkan picked **297** and CPU picked **152388** in every trial. Subsequent tokens have different histories. Vulkan passed its own bitwise replay at widths 2–8 in all three runs. The same-backend replay cannot establish CPU equivalence. The rate advantage over direct plain CPU does not establish an improvement over the default speculative server.

For the direct CPU control, use the release model library with the resident feature, a sched pool on CPUs 7,6,5,4 with 50 µs spin, default load options, and Engine::new with logits enabled, tracing and profiling off. Both direct controls use 2,560 context, a single prefill of 64 IDs, then 64 greedy steps. Record each input prediction and copy the full output logits each step. The last step produces an unused prediction. Direct runs exclude HTTP and use different timing boundaries from server responses. The first CPU prefill ran at 23.60 tok/s and the next two at 52.35 and 51.61. No claim of a controlled cold-start ratio.

## Measurement boundaries

The [candidate](https://github.com/oxstack/oxe/commit/a1c48139b91324be63eca4c4f73c783123e9147e) is a main snapshot before v0.9.0. The [baseline](https://github.com/oxstack/oxe/commit/e2c2e8234572f43d5c2ed5c61151d5be8bfbd7ab) is the peeled v0.8.0 tag. Both used rustc 1.99.1, repository flags and `cargo build --locked --release -p server --bin oxe-server`. The Apple M2 ran Linux aarch64 with 16 GiB unified memory and both CPU policies on the performance governor. No OS cache flush or clock normalization.

The host already used about 3.4 GiB of zram swap. Each measured process ran under a separate user systemd unit with MemorySwapMax=0. The server unit had a 6,400 MiB limit and the direct controls had 6 GiB. Process VmHWM, VmSwap and SoC die temperature were sampled about every 50 ms with a 95 °C stop. The accompanying [JSON](V090-APPLE-M2-LINUX-BENCH.json) includes cgroup peaks, which can include file cache and the monitor. GPU allocations overlap unified memory. Server idle samples count process user plus system ticks over five seconds after a two-second pause. This measures the resident test server on loopback, outside the installed service.

## What the Vulkan lab verifies

The [standalone qualification](../../crates/vulkan/qualify.rs) used Nanbeige, its DFlash2 draft and MiniCPM5 in that order. The Borealis ICD reported Vulkan 1.4.363. The lab found subgroup 32, cooperative matrix support and an 8,201,961,472-byte heap. With `OXE_VULKAN_QWEN_STEP=1`, 958,464/958,464 packed dot results matched the scalar reference bitwise. All 222 comparisons preserved top-1. The hybrid fixture had up to 1.49e-8 absolute error and the cooperative query differed in 175/256 FP32 bit patterns. This lab has no complete Qwen4 inference or server route. Its opt-in affects only the standalone executable.

The [resident control](../../crates/vulkan/control.rs) uses a different graph with Nanbeige Q6_K, FP16 KV, FP32 prompt operands and 4,439,117,700 logical GPU buffer bytes. To repeat the longer test, change the greedy loop count, throughput numerator and replay length multiplier from 8 to 64. Keep replay widths 2–8. Each process starts with a fresh 64-ID prompt. Timing excludes loading and includes host winner selection and full-logit copies during decode. Replay rewinds to position 64 and checks every logit bit against the sequential GPU run for those widths. It does not test sampling, backend transitions or persisted cache isolation.

## Low-bit CPU results

Local targets were Nanbeige4.3-3B Q6_K (3,722,832,480 bytes) and MiniCPM5-15B-A2.5B Q4_K_M (9,115,883,936 bytes), with DFlash2 and DSpark companions. MiniCPM exceeded the available RAM budget for resident testing and the packed Vulkan control requires Nanbeige. No Qwen4 shards, Q2_K, Q2_0 or Q3_K_XXS target was present. There is no model-level throughput or calibrated Qwen4 tree result for those formats.

| Format | T | Grouped µs | Default µs | Speedup |
|---|---:|---:|---:|---:|
| Q2_K | 1 | 32.125 | 16.833 | 1.91× |
| Q2_K | 2 | 38.083 | 20.750 | 1.84× |
| Q2_K | 4 | 50.459 | 29.208 | 1.73× |
| Q2_K | 8 | 73.208 | 48.750 | 1.50× |
| Q2_0 | 1 | 30.583 | 19.875 | 1.54× |
| Q2_0 | 4 | 58.458 | 46.917 | 1.25× |
| Q2_0 | 8 | 96.292 | 82.875 | 1.16× |

These are row kernel measurements against the grouped fallback in the same build. Run `cargo build --locked --release -p qwen4exp --lib` and pass the Nanbeige path and the same release `*-flash_graph.o` twice to [multilane.sh](../../tools/lab/m2/multilane.sh). Compare the first and last timing columns. CPU 7 processed 256 rows of width 2,048 per call, with T simultaneous activations. Values are medians of three 15-trial medians. The [harness](../../tools/lab/m2/multilane.cpp) also checked finite, bitwise equal outputs for random and requantized embedding inputs at four widths and T=1–9. The row RSS sample in JSON covers the wrapper shell only. The cgroup peak includes its children.
