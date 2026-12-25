# v0.9.0 final benchmark on Apple M2 Linux

On 17 December 2026, [main at 5ca5967b](https://github.com/oxstack/oxe/commit/5ca5967bd63b03dc52715db1190c5e411130f2c3) matched plain greedy decoding on **780/780 output IDs** and **12/12 concurrent chat responses**. Both models reported multi-stream enabled with a 250 ms quantum. **Zero single-stream regression remains unverified.** Several default medians fell below the FIFO control.

## Strict CPU defaults

Three fresh servers per model. Rates are median tok/s. RSS columns show the median and maximum of the three process high-water marks in GiB. [Raw results and exact requests](V090-APPLE-M2-LINUX-FINAL.json) include timings, IDs, messages, startup settings, binary hash and memory counters.

| Model | Prefill | Prose | Code | Cold edit | Warm edit | Median peak RSS | Max RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 38.44 | 5.75 | 4.22 | 5.67 | 37.69 | 8.19 | 8.22 |
| Nanbeige | 45.62 | 8.58 | 18.52 | 8.99 | 38.06 | 5.11 | 5.12 |

| Model | Peak swap | Idle CPU | Greedy IDs | Concurrent chats | Major faults by run |
|---|---:|---:|---:|---:|---|
| MiniCPM5 | 0 B | 0.00% | 390/390 | 6/6 | 493,997 / 556,775 / 527,612 |
| Nanbeige | 0 B | 0.00% | 390/390 | 6/6 | 8,956 / 18 / 12 |

MiniCPM5-15B-A2.5B Q4_K_M discovered DSpark Q8_0. Nanbeige4.3-3B Q6_K discovered DFlash2 Q4_K_M. Both used depth seven, four decode threads, eight prefill threads and 16,384 context. FLUX.2 Klein was skipped because no local weights were found.

## Single-stream comparison

The isolated FIFO control disabled scheduling with `--fair-quantum-ms 0`. Its health response reported multi-stream off and a zero quantum. This changes dispatch, including automatic batching eligibility. Each change below is the default median divided by the FIFO median, minus one, expressed as a percentage.

| Model | Prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 FIFO | 49.99 | 5.51 | 5.95 | 6.13 | 73.51 |
| MiniCPM5 change | −23.1% | +4.5% | −29.1% | −7.6% | −48.7% |
| Nanbeige FIFO | 76.98 | 8.94 | 18.40 | 9.35 | 37.73 |
| Nanbeige change | −40.7% | −4.1% | +0.7% | −3.9% | +0.9% |

File residency varied across runs. MiniCPM5's 8.5 GiB target exceeded the 7.0 GiB available at the start. Nanbeige default prefill ranged from 38.01 to 79.34 tok/s. These three-run comparisons cannot isolate scheduler overhead from paging and run order. No cache flush or thermal normalization was performed.

## Reproduction and limits

- The Apple M2 host was a 16 GiB Apple M2 MacBook Air running Omarchy Linux aarch64 7.3.0-11-1-ARCH with performance governors. Rust 1.99.1 built the server with `CARGO_TARGET_DIR=/tmp/oxe-target-v090-m2 cargo build --release --locked -p server --bin oxe-server`. The pinned workspace still declares 0.8.0. The build directory was removed before measurement.
- Each fresh user systemd scope had `memory.max=max` and `MemorySwapMax=0`. Host swap was disabled. All 18 scopes recorded zero peak swap and zero OOM kills. Earlier capped trials are excluded. RSS uses server VmHWM after requests and idle. Idle CPU counts process user and system ticks at 100 Hz for five seconds after two seconds of rest. Every default interval recorded zero ticks.
- Start the default server with only `--model` and a loopback `--port`. Run MiniCPM5 first. For each model run default, FIFO and plain in passes one and three, reversing that order in pass two. Only the plain reference adds `--spec-type none` to the default command. No opt-in engine settings were used for the headline runs.
- Send five serial greedy requests to `/completion`. Whole-prompt prefill uses 128 uncached IDs from 1024 through 1151 and two output IDs. Prose, code and both edits use server decode rates over 32 output IDs each with EOS ignored. MiniCPM5 evaluated 21, 22 and 122 input tokens for prose, code and cold edit. Nanbeige evaluated 22, 24 and 123. Only the immediate identical warm edit enabled prompt reuse. It reused the complete edit prompt in every run.
- Compare each returned ID array with its same-pass plain equivalent. All 30 default sequences matched exactly. The HTTP responses do not expose full-vocabulary logits, so 0-ULP logit equality was not measured.
- Each default `GET /health` returned `multi_stream: true` and `fair_quantum_ms: 250`. After the serial workload, release two client threads together for distinct nonstreaming greedy `/v1/chat/completions` requests capped at 16 tokens. Compare each assistant message, finish reason and output count against serial plain requests. All matched, including the exact content bytes. No response reported `fair_yields`. The [dispatcher](../../crates/server/src/service.rs) can select native batching before fair slicing. These checks establish concurrent completion and output parity only.
