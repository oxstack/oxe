# v0.9.1 scratch preview on Apple M2 Linux

**Keep both changes in draft.** The combined build matched 780/780 strict greedy output IDs across two models and three passes. Each individual PR also matched 780/780. All 32 server runs recorded 0 B peak swap and 0.00% idle CPU. Every oxe warm edit reused the full prompt.

The combined build led llama.cpp on all five Nanbeige workloads and on MiniCPM5 prefill and warm edit. llama.cpp led on MiniCPM5 prose, code and cold edit. The short output lengths and different greedy continuations limit extrapolation to longer generations.

Compared with v0.9.0, median combined peak anonymous RSS rose from 996.9 to 1006.2 MiB on MiniCPM5 and from 4646.5 to 4651.0 MiB on Nanbeige. MiniCPM5 median major faults fell 10.9% from 583,453 to 520,012, but the third pass reversed direction. The passes overlap substantially. MiniCPM5 prose and code medians fell 16% and 9%. These runs establish neither a repeatable paging benefit nor regression-free performance.

#301 alone raised median peak anonymous RSS on both models. #304 alone saved less than 2 MiB on each and had essentially unchanged median MiniCPM5 major faults. This test covers the Linux CPU server on short prompts. It does not qualify Metal, longer contexts or streamed expert I/O.

Rates below are median tok/s. Cold and warm refer to edit prompt reuse. RSS is the median process high-water mark.

## MiniCPM5-15B-A2.5B Q4_K_M

| Build | Prefill | Prose | Code | Cold | Warm | Warm reuse | RSS GiB | Peak anon MiB | Post-prefill anon MiB | Major faults by pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.9.0 | 32.98 | 3.90 | 4.48 | 4.49 | 22.22 | 122/122 | 7.752 | 996.9 | 922.0 | 641,759 / 583,453 / 385,567 |
| #301 | 37.37 | 2.43 | 4.91 | 3.85 | 32.49 | 122/122 | 7.703 | 1023.2 | 920.6 | 712,888 / 448,025 / 443,324 |
| #304 | 41.95 | 3.21 | 3.17 | 4.39 | 26.41 | 122/122 | 7.811 | 995.4 | 923.0 | 672,485 / 485,529 / 583,548 |
| #301 + #304 | 36.32 | 3.27 | 4.08 | 4.82 | 37.83 | 122/122 | 7.789 | 1006.2 | 922.8 | 562,820 / 520,012 / 405,300 |
| llama.cpp v1.2.0 | 15.45 | 11.95 | 8.91 | 7.16 | 19.96 | 121/122 | 7.492 | 563.1 | 556.5 | 506,605 / 498,465 / 547,170 |

Median client wall time in seconds, including prompt processing and generation.

| Build | Prefill + 2 | Prose | Code | Cold | Warm |
|---|---:|---:|---:|---:|---:|
| v0.9.0 | 5.36 | 13.17 | 11.34 | 13.98 | 1.44 |
| #301 | 4.85 | 17.89 | 11.36 | 12.82 | 0.99 |
| #304 | 4.08 | 15.64 | 14.96 | 12.38 | 1.21 |
| #301 + #304 | 4.22 | 14.96 | 12.62 | 12.97 | 0.85 |
| llama.cpp v1.2.0 | 9.04 | 6.53 | 5.95 | 9.75 | 1.62 |

## Nanbeige4.3-3B Q6_K

| Build | Prefill | Prose | Code | Cold | Warm | Warm reuse | RSS GiB | Peak anon MiB | Post-prefill anon MiB | Major faults by pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.9.0 | 75.90 | 8.88 | 18.39 | 9.15 | 37.70 | 123/123 | 5.099 | 4646.5 | 4538.9 | 8,886 / 10 / 8 |
| #301 | 58.05 | 7.05 | 20.36 | 8.75 | 37.78 | 123/123 | 5.106 | 4652.9 | 4539.2 | 7,904 / 9 / 6,237 |
| #304 | 76.33 | 9.31 | 17.96 | 9.41 | 37.79 | 123/123 | 5.098 | 4644.6 | 4539.1 | 15 / 8,854 / 13 |
| #301 + #304 | 77.25 | 9.02 | 18.56 | 9.09 | 37.61 | 123/123 | 5.105 | 4651.0 | 4540.1 | 435 / 13 / 8 |
| llama.cpp v1.2.0 | 32.07 | 7.24 | 7.31 | 7.11 | 6.63 | 122/123 | 7.272 | 5951.9 | 5911.0 | 146 / 203 / 185 |

Median client wall time in seconds, including prompt processing and generation.

| Build | Prefill + 2 | Prose | Code | Cold | Warm |
|---|---:|---:|---:|---:|---:|
| v0.9.0 | 1.87 | 4.27 | 2.26 | 5.26 | 0.85 |
| #301 | 2.39 | 5.18 | 2.14 | 5.43 | 0.85 |
| #304 | 1.87 | 4.08 | 2.30 | 5.19 | 0.85 |
| #301 + #304 | 1.85 | 4.19 | 2.24 | 5.30 | 0.85 |
| llama.cpp v1.2.0 | 4.40 | 5.30 | 5.07 | 8.41 | 4.82 |

## Reproduction

On 17 December 2026, air ran Linux aarch64 7.3.0-11-1-ARCH with performance governors on a 16 GiB M2 MacBook Air. Both engines used the same target GGUFs, 16,384 context, four decode threads on cores 4–7 and eight prefill threads on cores 0–7. [Raw measurements](V091-AIR-SCRATCH.json) include hashes, launch arguments with paths shortened, request bodies, token IDs, timings and memory counters.

- Built [v0.9.0](https://github.com/oxstack/oxe/commit/b1cfb3e87bd2bf68f46c5508694ddd1fd4309dd7), [#301](https://github.com/oxstack/oxe/commit/affa88ff80ed2258ccb47e86f2a6c47116e4c2e0), [#304](https://github.com/oxstack/oxe/commit/17c00460075ebe771a3409a3ec1c651435df3e4b) and their clean merge with Rust 1.99.1 and `cargo build --release --locked --bin oxe-server`. The merge tree is `941269a4f9201eee1268097da7b689cd0dcff506`. The #301 measurements precede the follow-up startup validator fix. Only #301 and the merge used `OXE_PHASE_SCRATCH_TRIM=1`. All speculative oxe runs auto-discovered DSpark Q8_0 or DFlash2 Q4_K_M at depth seven.
- Built [llama.cpp tag v1.2.0](https://github.com/ggml-org/llama.cpp/tree/7b923e60af99239b876f33c192b736623ab573cf) with GCC 16.1.1, CMake Release, GGML_NATIVE on and shared libraries, UI and OpenSSL off. The tagged executable prints 1.2.0-dev. Used one CPU-only slot with no draft. Disabled repacking on MiniCPM5 because the 8.5 GiB target exceeded available RAM. Left Nanbeige repacking at its default. Removed both build trees before inference.
- Each pass used fresh servers. Pass one ran base, #301, combined, #304, llama.cpp and a v0.9.0 plain greedy control with `--spec-type none`. Pass two reversed the five measured builds. Pass three ran combined, base, llama.cpp, #301, #304. MiniCPM5 ran first. No page-cache flush or thermal normalization. A preliminary MiniCPM5 run that included an extra fixture was discarded before pass one.
- Replayed the five serial v0.9.0 `/completion` requests with temperature zero and EOS ignored. Prefill used 128 uncached IDs (1024–1151) and generated two tokens. Prose, code and both edits generated 32 tokens each. Only the immediate identical edit replay requested reuse. llama.cpp reevaluated the final prompt token. Rates are server-reported prompt or decode tok/s. The wall-time tables include both phases. Generated sequences can differ across engines. Greedy parity checks compare oxe output IDs against both v0.9.0 controls on each model.
- Values are medians over three runs unless listed by pass. RSS is process VmHWM. Peak RssAnon was sampled every 50 ms. Post-prefill RssAnon was taken after the first two output tokens. Anonymous RSS includes weights, KV and allocator retention, so these measurements cannot isolate scratch allocations. Major faults cover process startup through idle. Each user systemd scope had MemorySwapMax=0 and host swap disabled. Idle CPU uses process ticks over five seconds after two seconds of rest.
