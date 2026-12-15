# Wave 6B on Apple M4 Pro

[Raw receipts](V072-M4-SME2-PRODUCTION.json) · [Measured candidate](https://github.com/oxstack/oxe/tree/c0248a631d8b874c84d949bc9a442cb39b41c5d2) · [Control](https://github.com/oxstack/oxe/tree/bbdb118e738453710ca265f187de19c00cb30c8d) · [Wave 6 lab](https://github.com/oxstack/oxe/tree/66c523c3595a1f28cac369821c5caa19b273976b)

**The [selected defaults](https://github.com/oxstack/oxe/tree/de8d8c30a8155d5f1e968a193d44684cbf005ae1) beat llama.cpp Metal on 16/16 HTTP wall medians and 16/16 decode medians.** Whole-prompt prefill won 6/13. Against main, defaults won 7/16 wall, 8/16 decode and 5/13 prefill. The 2K summary reached 95.3 tok/s. The 4K summary reached 82.8, just 0.3 above llama.cpp and short of the 95 target. This is a count of observed medians. The narrow wins can reverse with ordinary run variation.

## Selected defaults

The following independent three-pass repeat uses the same protocol and rotation as the router experiment below. Each triple gives **selected defaults / main / llama.cpp Metal**. The JSON records this series in `default_passes` and the earlier experiment in `passes`. Both series precede the separate stream descriptor fix. Both oxe arms matched all 48 visible responses against the same plain reference in this repeat.

| Request | Decode tok/s | HTTP ms | Prefill tok/s | Matches plain |
| --- | ---: | ---: | ---: | --- |
| mini prefill2k | 95.3 / 72.0 / 87.6 | 2829 / 3045 / 3097 | 993.6 / 985.6 / 895.8 | yes |
| mini prose | 116.2 / 120.0 / 97.0 | 1249 / 1213 / 1408 | 218.5 / 221.0 / 331.2 | yes |
| mini code | 118.6 / 119.6 / 97.6 | 1536 / 1516 / 1745 | 238.1 / 257.9 / 380.4 | yes |
| mini edit_cold | 140.3 / 135.0 / 92.0 | 2508 / 2509 / 3130 | 898.4 / 906.0 / 932.2 | yes |
| mini edit_warm | 212.9 / 226.6 / 92.7 | 903 / 849 / 2076 | — | yes |
| mini prefill4k | 82.8 / 79.9 / 82.5 | 5102 / 4809 / 5486 | 912.8 / 982.2 / 835.2 | yes |
| qwen prefill6k | 61.1 / 59.1 / 42.2 | 9365 / 9776 / 11465 | 668.8 / 636.3 / 557.1 | yes |
| qwen prose | 48.9 / 60.3 / 43.0 | 2875 / 2419 / 3279 | 148.4 / 149.3 / 135.9 | yes |
| qwen code | 68.8 / 63.0 / 43.2 | 2640 / 2827 / 3988 | 168.9 / 203.2 / 170.6 | yes |
| qwen edit_cold | 139.0 / 150.8 / 43.1 | 3132 / 3035 / 6203 | 563.1 / 560.5 / 576.6 | yes |
| qwen edit_warm | 163.8 / 180.8 / 42.9 | 1176 / 1064 / 4497 | — | yes |
| nano prefill2k | 34.5 / 35.3 / 33.5 | 8550 / 8341 / 8791 | 361.1 / 372.7 / 350.1 | yes |
| nano prose | 40.3 / 40.4 / 36.3 | 3456 / 3453 / 3673 | 184.0 / 187.8 / 307.2 | yes |
| nano code | 39.9 / 36.7 / 36.3 | 4323 / 4678 / 4638 | 205.3 / 201.7 / 256.7 | yes |
| nano edit_cold | 54.7 / 54.2 / 34.9 | 6342 / 6623 / 8374 | 376.2 / 350.3 / 368.6 | yes |
| nano edit_warm | 87.0 / 84.0 / 33.7 | 2209 / 2287 / 5702 | — | yes |

The 2K decode medians were 95.3 versus 72.0 tok/s on main (+32%). At 4K, main still finished 293 ms sooner. The only new default affecting these requests is the earlier MiniCPM5 attention cutoff. Differences on Qwen4 and Nanbeige cannot be attributed to the opt-in kernels.

Pooled acceptance for defaults / main was 1,175 of 1,474 / 1,166 of 1,469 on Mini, 1,687 of 2,372 / 1,704 of 2,355 on Qwen and 1,658 of 2,579 / 1,653 of 2,537 on Nano. Acceptance fell on the latter two. Peak process RSS in GiB was 10.25 / 10.23, 21.81 / 21.17 and 5.47 / 5.47 respectively. Median queue, render and tokenize costs were 0.011, 0.083 and 0.078 ms. Maxima reached 1.205, 7.834 and 5.338 ms. These are component timings only.

## Router experiment

**Enable the earlier exact tiled-attention cutoff for MiniCPM5 on supported Macs. Keep ordered routers and block-scaled SMOPA opt-in.** The earlier router-enabled candidate won 14/16 wall times, 14/16 decode rates and 6/13 whole-prompt prefill rates against llama.cpp Metal. Against main it won 6/16, 5/16 and 6/13 respectively. In that run neither MiniCPM5 summary reached 95 tok/s. A release-wide speedup is unsupported.

The second three-pass table measures the router-enabled candidate. The final defaults remove automatic router packing. Set `OXE_SME2_ROUTERS=1` to exercise those projections alongside automatic Metal prefill. Use `OXE_METAL=sme` to qualify quantized CPU panels, and add `OXE_DFLASH2_QUANT=bf16` to exercise BFMOPA in the drafter. No new target arithmetic is enabled by default. No FP16 projection, GPU decode or new speculation policy shipped.

### Live HTTP with routers enabled

Each triple is **candidate / main / llama.cpp Metal**. Each cell takes the median of three measurements independently. Wall time covers the entire localhost JSON request and response. Decode and whole-prompt prefill use the servers' reported rates. Warm repeats have different cache hits, so their prefill rates are omitted.

| Request | Decode tok/s | HTTP ms | Prefill tok/s | Matches plain |
| --- | ---: | ---: | ---: | --- |
| mini prefill2k | 92.3 / 67.6 / 91.9 | 2823 / 3137 / 3060 | 1006.5 / 980.2 / 897.8 | yes |
| mini prose | 101.4 / 97.9 / 101.1 | 1422 / 1459 / 1353 | 205.6 / 219.8 / 335.5 | yes |
| mini code | 113.2 / 89.2 / 100.9 | 1587 / 1964 / 1692 | 254.0 / 251.4 / 382.2 | yes |
| mini edit_cold | 135.0 / 140.3 / 95.9 | 2618 / 2622 / 3050 | 860.9 / 835.8 / 932.7 | yes |
| mini edit_warm | 187.4 / 227.5 / 94.8 | 1026 / 845 / 2030 | — | yes |
| mini prefill4k | 73.4 / 82.2 / 82.0 | 5308 / 4771 / 5523 | 871.6 / 987.8 / 823.4 | yes |
| qwen prefill6k | 56.1 / 48.5 / 44.2 | 9474 / 10084 / 12102 | 667.3 / 632.4 / 523.6 | yes |
| qwen prose | 51.4 / 57.1 / 45.1 | 2799 / 2579 / 3141 | 141.8 / 160.2 / 136.0 | yes |
| qwen code | 61.5 / 70.8 / 44.0 | 2931 / 2584 / 3932 | 162.7 / 164.3 / 169.9 | yes |
| qwen edit_cold | 133.0 / 132.1 / 44.4 | 3276 / 3415 / 6016 | 559.1 / 513.6 / 576.7 | yes |
| qwen edit_warm | 156.1 / 156.5 / 44.2 | 1234 / 1230 / 4375 | — | yes |
| nano prefill2k | 31.3 / 31.9 / 33.5 | 8468 / 8447 / 8892 | 367.3 / 375.4 / 345.4 | yes |
| nano prose | 35.0 / 37.4 / 34.7 | 3952 / 3727 / 3844 | 185.2 / 180.1 / 292.8 | yes |
| nano code | 35.9 / 37.1 / 33.2 | 4814 / 4632 / 5093 | 200.8 / 206.2 / 213.8 | yes |
| nano edit_cold | 48.0 / 54.5 / 33.0 | 7011 / 6352 / 9125 | 364.1 / 377.3 / 319.4 | yes |
| nano edit_warm | 86.5 / 87.3 / 30.7 | 2221 / 2200 / 6252 | — | yes |

15 December 2026, macOS 27.2.1, Apple M4 Pro, 12 CPU cores, 48 GiB. The models were MiniCPM5-15B-A2.5B Q4_K_M with DSpark, Qwen4-35B-A3B UD-Q4_K_S with DFlash2 and Nanbeige4.3-3B Q6_K with Q4_K_M DFlash2. The Qwen4 draft file contains BF16, but the server reported mixed `q4_k` in this suite. Context 16,384, one sequence, temperature zero, thinking disabled, strict oxe, draft cap seven, automatic Metal. Qwen4 prewarmed all 40 layers and 256 experts per layer. The llama.cpp executable and libraries match the [Wave 6 build](https://github.com/ggml-org/llama.cpp/tree/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) by digest. Its source attribution comes from that build directory.

Each pass ran MiniCPM5, Qwen4, then Nanbeige. Within a model the first pass ran main, candidate, llama.cpp. The second and third rotated that order by one and two slots. Each arm started a fresh process. Requests used the Wave 6 prompt hashes and order, with an immediate cached repeat after the cold edit. The summaries used 2,129, 3,942, 5,548 and 2,414 prompt tokens respectively for Mini 2K, Mini 4K, Qwen and Nano, each requesting 64 output tokens. Prose, code and edit requested 128, 160 and 192. No build or other benchmark ran alongside the timed suite. Startup time is excluded. Three samples leave uncertainty from thermals, caches, scheduling and adaptive proposal counts.

Both oxe builds matched a fresh non-speculative main process per model on all **48/48** responses each. Each comparison checks the request hash, UTF-8 content SHA-256, finish reason and usage. Plain controls ran alongside compilation for correctness only. This checks visible responses, without claiming hidden token-ID parity or full-logit identity. The suite did not exercise the forced SMOPA or explicit BF16 paths. The separate default and BF16 smoke runs in the receipt are correctness checks only.

For Mini 2K the three candidate decode samples were 92.34, 79.28 and 94.92 tok/s. Main recorded 65.78, 67.62 and 69.49. The 0.4 tok/s median advantage over llama.cpp is smaller than the observed variation. For Mini 4K the candidate recorded 73.44, 62.88 and 81.64 versus 82.24, 72.60 and 82.61 on main. Its 3,942-token prompt rounds up to 4,096 positions, so both builds already use tiled attention. The earlier threshold cannot explain that regression.

Pooled accepted / proposed counts for candidate versus main were 1,198/1,494 versus 1,205/1,545 on Mini, 1,665/2,425 versus 1,657/2,410 on Qwen and 1,654/2,578 versus 1,645/2,516 on Nano. Acceptance was lower on Qwen and Nano. Nano's default quantized kernel was unchanged, so its variation cannot establish a SMOPA effect.

Peak process RSS across passes in GiB for candidate / main was 10.29 / 10.23 on Mini, 21.76 / 21.54 on Qwen and 5.47 / 5.47 on Nano. Candidate median queue, render and tokenize costs were 0.010, 0.088 and 0.072 ms. Maxima were 1.505, 5.360 and 1.468 ms. Mini's resident server recorded 0.0% CPU over five idle seconds at centisecond resolution. No SSE, proxy or Linux cgroup measurements.

## Why the MiniCPM5 summaries differ

An instrumented build recorded worker zero's existing phase counters after each target call, including barrier wait. Each row gives the median over single-token steps in one separate run. These phase medians need not sum to the total. Attention core includes KV work. The fused expert phase includes gate, up and down. Router includes shared-expert work. The counters do not resolve DRAM bandwidth or isolate KV traffic.

| Prompt | M=1 steps | Total ms/step | QKV | Attention core | Output projection | Router | Experts | Head | DSpark ms/request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 61 | 13.184 | 1.596 | 5.156 | 0.696 | 0.449 | 4.038 | 0.939 | 13.650 |
| 4K | 55 | 10.035 | 1.450 | 2.655 | 0.625 | 0.433 | 3.792 | 0.942 | 8.716 |

DSpark ran once per summary. The server recorded 0/5 and 5/20 accepted proposals across all sources. The macOS cooldown already bypasses subsequent neural drafting. Eliminating that entire draft call would save only 1.5% and 1.1% of reported decode time. The 2K request still paid for repeated per-head KV reads. Lowering the tiled cutoff from 4,096 to 1,024 in a separate three-pair run with ordered routers disabled changed 2K decode from 63.9 to 87.0 tok/s and 4K from 70.8 to 68.8. All twelve response hashes matched plain. The third 2K control fell to 43.1 tok/s. These short runs do not isolate a stable percentage gain.

## Arithmetic and dispatch

- Ordered FMOPA packs persistent FP32 router panels by reduction lane. The M=1 leaf reads the activation directly. MiniCPM5 partitions 160 experts in whole panels across the engine team. The fused Qwen4 graph assigns the projection to one worker and keeps its original synchronization before selection. The differential test compares all output bits against the engine NEON dot at K=16, 2,048 and 2,560 for every M from 1 through 16.
- BFMOPA pairs BF16 weights and rounds FP32 activations to BF16. A unit test exhibits an actual difference from BF16 × FP32. In a separate instrumented Qwen4 code-only experiment with explicit BF16 weights, the median of three per-run median first-block draft times fell from 35.23 to 18.08 ms. Decode rose from 51.5 to 60.1 tok/s. All six content digests matched plain. Pooled server acceptance rose from 191/393 (48.6%) to 285/582 (49.0%). Individual ratios varied. The cost model changes how often it drafts. This prototype kept a row-major copy and used aligned worker groups. The branch releases the original after packing and handles partial groups. These timings apply to the prototype only.
- SMOPA already had full scale application in the forced GGUF path. The candidate unpacks eight adjacent codes together. At M=16, K=2,048 and N=1,024, the full operation including staging and extraction took 1,628 / 284 µs for Q4_K, 1,721 / 368 µs for Q6_K and 1,225 / 238 µs for Q8_0 (SMOPA / NEON, three-run medians). All matched bitwise. The isolated integer dot speedup does not survive the full operation.

## Reproduction and release checks

The signed v0.7.1 dogfood install ran before any checkout or build commands. GitHub CLI verified the release workflow attestation for `bbdb118`. Both installed binaries matched the archive byte for byte. Their macOS signatures are ad hoc and passed local verification. The CLI and release server link only system dylibs and frameworks, as do both benchmark builds. Version and update checks reported v0.7.1 current. Doctor exited 0 with 12 cores, 48 GiB total, 31.57 GiB available, SME2 and Metal. It did not report ANE. The update agent was loaded and idle with last exit 0. The inference service was unloaded.

Build both revisions using the pinned production ggml libraries including the M1 archives, Rust 1.100.1 and `CARGO_PROFILE_RELEASE_DEBUG=0 cargo +1.100.1 build --release --locked -p server --features flash --bin oxe-server`. Use the argument vectors and environment in the JSON, substituting local GGUF files by basename. Generate bodies with [tiers.py](../../tools/lab/macos/tiers.py) `request_body` in strict mode, the [prompt manifest](V070-APPLE-M4-PRO-VS-LLAMACPP.json) and `git show v0.5.18:crates/server/src/workspace_sam.rs`. Use the case order in the receipt. Set `X-Oxe-Session` to the recorded mode and case stem joined by a hyphen. Wait for health and Qwen prewarm before starting the timer.

The new assembly and its private ZA wrappers compile only on macOS arm64. The baseline checks SME, SME2 and the three arithmetic features, accepting Darwin's unprefixed arithmetic keys. The final gate checks RDSVL before packing. Each streaming entry checks for 16 words before loading. No M1–M3 hardware runs, independent FP32 / llama.cpp logit comparison, sampled speculation audit or cross-session cache qualification were performed here.

Rust 1.100.1 workspace Clippy with all targets and warnings denied, formatting, both environment documentation tests and the tree scan passed. Library tests passed for gguf (23), int8-gemm (40), kernels-sys (60) and model (275). Ten Qwen4 streaming tests initially exhausted local storage because deleted synthetic sidecars remained open. The separate follow-up `86924b7` makes the stream own the file through I/O thread shutdown. All 17 stream tests then passed. The rerun of qwen4exp had 186 passes, 6 ignored and one failure in `graph::s1_tests::fuse_gdn_and_attn_selftest`. A clean build of `bbdb118` reproduced the same six bitwise diagnostics at one thread. The failure remains open.
