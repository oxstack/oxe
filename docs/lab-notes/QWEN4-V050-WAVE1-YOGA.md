# Yoga Qwen4-35B-A3B Wave 1 measurements

On 10 December 2026, the best Wave 1 configuration averaged **388.05 tok/s** (Wave 1 · 4096), a **2.26%** gain over the fresh release run. The fresh release baseline averaged **379.46 tok/s**. This result falls 71.95 tok/s below the 460 tok/s lower target. Output mismatches also fail the strict parity requirement. The branch gates the experimental schedule behind `OXE_PREFILL_WAVE1=1`.

## Method

Yoga X1E80100, 12 Oryon cores, Hexagon v73. The server used the Qwen4-35B-A3B-UD-Q4_K_S shards, the installed DSP skeleton, and the built-in blk.40 drafter. Builds ran on oscar-mini from the Yoga source. Both binaries use the v0.4.1 base `0df142c554ff08c01b77817e7f4154f37e272a06`. The reference adds timing instrumentation. The staged-capacity diagnostics can be reproduced at `8032e8c` and the measured candidate at `057ba84`. The release-profile server SHA-256 was `726e67384f7333deada9f5c4f392de34b87d0e7404910d30cfbacfb09d6d4093`, the candidate `38cc30cc7afcc4debfdbc1bb389129e4610f0ea76a5165d6561c7304c35e4ba1`, and the DSP skeleton `ad3e60f9676a0b9f2ba6e5aacfadc0ad95a5d1288b4441719965f66545f6872f`.

The prompt was the first 22,000 Unicode characters of the historical benchmark checkout’s `crates/server/src/qwen4_engine.rs`. Its UTF-8 SHA-256 was `3e550f93b854ea0ff5328375f05a515246ee0c793e867d6f3b6bfb32d3235b93`. The same slice from the release commit and this branch matched byte for byte. Each request to `/completion` reported 6,842 evaluated tokens and zero cached prefix tokens. Temperature was 0.0 and `cache_prompt=false`. Cold means the first request in a new server process, with OS file cache intact. It generated 32 tokens. Each of the following three requests generated 128. Throughput runs had phase timing disabled.

All launches used `--engine qwen4 --ctx-size 65536 --oxe-npu-prefill device --ctx-checkpoints 0 --session-ram-bytes 0`, the indicated `--ubatch-size`, and `OXE_DUAL_MICROBATCH=1`. FastRPC used `OXN_ATTENDED=1`, `FASTRPC_LIB=/usr/lib/libcdsprpc.so`, and `DSP_LIBRARY_PATH=$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73`.

The release groups two configured ubatches per cancellation check and hands the entire slice to one Qwen4 graph. Its CLI setting of 2048 therefore ran trunk graphs of 4096 and 2745 tokens, followed by the last prompt token. Wave 1 bounds each graph to the requested ubatch. Its 2048 run used 2048, 2048, 2048 and 697 tokens before the last token. Its 4096 run used the same graph widths as the historical CLI baseline.

## Live A/B

Rates are tokens/s. Steady prefill and long-prompt decode show the arithmetic mean, median and observed range. RSS is process VmRSS after the third steady response in GiB. Matches use SHA-256 of the returned UTF-8 content.

| Build · CLI ubatch | Cold prefill | Steady prefill | Long decode | RSS | Matches |
| --- | --- | --- | --- | --- | --- |
| v0.4.1 · 2048 | 348.91 | 379.46 / 376.37 / 374.02–387.99 | 53.95 / 54.72 / 51.94–55.18 | 21.102 | 3/3 |
| Wave 1 · 2048 | 327.43 | 375.71 / 375.78 / 369.95–381.42 | 50.43 / 50.25 / 49.80–51.25 | 20.995 | 1/3 |
| Wave 1 · 4096 | 341.68 | 388.05 / 388.11 / 385.69–390.35 | 53.40 / 52.63 / 51.36–56.20 | 21.163 | 3/3 |

The installed release binary independently averaged 381.49 tok/s (376.53–386.65) and matched 3/3 times. The historical run in `yoga-v041-bd16baeb-20261210.md` at `bd16baeb` reported 373.81 tok/s steady prefill, 54.15 tok/s decode and three matching long completions. The fresh comparison uses the requested release commit.

| Build · ubatch | Run | Prefill tok/s | Decode tok/s | RSS GiB | Output |
| --- | --- | --- | --- | --- | --- |
| v0.4.1 · 2048 | cold | 348.91 | 43.12 | 21.079 | H2 |
| v0.4.1 · 2048 | 1 | 387.99 | 51.94 | 21.096 | H1 |
| v0.4.1 · 2048 | 2 | 374.02 | 54.72 | 21.102 | H1 |
| v0.4.1 · 2048 | 3 | 376.37 | 55.18 | 21.102 | H1 |
| Wave 1 · 2048 | cold | 327.43 | 39.45 | 20.936 | H3 |
| Wave 1 · 2048 | 1 | 381.42 | 49.80 | 20.970 | H4 |
| Wave 1 · 2048 | 2 | 369.95 | 50.25 | 20.971 | H1 |
| Wave 1 · 2048 | 3 | 375.78 | 51.25 | 20.995 | H5 |
| Wave 1 · 4096 | cold | 341.68 | 42.77 | 21.081 | H3 |
| Wave 1 · 4096 | 1 | 390.35 | 51.36 | 21.107 | H1 |
| Wave 1 · 4096 | 2 | 385.69 | 52.63 | 21.144 | H1 |
| Wave 1 · 4096 | 3 | 388.11 | 56.20 | 21.163 | H1 |

| Profiled steady request | Prefill tok/s | Output |
| --- | --- | --- |
| v0.4.1 · 2048 | 385.06 | H1 |
| Wave 1 · 2048 | 368.52 | H4 |
| Wave 1 · 4096 | 392.23 | H6 |

| Output | SHA-256 |
| --- | --- |
| H1 | `3b1d5f1ef55a8a23519d5f5660129a65029303ab42130286d2b3cdc890067c23` |
| H2 | `7074a7efd517ef796e741aafd2e67cb4f53cfbc441b2d710047d1be3cd56f9bd` |
| H3 | `682fd19cdd71f050aff46c45dd45862c38fa56168376c00d974b05238debaaa6` |
| H4 | `db708e2c377e5c06c0c03f3d133e783b82456e04771b0fdcac295c3e48f0f887` |
| H5 | `a7308f7d7e57d6bb1a514e4c428f13cf9d3b7ee6d24b1b43ce272ed5fa1e267f` |
| H6 | `dde56f181df4718e36a8d65a127a554fb6114690a5742a751d0580119a957315` |

The 4096 candidate matched 3/3 with profiling off and missed the same hash in the separate profiled request. The archived release at CLI 1024 (true 2048 graph) had also matched just 1/3 historically. Individual divergence causes remain unresolved. The release already uses measured per-shape latencies to choose its dense CPU/HMX row split. The changed routing dispatches some expert/token products previously evaluated by the CPU to the DSP. The CPU tail uses Q8_K activation quantization, and the existing HMX path packs FP16 activations. All runs loaded the same target GGUF and used its existing CPU and DSP weight formats. Matching greedy output on an individual request is a limited parity check.

## Staging and overlap

Both server logs reported 192 MiB of routed-MoE staging. The configured allocations contain 32 MiB of activations, 32 MiB of output and 128 MiB of weights. Wave 1 alternates banks inside those allocations and the existing descriptor table. It submits the first two banks around CPU activation quantization, recycles each completed bank, and leaves the last RPCs outstanding during CPU tail work. Peak additional rpcmem allocated by the change is 0 bytes.

The table measures full DualPipe halves in the single steady profiling request. Pair coverage weights each call by its routed pair count. The last column is median host-observed time from the last queued MoE RPC returning to collection across the steady request. This host interval includes completed work awaiting collection. Establishing physical HMX idle time would require a hardware activity counter.

| Build · CLI ubatch | Tokens/half | Calls | HMX pair share | Median experts | Max staged experts | RPC ready→collect ms |
| --- | --- | --- | --- | --- | --- | --- |
| v0.4.1 · 2048 | 2048 | 76 | 47.47% | 16 | 23 | 33.13 |
| v0.4.1 · 1024 | 1024 | 228 | 74.99% | 43 | 70 | 7.03 |
| Wave 1 · 2048 | 1024 | 228 | 75.02% | 43 | 79 | 6.94 |
| Wave 1 · 4096 | 2048 | 76 | 75.05% | 46 | 78 | 5.45 |

For 2048-token halves, the next ready expert would exceed the weight slot in 0/76 calls and the activation/output slots in 76/76 calls. The release used up to 256 of 256 row tiles in those calls.

One 32 MiB slot holds 8,192 rows of 2,048 FP16 elements. A 2,048-token half routes 16,384 token/expert pairs (top-8), so the release could fit at most 50% of its pairs in a single staging pass, even before expert-row padding. A Wave 1 half-bank holds 4,096 rows. Three perfectly packed waves would be required for 75% coverage, and the observed tile padding generally required a fourth.

For 1024-token halves, the next ready expert would exceed the weight slot in 2/228 calls and the activation/output slots in 0/228 calls. The release used up to 237 of 256 row tiles in those calls.

At 1024 tokens/half, 170 calls used two waves and 58 calls used three. The expert count ranged from 16 to 90.

At 2048 tokens/half, one call used three waves and 75 calls used four. The expert count ranged from 20 to 89.

The roadmap predicted 75 staged plus 11 zero-copy experts and 58% pair coverage. On this prompt the release mostly exhausted row tiles at the historical CLI setting. The expert distribution varied by layer, half and request.

## Phase timings

These are separate profiling runs with one process-cold warmup and one steady request per configuration. Each cell is milliseconds of thread-zero CPU execution outside instrumented waits, followed by host time waiting for a DSP result. Timings use the normal graph executor. CPU work on other cores and asynchronous DSP execution can overlap. Disabling the profiler skips its clock reads and output. Its cached flag check remains. The barrier row measures explicit Rust cooperative barriers. The other row measures the rest of chunk wall time, including library operations and graph coordination. MTP catch-up runs in separate chunks.

### Trunk

| Phase | v0.4.1 · 2048 | Wave 1 · 2048 | Wave 1 · 4096 |
| --- | --- | --- | --- |
| hc_chain | 1383.0 / 209.4 | 1142.9 / 348.5 | 1339.3 / 266.8 |
| gdn_x4 | 716.9 / 0.0 | 739.9 / 0.0 | 721.7 / 0.0 |
| qsa | 2800.8 / 0.0 | 3115.1 / 0.0 | 2978.7 / 0.0 |
| qkv_gate | 585.4 / 866.4 | 441.9 / 885.4 | 596.5 / 877.8 |
| wq | 99.6 / 0.0 | 71.8 / 0.4 | 98.1 / 0.0 |
| shexp | 169.8 / 7.0 | 135.5 / 21.9 | 169.8 / 14.4 |
| moe_cpu | 3370.0 / 0.0 | 3434.2 / 0.0 | 2866.6 / 0.0 |
| ple | 32.1 / 0.0 | 30.0 / 0.0 | 33.1 / 0.0 |
| dense | 173.6 / 178.0 | 150.6 / 188.0 | 171.6 / 172.5 |
| MoE DSP wait | 0.0 | 122.4 | 47.4 |
| Cooperative barriers | 799.3 | 1651.3 | 818.0 |
| Other wall | 5872.8 | 5595.2 | 5817.5 |
| Chunk wall total | 17524.4 | 18332.4 | 17194.6 |

At matching graph widths, Wave 1 reduced trunk MoE leader CPU time by 503 ms. QSA leader CPU time rose by 178 ms and HC-chain DSP wait rose by 57 ms. Across the two trunk chunks the measured wall-time saving was 330 ms.

### MTP catch-up

| Phase | v0.4.1 · 2048 | Wave 1 · 2048 | Wave 1 · 4096 |
| --- | --- | --- | --- |
| hc_chain | 11.7 / 12.3 | 11.7 / 12.3 | 12.4 / 12.2 |
| qsa | 0.1 / 0.0 | 0.1 / 0.0 | 0.1 / 0.0 |
| dense | 74.8 / 0.5 | 79.3 / 2.7 | 73.1 / 1.3 |
| MoE DSP wait | 0.0 | 0.0 | 0.0 |
| Cooperative barriers | 20.3 | 13.5 | 23.7 |
| Other wall | 59.1 | 60.9 | 59.7 |
| Chunk wall total | 179.8 | 181.0 | 183.2 |

### Individual trunk chunks

Values in each phase column are leader CPU / DSP wait in milliseconds. MoE DSP wait appears separately.

| Build · ubatch | Tokens | Wall | hc_chain | gdn_x4 | qsa | qkv_gate | wq | shexp | moe_cpu | ple | dense | MoE wait | Barriers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v0.4.1 · 2048 | 4096 | 10301.9 | 846.1/101.8 | 426.4/0.0 | 1365.3/0.0 | 355.6/518.0 | 61.7/0.0 | 104.2/1.0 | 2118.2/0.0 | 21.1/0.0 | 106.5/104.7 | 0.0 | 388.1 |
| v0.4.1 · 2048 | 2745 | 7222.5 | 536.9/107.6 | 290.5/0.0 | 1435.5/0.0 | 229.8/348.4 | 37.8/0.0 | 65.6/5.9 | 1251.8/0.0 | 10.9/0.0 | 67.1/73.3 | 0.0 | 411.2 |
| Wave 1 · 2048 | 2048 | 4811.6 | 361.3/67.0 | 223.1/0.0 | 456.4/0.0 | 143.6/258.2 | 23.8/0.0 | 43.6/1.8 | 947.0/0.0 | 9.9/0.0 | 47.4/54.3 | 9.2 | 439.3 |
| Wave 1 · 2048 | 2048 | 5590.6 | 384.9/108.6 | 219.3/0.0 | 1110.0/0.0 | 145.3/267.3 | 23.2/0.0 | 42.9/7.4 | 963.4/0.0 | 9.2/0.0 | 48.9/52.9 | 9.9 | 439.3 |
| Wave 1 · 2048 | 2048 | 5573.1 | 376.7/129.8 | 221.4/0.0 | 1127.9/0.0 | 143.0/265.7 | 23.5/0.0 | 44.2/10.0 | 989.8/0.0 | 8.6/0.0 | 47.5/56.6 | 10.1 | 411.5 |
| Wave 1 · 2048 | 697 | 2357.2 | 19.8/43.1 | 76.2/0.0 | 420.8/0.0 | 10.0/94.1 | 1.2/0.4 | 4.8/2.7 | 534.0/0.0 | 2.3/0.0 | 6.9/24.3 | 93.2 | 361.2 |
| Wave 1 · 4096 | 4096 | 9910.1 | 804.7/161.7 | 425.7/0.0 | 1440.7/0.0 | 361.1/525.4 | 59.8/0.0 | 104.1/9.1 | 1649.7/0.0 | 21.1/0.0 | 102.2/101.6 | 28.9 | 480.3 |
| Wave 1 · 4096 | 2745 | 7284.5 | 534.5/105.1 | 296.0/0.0 | 1538.0/0.0 | 235.4/352.4 | 38.3/0.0 | 65.7/5.3 | 1216.9/0.0 | 12.0/0.0 | 69.4/70.9 | 18.6 | 337.7 |

<details>
<summary>Individual MTP catch-up chunks</summary>

| Build · ubatch | Chunk | Tokens | Wall | HC chain | QSA | Dense | Barriers |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v0.4.1 · 2048 | 1 | 1024 | 28.8 | 1.9/1.8 | 0.0/0.0 | 11.0/0.2 | 2.5 |
| v0.4.1 · 2048 | 2 | 1024 | 27.0 | 1.5/1.9 | 0.0/0.0 | 11.8/0.1 | 2.9 |
| v0.4.1 · 2048 | 3 | 1024 | 26.8 | 1.9/1.8 | 0.0/0.0 | 10.9/0.1 | 3.4 |
| v0.4.1 · 2048 | 4 | 1024 | 25.5 | 1.5/1.9 | 0.0/0.0 | 10.9/0.1 | 2.7 |
| v0.4.1 · 2048 | 5 | 1024 | 26.1 | 1.9/1.8 | 0.0/0.0 | 11.5/0.0 | 2.6 |
| v0.4.1 · 2048 | 6 | 1024 | 27.8 | 1.7/1.8 | 0.0/0.0 | 11.2/0.0 | 4.7 |
| v0.4.1 · 2048 | 7 | 697 | 17.7 | 1.2/1.3 | 0.1/0.0 | 7.3/0.0 | 1.5 |
| Wave 1 · 2048 | 1 | 1024 | 28.8 | 1.9/1.9 | 0.0/0.0 | 12.1/0.4 | 1.5 |
| Wave 1 · 2048 | 2 | 1024 | 28.0 | 1.5/1.9 | 0.0/0.0 | 12.4/0.5 | 1.8 |
| Wave 1 · 2048 | 3 | 1024 | 26.4 | 1.5/1.8 | 0.0/0.0 | 12.2/0.4 | 1.8 |
| Wave 1 · 2048 | 4 | 1024 | 25.8 | 1.8/1.8 | 0.0/0.0 | 12.6/0.4 | 1.2 |
| Wave 1 · 2048 | 5 | 1024 | 26.5 | 2.1/1.7 | 0.0/0.0 | 11.2/0.4 | 3.0 |
| Wave 1 · 2048 | 6 | 1024 | 25.7 | 1.6/1.8 | 0.0/0.0 | 11.2/0.4 | 2.6 |
| Wave 1 · 2048 | 7 | 698 | 19.7 | 1.2/1.3 | 0.0/0.0 | 7.6/0.2 | 1.6 |
| Wave 1 · 4096 | 1 | 1024 | 28.0 | 2.0/1.9 | 0.1/0.0 | 10.9/0.0 | 1.6 |
| Wave 1 · 4096 | 2 | 1024 | 26.1 | 1.9/1.8 | 0.0/0.0 | 10.3/0.1 | 3.6 |
| Wave 1 · 4096 | 3 | 1024 | 26.6 | 1.9/1.8 | 0.0/0.0 | 11.1/0.9 | 2.3 |
| Wave 1 · 4096 | 4 | 1024 | 27.3 | 1.8/1.9 | 0.0/0.0 | 11.1/0.0 | 3.6 |
| Wave 1 · 4096 | 5 | 1024 | 26.6 | 1.7/1.8 | 0.0/0.0 | 11.4/0.0 | 3.2 |
| Wave 1 · 4096 | 6 | 1024 | 27.9 | 1.9/1.8 | 0.0/0.0 | 11.1/0.1 | 4.4 |
| Wave 1 · 4096 | 7 | 697 | 20.8 | 1.2/1.3 | 0.0/0.0 | 7.3/0.1 | 5.0 |

</details>

## Shutdown and validation

All A/B servers received SIGTERM and exited with status 0. The harness used a finally block to start the user’s oxe.service and read /v1/models on port 8090 after each launch. CMA figures below are KiB. The middle sample is the lowest sampled after a response.

| Build · ubatch | Before | Sampled in use | After SIGTERM | CMA allocator pages before / after | Exit |
| --- | --- | --- | --- | --- | --- |
| v0.4.1 · 2048 | 59552 | 160 | 57556 | 15120 / 15120 | 0 |
| Wave 1 · 2048 | 49536 | 2128 | 59480 | 15120 / 15120 | 0 |
| Wave 1 · 4096 | 59484 | 12384 | 59644 | 15120 / 15120 | 0 |
| v0.4.1 · 2048 (profile) | 57556 | 212 | 59604 | 15120 / 15120 | 0 |
| Wave 1 · 2048 (profile) | 59644 | 12372 | 59676 | 15120 / 15120 | 0 |
| Wave 1 · 4096 (profile) | 59676 | 10320 | 57552 | 15120 / 15120 | 0 |
| Reference cap probe · 2048 | 59600 | 41168 | 59616 | 15120 / 15120 | 0 |
| Reference cap probe · 1024 | 59692 | 18512 | 59544 | 15120 / 15120 | 0 |
| Wave 1 flag off · 2048 | 59544 | 152 | 57612 | 15120 / 15120 | 0 |
| v0.4.1 · 2048 repeat | 59660 | 80 | 59572 | 15120 / 15120 | 0 |

On the release run the initially sampled CmaFree recovered from 59,552 to 57,556 KiB after exit, with all 15,120 allocator pages available. CmaFree subsequently reached 59,604 KiB after the next reference exit. The release reference, 4096 candidate profile and flag-off candidate control each tripped the 1 MiB post-shutdown tolerance at 15 seconds. After service restoration, the 4096 profile had recovered from 57,552 to 59,600 KiB against its 59,676 KiB starting sample, with all allocator pages available. The flag-off control reached 59,660 KiB during the subsequent Yoga library tests.

With the candidate binary and the Wave 1 flag unset, two of three steady requests matched the reference hash (H4, H1, H1).

| Build · CLI ubatch | Cold prefill | Steady prefill | Long decode | RSS | Matches |
| --- | --- | --- | --- | --- | --- |
| Wave 1 flag off · 2048 | 343.89 | 373.02 / 371.11 / 367.26–380.70 | 51.40 / 52.18 / 47.16–54.85 | 21.165 | 2/3 |

An independent final process restart of the release reference averaged 383.55 tok/s (median 382.15, range 377.26–391.24), and reproduced H1 on all three steady responses. The restored production service returned HTTP 200 from `/v1/models`, port 18094 had no listener, and final `CmaFree` was 59,572 KiB with 15,120 allocator pages available.

The 85% trial that collected waves into an in-place launch tensor was discarded. At ubatch 4096 it logged an HC-chain nonfinite/FP16-overflow fallback. Its timings are excluded from the candidate A/B.

All six primary throughput and profiling launches registered 325 dense device linears, the HC chain and fused MoE. Their server logs reported zero device errors, failed RPCs, fault-latched CPU fallbacks or recomputed MoE waves. The CPU expert tail is part of the planned partition. The kernel journal recorded no OOM kills, CDSP faults or IOMMU faults over the A/B period.

The model-free suite exercised multi-wave packing and descriptor reuse, forced dense splitting at a non-tile-aligned sequence length, and `dual_microbatch_parity_1t_and_8t`. Both `cargo test -p qwen4exp --features npu-prefill --lib` and its `OXE_PREFILL_WAVE1=1` run passed all 138 tests on oscar-mini. The Yoga checkout passed `./tools/ci/fmt_check.sh` and `python3 tools/ci/scan_tree.py`. The same 138 tests also passed on Yoga with Wave 1 enabled and one test running at a time (60.01 s).

## DFlash2 files

Repository metadata at revision `66d7eb473e4a26ce6331e7cf78a2551b439e341a`. [gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/tree/66d7eb473e4a26ce6331e7cf78a2551b439e341a)

| Filename | Bytes | Format |
| --- | --- | --- |
| .gitattributes | 1,657 | Ancillary file |
| LICENSE | 11,539 | Ancillary file |
| NOTICE | 1,063 | Ancillary file |
| Qwen4-35B-A3B-DFlash2-BF16.gguf | 801,484,032 | BF16 |
| Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf | 240,356,608 | Q4_K_M |
| README.md | 4,201 | Ancillary file |

Repository metadata at revision `fa5e3c75a6f798427e28345ae7716dc4c0af20f9`. [loom-fun/Qwen4-35B-A3B-dflash2-GGUF](https://huggingface.co/loom-fun/Qwen4-35B-A3B-dflash2-GGUF/tree/fa5e3c75a6f798427e28345ae7716dc4c0af20f9)

| Filename | Bytes | Format |
| --- | --- | --- |
| .gitattributes | 1,587 | Ancillary file |
| LICENSE | 11,358 | Ancillary file |
| NOTICE | 1,443 | Ancillary file |
| Qwen4-35B-A3B-DFlash2-Q8_0.gguf | 420,178,784 | Q8_0 |
| README.md | 3,015 | Ancillary file |
| convert_qwen4_dflash2_gguf.py | 8,632 | Ancillary file |
