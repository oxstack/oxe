# Singularity and Wave 4 on Snapdragon X Elite 12c (X1E80100)

**13 December 2026 · AC via USB PD · Linux 7.3.6-47-omarchy · aarch64**

**Device strict parity was incomplete.** Assembly off and on matched 8/9 token hashes on the first pass and 9/9 on the reverse-order repeat. Qwen4 changed its 5,504-token result between two runs of the same off binary. All MiniCPM5 strict starts agreed. A separate CPU-only Qwen4 pair matched 4/4 within that configuration.

**Sharing the top-two cutoff made the single-token head 1.322× faster on MiniCPM5 and 1.371× faster on Qwen4** than exhaustive Q6_K GEMV. Both controls with worker-local cutoffs were slower than GEMV. These are head-only results.

- **OXE2** verified all 7,628,800 row pairs across the two targets. None were silent. The measured saving was **0 MB**.
- **Adreno** matched the integer reference. Turnip emitted mixed DP4ACC on this chip. The four-token 512-row case measured **108.2 GOPS**.
- **DMA-BUF** sharing passed on the stock kernel with no application staging. The experimental queue ioctl was absent. Stock CDSP interrupt RTT was **283.752 µs** at p50.
- **Wave 4** matched all three reference transcripts. Q4_K and Q6_K improved across all 16 lane counts. Q8_0 GEMV regressed at 15 of them.

[Per-request metrics and SHA-256](X-ELITE-SINGULARITY-HTTP.csv) · [Full layer counts, kernel timings, GPU and device checks](X-ELITE-SINGULARITY-WAVE4.txt)

## Test conditions

- Preview [e0bc6ec](https://github.com/oxstack/oxe/tree/e0bc6eceac9327dc5d947ff00b1f5731855fe101), Cargo version 0.5.18, Rust 1.100.1, GCC 16.1.1. Both locked release servers used the same engine sources, `oryon-1` target and `flash-npu-device` feature. Only the assembly selection changed between builds.
- 12 Oryon cores online, 32 GiB installed, 30.72 GiB visible. Performance profile, `schedutil`, boost disabled, reported maximum 3,417.6 MHz. The USB PD source was online and the battery was charging at 31% on initial inspection. The separate mains indicator read zero. Every benchmark ran under `systemd-run --user --scope -p MemorySwapMax=0` with the cgroup limit checked. Timing runs were serialized on a live desktop with automatic clocks.
- Adreno X1-85, Vulkan device ID `0x43050c01`, Turnip Mesa 26.3.1-arch1.3, Vulkan 1.4.363, GPU governor `simple_ondemand`. The six shader processors are from the hardware specification. Vulkan identified the GPU and driver. Hexagon v73 HMX used the installed device library for serving. The RTT test used a separate temporary echo service.
- Local MiniCPM5-15B-A2.5B Q4_K_M and Qwen4-35B-A3B UD-Q4_K_S, both Qwen4 shards in order. Serving adds DSpark and DFlash2 respectively. The OXE2 census uses the original target GGUFs, excluding draft models and runtime repacks.

## OXE2 found no removable pairs

The [compiler](../../tools/oxe2/main.rs) compiled and reopened each image, hashed every source byte again and verified the complete directory, records, reconstructed gate/up rows, header and file length. Both images contained **only the 4,096-byte superblock**.

| Target | FFN coverage | Expert triplets | Silent / total row pairs | Gate + up bytes | Total FFN bytes | Saved MB | Saved % |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5-15B | Dense 0, 160 routed + 1 shared per layer 1–27 | 4,348 | 0 / 2,233,856 | 5,146,804,224 | 8,290,344,960 | 0.000000 | 0.000000% |
| Qwen4-35B-A3B | 256 routed + 1 shared per layer 0–40 | 10,537 | 0 / 5,394,944 | 12,405,047,296 | 20,016,857,088 | 0.000000 | 0.000000% |

A pair qualifies only when both corresponding rows decode entirely to zero. The denominator counts one visit to every original gate, up and down matrix. Both `pair_saved` and `down_saved` were zero. Decimal MB divide bytes by 1,000,000. This inventory gives no basis for claiming a traffic or throughput gain on either file. The earlier [sparse survey](OXE2-SILENT-ROWS.md) sampled different weights.

**Byte reconstruction passed.** A separate scalar check used the [reference evaluator](../../crates/qwen4exp/src/oxe2_sparse.rs) on every real triplet with one deterministic finite vector, `x[i] = (((37*i + 11) mod 257) - 128) / 128` for 2,048 positions. It asserted an empty record, evaluated both `packed=false` and `packed=true`, and compared the bits of every intermediate and down output. All 11,138,560 MiniCPM5 and 26,974,720 Qwen4 float pairs were finite and equal at **0 ULP**. Both branches used the same raw fallback. This exercises no sparse arithmetic on these files. The separate `strict_10032_states` fixture exercises real skipping on constructed data. Server token parity is measured independently below.

## Adreno X1-85 signed INT8

The [shader](../../tools/gpu-micro/gemm.comp) applies `XOR 0x80808080` to activations and starts the accumulator with a precomputed `−128 × sum(weights)` per row. The installed Vulkan driver reported `packed signed=0 mixed=1 use_mixed=1`. A separate uncached IR3 dump during `--check` showed **`dp4acc.mixed.low`** once in the single-token kernel and four times in the four-token kernel. There were zero `dp2acc` instructions. Calling these DP2ACC rates would misidentify the instructions executed.

| Workload | R × K × T | GPU ms | Wall ms | GMAC/s | INT8 GOPS | FP16 TFLOP/s |
|---|---|---:|---:|---:|---:|---:|
| INT8 register loop | 512 × 2048 × 512 | 3.723 | 3.926 | 288.4 | 576.8 | — |
| INT8, 1 token | 512 × 2048 × 256 | 13.273 | 14.337 | 20.2 | 40.4 | — |
| INT8, 4 tokens | 512 × 2048 × 256 | 4.959 | 6.005 | 54.1 | 108.2 | — |
| INT8, 4 tokens, QKV | 8192 × 2048 × 256 | 228.390 | 229.477 | 18.8 | 37.6 | — |
| FP16 register loop | 512 × 2048 × 512 | 11.276 | 12.301 | 95.2 | — | 0.1904 |
| FP16, 1 token | 512 × 2048 × 256 | 46.000 | 47.210 | 5.8 | — | 0.0116 |
| FP16, 4 tokens | 512 × 2048 × 256 | 14.289 | 15.525 | 18.8 | — | 0.0376 |
| FP16, 4 tokens, QKV | 8192 × 2048 × 256 | 482.354 | 483.373 | 8.9 | — | 0.0178 |
| FP16, 4 tokens, short batch | 8192 × 2048 × 24 | 45.479 | 46.759 | 8.9 | — | 0.0178 |

The [benchmark](../../tools/gpu-micro/gemm_bench.cpp) takes separate medians of five GPU timestamp and submit-to-fence samples after one warmup. Rates count two operations per reported MAC at the tool’s printed precision. Register loops use 1,024 iterations. FP16 GEMMs accumulate in FP32. Timers exclude weight packing. The near-empty dispatch took 149 µs median, 52 µs minimum and 424 µs p90.

The forced signed and mixed checks matched the CPU bit for bit on all 272 outputs including partial words, token tails and 32-bit wrap. The timing harness sampled 64 results per GEMM, all passing. A separate local verification build enumerated every `(token, row)` on all three INT8 shapes, keeping the same SPIR-V, input seed and CPU reference. Both mixed and forced signed paths matched **2,359,296/2,359,296** outputs each. FP16 passed the harness tolerance on its sample. Register loops have no output oracle.

## Shared DMA-BUF and stock FastRPC

The [DMA-BUF test](../../tools/upstream/test_dmabuf_fastrpc_turnip.sh) initially returned 77 at `open heap` with permission denied. The device ACL grants its owner read access. The [probe](../../tools/upstream/test_dmabuf_fastrpc_turnip.c) now opens the allocator read-only and requests a read/write allocation. No host permission changed.

| Origin of 262,144-byte buffer | FastRPC map and unmap | CPU/GPU tile checks | GPU-only control |
|---|---|---:|---:|
| System heap imported into Vulkan | Passed | 2,048/2,048 | Passed |
| Vulkan export | Passed | 2,048/2,048 | Passed |
| Vulkan export, free and reimport | Passed | 2,048/2,048 | Passed |

Each run used eight rounds of 256 tiles with checksums and in-place inversion. The nonsecure CDSP node and Turnip accepted the same allocation with no application staging buffer. CDSP did no arithmetic in this test. A physical zero-copy claim would require kernel bounce tracing and a DSP producer/consumer check.

The [queue wrapper](../../tools/upstream/validate_fastrpc_queue.sh) passed its offline checks. The live `--probe /dev/fastrpc-cdsp` result was

```text
queue ioctl absent (stock ABI)
process fd count restored
```

Exit 77 means there is no experimental persistent queue on this kernel. For the stock timings a dedicated in-process launcher opened a temporary v73 method-1 [echo](../../tools/upstream/fastrpc_queue_echo.h) through the installed FastRPC 1.0.10 loader, verified an admission echo, then called the [validator’s `live(fd, handle)`](../../tools/upstream/validate_fastrpc_queue.c) on that same device file and dynamic handle. It checked descriptor count and closed the handle successfully. The temporary DSP build used Clang 23.1.5 and LLD outside the repository. No firmware or driver was installed.

| Stock 112-byte echo, core 4 | Verified samples | p50 µs | p95 µs | p99 µs |
|---|---:|---:|---:|---:|
| Interrupt | 4,096 | 283.752 | 588.494 | 807.350 |
| Poll | 4,096 | 295.679 | 373.284 | 391.253 |

Each mode warmed 64 times and measured dependent calls including ioctl and copies with `CLOCK_MONOTONIC`. Every return was byte-checked. Polling reduced tail latency here while the median increased. These results describe the temporary echo with no DSP performance vote. They cannot predict HMX operation latency. A preliminary run during compilation is excluded.

## Sharing the cutoff changes the 12-worker result

The [head test](../../tools/tsunami4/plane_survival.py) measured 30 alternating-order GEMV and plane pairs per row. Both selected IDs and both FP32 scores matched exhaustive selection bit for bit on **150/150 pairs**. The shared and local runs also produced identical top-two SHA-256s on each model.

| Q6_K head | Cutoff | GEMV median / p95 ms | Planes median / p95 ms | GEMV / planes | Plane wins | Median low-plane survival | Mean bytes saved |
|---|---|---:|---:|---:|---:|---:|---:|
| Synthetic, 152064 × 1024 | Shared | 1.665 / 2.041 | 1.416 / 1.526 | 1.176× | 30/30 | 2.6758% | 29.6927% |
| MiniCPM5, 130560 × 2048 | Shared | 2.250 / 2.868 | 1.702 / 2.617 | **1.322×** | 29/30 | 1.0198% | 30.0891% |
| MiniCPM5 | Local | 2.217 / 2.454 | 2.425 / 2.800 | 0.914× | 7/30 | 23.0844% | 22.7369% |
| Qwen4, 248320 × 2048 | Shared | 5.011 / 5.270 | 3.656 / 3.978 | **1.371×** | 30/30 | 0.1665% | 30.4208% |
| Qwen4 | Local | 4.927 / 6.228 | 5.216 / 6.053 | 0.945× | 5/30 | 28.3284% | 21.3987% |

Sharing the runner-up score let workers reject far more rows before reading the low plane. The local control ran after the shared run using the same inputs. Ratios divide unrounded medians within each run. Bytes count requested weight data and exclude prefetch and cache effects.

The [capture tool](../../crates/triple/src/strict.rs) prefills the first 256 tokens of `crates/server/src/service.rs` and records 31 successive normalized CPU hidden vectors from greedy steps. The first 30 were replayed against `output.weight` at byte 5,150,240 for MiniCPM5 and 21,952,266,336 in Qwen4 shard one. Capture used cores 0–9. Timed replay used 12 workers, including worker startup. GEMV writes all logits and planes include the top-two merge. Packing, activation quantization and a separate all-row bounds audit sit outside the timers. Speculative verification can process several lanes together, so these ratios apply only to single-vector selection.

## Wave 4 on one Oryon core

All three harnesses ran natively on core 4. Off selects the reference build, on selects assembly. Ratios divide off time by on time, so values below 1 indicate slower assembly. The byte comparisons cover **69,676,028 bytes** in aggregate.

| Test | Identical bytes | Faster timings | Method |
|---|---:|---:|---|
| [4A fused](../../crates/kernels-sys/tests/asm_wave4_fused.sh) | 6,040,576 | 9/11 | Off then on, 500 calls per timed case |
| [4B decode, verify and attention](../../crates/kernels-sys/tests/asm_wave4_oryon.sh) | 7,626,960 | 62/123 | Off/on/on/off, 30 repetitions per run, median per mode |
| [4C KV and quantization](../../crates/kernels-sys/tests/asm_wave4_kv_quant.sh) | 56,008,492 | 41/44 | Five alternating pairs, median per mode |

The 4A audit originally counted all Wave 4 symbols in a shared object and stopped at 15 instead of 10. The updated test requires the ten fused symbols by name. All stack checks and the 4B loop audit passed. Counts include separate sub-timers, so they do not represent a weighted workload.

| Selected cases | Off | On | Speedup |
|---|---:|---:|---:|
| 4A residual + RMS4, 4096, ns | 20,782.4 | 7,621.1 | 2.727× |
| 4A verify RMS, 4 × 4096, ns | 19,734.3 | 7,813.8 | 2.526× |
| 4A gate4, 4096, ns | 10,857.0 | 12,207.4 | 0.889× |
| 4A gate, 4096, ns | 2,725.3 | 3,045.8 | 0.895× |
| 4A router 256/8, ns | 752.0 | 418.3 | 1.798× |
| 4B Q4_K, M=1, µs | 348.750 | 316.777 | 1.101× |
| 4B Q6_K, M=1, µs | 583.898 | 526.449 | 1.109× |
| 4B Q8_0, M=1, µs | 287.474 | 419.266 | 0.686× |
| 4B IQ4_XS, M=1, µs | 527.617 | 517.599 | 1.019× |
| 4B F16 GQA4 QK, D256, µs per 1,024 rows | 213.269 | 53.412 | 3.993× |
| 4B Q8_0 GQA4 QK, D256, µs per 1,024 rows | 121.115 | 42.530 | 2.848× |
| 4C Q8_K, ns | 3,167.5 | 2,902.3 | 1.091× |
| 4C Q8_0, ns | 5,130.5 | 2,289.3 | 2.241× |
| 4C Q4_0, ns | 39,086.8 | 6,574.4 | 5.945× |
| 4C scaled maximum, ns | 154,032.5 | 9,642.5 | 15.974× |
| 4C residual CDF, ns | 104,313.3 | 105,032.1 | 0.993× |

The 4B 8,192 × 2,048 GEMVs improved at all 16 lane counts for Q4_K and Q6_K. The median ratios across lane counts were 1.135× and 1.208×. Q8_0 slowed at 15/16 lane counts, with median ratio 0.921×. The 4C regressions were residual CDF and the isolated Q8 softmax/PV steps at two and four groups, D128, M=1. The full attention timings improved for those shapes. The [timing transcript](X-ELITE-SINGULARITY-WAVE4.txt) preserves every case.

## Paired release servers

The [HTTP harness](../../tools/lab/wave3_http.py) ran one fresh server at a time on loopback port 18372. The installed service stayed on 8090. Assembly was set at build and run time. The off build includes the C++ head. Both use plane `auto`. The startup variable checker warned about `OXE_ASM_KERNELS` and `OXE_PLANE_HEAD`. Symbol inspection found `oxe_plane_scan`, `oxe_w4_gate4`, `oxe_w4_decode8`, `oxe_w4_iq4xs` and `oxe_w4_q8k` only in the on binary. The harness verified the expected plane mapping and response mode after every request. This comparison changes multiple waves together.

The main comparison requested device prefill, 8,192 context, 2,048 ubatch, draft depth 7, one sequence, no idle reprefill and no expert prewarm. The engine chose its normal CPU pools. A 16-token setup request preceded timing. Greedy completions ignored EOS. The unsuffixed alias selected strict. Both `:fast` and `:turbo` allow different decode decisions. Prefill stays strict. Each pair used the same prompt order and lengths. MiniCPM5 prepared 58 NPU linears with 49 hot slots per layer. Qwen4 prepared 331 with a 12-slot hot tier, the R4 sidecar and the BF16 draft loaded as Q4_K. Short prompts can stay on the CPU. Strict ran again in reverse build order with fresh processes.

- Prose and fresh Python code requested 129 outputs, as did the edit immediately following the code. Only that edit reused prompt state in RAM. MiniCPM5 evaluated 23 and 306 tokens for prose and fresh code, then reused 304 and evaluated 2. Qwen4 evaluated 24 and 356, then reused 356 and evaluated 15. Long Rust source excerpts requested 65 outputs each, with prompt reuse disabled.
- Prefill counts newly evaluated input tokens per second. Decode divides generated tokens by the server’s prediction seconds. HTTP divides them by the full client wall time including prefill. Extra ms subtracts server prompt and prediction time from wall time measured after JSON encoding through reading the response. It includes client, request handling, queueing and transport overhead.
- Each SHA-256 covers the complete ordered output IDs encoded as little-endian unsigned 32-bit integers. Matching hashes establish token parity on these prompts. They do not test every logit, sampled generation or general quality.
- Linux `VmHWM` covers the loaded process through its last idle sample, including startup and all requests. It excludes separate device allocations. Idle CPU uses user plus system process ticks over five seconds after one second settling, at 100 Hz. The regular service has a separate measurement.

### Strict token audit

| Device-prefill policy | First off/on pair | Reverse-order repeat | On vs its first run | Off vs its first run |
|---|---:|---:|---:|---:|
| MiniCPM5-15B | 5/5 | 5/5 | 5/5 | 5/5 |
| Qwen4-35B-A3B | **3/4** | 4/4 | 4/4 | **3/4** |

The only failing comparison involved the same Qwen4 5,504-token request. All four runs returned 65 IDs. The first off run produced `47cd367b79d4931b679ba16ad9eb26375a2a191d6e50ff9f7def9344922c0919`. The other three produced `26601e6e6c5acf38d2e9e52d598e2e81be6861a9f653b12d1175e75af569963d`.

The first off run admitted 224/256 experts per layer. The other strict runs admitted 237–241. The [server](../../crates/server/src/qwen4_engine.rs) changes shared-expert scheduling below 230. This is a confounder. The same off binary produced both hashes, and these measurements cannot identify the first differing operation. Keep device strict parity open until a replay at fixed placement compares logits at the first divergent step.

For MiniCPM5 the five strict requests together took **18.874 / 17.927 s** off/on and **19.117 / 18.705 s** on the repeat, summing client times for 517 outputs. For Qwen4 the matching repeat took **44.385 / 50.063 s** for 452 outputs. The faster isolated head did not guarantee faster serving. Storage misses, placement, speculative acceptance and clock changes remain in these measurements. These are preview observations, unsuitable for release charts.


As a control, both Qwen4 builds ran again with `--cpu`, disabling device prefill, Vulkan attention and verification, and NPU drafting. Each fit all 256 experts per layer. **All four strict SHA-256s agreed between CPU builds.** The 5,504-token hash was `4cbe0258bdac045fc392646704e3f34f34335f7596977268f68d56e446c16d49`, different from both device results. The shorter three matched across paths.

For both models, every relaxed run matched the strict fresh-code and warm-edit outputs. Every relaxed prose output differed from strict. The timings below measure those specific generations.

### Primary pairs

Every pair reads **assembly off / on**. Throughput is in tok/s. The last column compares complete token hashes within a mode. A difference in a relaxed mode means the two configurations generated different workloads.

#### MiniCPM5-15B

| Mode | Prompt | Prefill | Decode | HTTP | Extra ms | Same hash |
|---|---|---:|---:|---:|---:|---|
| Strict | Prose | 238.21 / 242.41 | 48.13 / 52.53 | 46.44 / 50.55 | 0.981 / 1.006 | Yes |
| Strict | Fresh code | 623.60 / 623.20 | 72.39 / 77.12 | 56.74 / 59.59 | 0.872 / 1.090 | Yes |
| Strict | Warm edit | 70.97 / 72.85 | 63.31 / 72.70 | 62.42 / 71.55 | 0.910 / 1.118 | Yes |
| Strict | 2112 | 728.37 / 810.14 | 51.57 / 54.36 | 15.62 / 17.09 | 1.244 / 1.153 | Yes |
| Strict | 4160 | 688.82 / 671.78 | 41.84 / 46.11 | 8.56 / 8.55 | 1.487 / 1.302 | Yes |
| `:fast` | Prose | 244.44 / 156.09 | 54.92 / 58.57 | 52.78 / 54.86 | 1.077 / 1.218 | **No** |
| `:fast` | Fresh code | 623.42 / 622.75 | 52.81 / 55.31 | 43.96 / 45.67 | 0.951 / 1.009 | Yes |
| `:fast` | Warm edit | 72.47 / 72.68 | 42.63 / 47.78 | 42.24 / 47.28 | 0.916 / 1.153 | Yes |
| `:fast` | 2112 | 779.32 / 758.63 | 57.30 / 58.30 | 16.90 / 16.67 | 1.107 / 1.359 | Yes |
| `:fast` | 4160 | 654.24 / 692.85 | 26.32 / 20.10 | 7.36 / 7.04 | 1.318 / 1.325 | **No** |
| `:turbo` | Prose | 244.33 / 162.20 | 65.89 / 66.68 | 62.84 / 62.10 | 0.829 / 0.926 | **No** |
| `:turbo` | Fresh code | 641.37 / 649.64 | 56.23 / 70.76 | 46.53 / 56.21 | 1.065 / 1.013 | Yes |
| `:turbo` | Warm edit | 38.45 / 71.06 | 51.39 / 43.83 | 50.33 / 43.40 | 0.907 / 1.166 | Yes |
| `:turbo` | 2112 | 801.22 / 747.24 | 35.49 / 55.26 | 14.55 / 16.23 | 1.050 / 1.272 | Yes |
| `:turbo` | 4160 | 438.67 / 680.39 | 21.83 / 20.68 | 5.22 / 7.02 | 1.375 / 1.390 | Yes |

#### Qwen4-35B-A3B

| Mode | Prompt | Prefill | Decode | HTTP | Extra ms | Same hash |
|---|---|---:|---:|---:|---:|---|
| Strict | Prose | 15.99 / 17.02 | 7.82 / 15.95 | 7.17 / 13.58 | 0.856 / 0.762 | Yes |
| Strict | Fresh code | 85.29 / 99.67 | 21.09 / 20.19 | 12.54 / 12.95 | 0.956 / 0.749 | Yes |
| Strict | Warm edit | 21.54 / 20.54 | 44.36 / 50.39 | 35.78 / 39.20 | 1.076 / 0.911 | Yes |
| Strict | 5504 | 263.06 / 268.44 | 16.93 / 21.13 | 2.62 / 2.76 | 1.600 / 2.693 | **No** |
| `:fast` | Prose | 16.66 / 15.25 | 12.94 / 13.99 | 11.31 / 11.95 | 0.791 / 0.789 | **No** |
| `:fast` | Fresh code | 105.15 / 94.50 | 24.88 / 26.51 | 15.05 / 14.94 | 0.891 / 0.876 | Yes |
| `:fast` | Warm edit | 37.97 / 26.72 | 40.61 / 37.84 | 36.11 / 32.48 | 0.833 / 0.819 | Yes |
| `:fast` | 5504 | 263.47 / 272.65 | 20.58 / 24.67 | 2.70 / 2.85 | 1.756 / 2.596 | **No** |
| `:turbo` | Prose | 16.57 / 15.99 | 12.03 / 13.14 | 10.59 / 11.39 | 0.686 / 0.851 | **No** |
| `:turbo` | Fresh code | 105.09 / 102.05 | 28.32 / 28.42 | 16.24 / 16.07 | 0.744 / 0.721 | Yes |
| `:turbo` | Warm edit | 45.78 / 27.77 | 37.56 / 43.71 | 34.28 / 36.94 | 0.857 / 0.825 | Yes |
| `:turbo` | 5504 | 287.08 / 285.59 | 27.71 / 25.78 | 3.02 / 2.98 | 1.560 / 1.833 | **No** |

### Process memory and idle CPU

Each entry again reads off / on. Peak is process RSS in GiB. The [CSV](X-ELITE-SINGULARITY-HTTP.csv) includes exact KiB, idle ticks and measurement intervals. Placement gives the MiniCPM5 staging window or Qwen4 minimum resident experts per layer out of 256.

| Model | Series | Placement | Peak VmHWM GiB | Median extra ms | Idle CPU |
|---|---|---:|---:|---:|---:|
| MiniCPM5-15B | Strict | 1×128 / 1×128 | 11.8160 / 11.8521 | 0.981 / 1.118 | 0.000% / 0.000% |
| MiniCPM5-15B | `:fast` | 1×128 / 1×128 | 11.8694 / 11.8727 | 1.077 / 1.218 | 0.000% / 0.000% |
| MiniCPM5-15B | `:turbo` | 1×128 / 1×128 | 11.8662 / 11.8775 | 1.050 / 1.166 | 0.000% / 0.000% |
| MiniCPM5-15B | Strict repeat | 1×128 / 1×128 | 11.8138 / 11.8148 | 0.957 / 1.050 | 0.000% / 0.000% |
| Qwen4-35B-A3B | Strict | 224 / 237 | 19.7105 / 20.1105 | 1.016 / 0.837 | 0.200% / 0.200% |
| Qwen4-35B-A3B | `:fast` | 240 / 240 | 20.7443 / 20.4111 | 0.862 / 0.847 | 0.200% / 0.400% |
| Qwen4-35B-A3B | `:turbo` | 239 / 241 | 20.8568 / 20.8478 | 0.801 / 0.838 | 0.400% / 0.400% |
| Qwen4-35B-A3B | Strict repeat | 241 / 240 | 20.9812 / 20.9109 | 0.845 / 0.896 | 0.400% / 0.200% |
| Qwen4-35B-A3B | CPU strict | 256 / 256 | 23.2773 / 23.2921 | 0.921 / 0.791 | 0.200% / 0.400% |

## Service and checks

The original `oxe.service` stayed active under the same PID with zero restarts and `MemorySwapMax=0`. Before and after the idle interval, `GET /health` returned `status=ok`, two models configured, none loaded and the inference worker stopped. Over 10.001597488 s the service process accrued zero ticks and its cgroup accrued zero µs of CPU time, both **0.000% CPU**. USB PD was still online with the battery charging at 54%.

The loaded benchmark instances were separate. MiniCPM5 accrued zero ticks. Qwen4 accrued one or two per five seconds. The harness sent SIGTERM and waited for shutdown. All 16 device runs logged FastRPC release and the CDSP node had no open users after testing. No FastRPC process received SIGKILL.

Both environment documentation tests, all five OXE2 tests, three signed-dot tests and six SPIR-V validations passed.

## Reproducing the measurements

Use this report checkout with the production ggml archive, Vulkan headers and loader, glslang, SPIR-V Tools, the installed FastRPC ABI, a compatible private v73 setup and immutable local model files. This run used temporary Vulkan 1.4.363 headers via `CPATH`. Keep the device on external power and the regular service unloaded. Use a disk-backed directory for the output. The standalone capture lockfile here includes the OXE2 and SHA-2 dependencies required by the base revision.

```bash
set -euo pipefail
d=$(mktemp -d "$HOME/x1e.XXXXXXXX")
scope=(systemd-run --user --scope -p MemorySwapMax=0 --expand-environment=no)
root=/var/lib/local-ai-models
a="$root/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
b=("$root"/Qwen4-35B-A3B-UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-0000{1,2}-of-00002.gguf)
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export OXN_ATTENDED=1 DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/freedreno_icd.json

"${scope[@]}" python3 -I tools/oxe2/scan_and_compile.py "$a" -o "$d/a.oxe2"
"${scope[@]}" python3 -I tools/oxe2/scan_and_compile.py "${b[@]}" -o "$d/b.oxe2"
"${scope[@]}" python3 -I tools/upstream/test_signed_dot.py
for n in {0..5}; do
    glslangValidator -V --target-env vulkan1.3 -DMODE="$n" tools/gpu-micro/gemm.comp -o "$d/gemm-$n.spv"
    spirv-val --target-env vulkan1.3 "$d/gemm-$n.spv"
done
c++ -std=c++17 -O2 tools/gpu-micro/gemm_bench.cpp -lvulkan -o "$d/gemm_bench"
"${scope[@]}" env MESA_LOG_LEVEL=info IR3_SHADER_DEBUG=cs,disasm,nocache "$d/gemm_bench" "$d" --check 2>"$d/ir3.log"
"${scope[@]}" "$d/gemm_bench" "$d" --check
"${scope[@]}" "$d/gemm_bench" "$d"
for option in '' --export --roundtrip; do
    "${scope[@]}" tools/upstream/test_dmabuf_fastrpc_turnip.sh ${option:+"$option"}
    "${scope[@]}" tools/upstream/test_dmabuf_fastrpc_turnip.sh --gpu-only ${option:+"$option"}
done
"${scope[@]}" tools/upstream/validate_fastrpc_queue.sh --offline
"${scope[@]}" tools/upstream/validate_fastrpc_queue.sh --probe /dev/fastrpc-cdsp || test "$?" = 77

tests=crates/kernels-sys/tests
"${scope[@]}" taskset -c 4 "$tests/asm_wave4_fused.sh" 500
"${scope[@]}" env CPU=4 REPS=30 OUT="$d/oryon" "$tests/asm_wave4_oryon.sh" native
"${scope[@]}" "$tests/asm_wave4_kv_quant.sh" 4
replay=("${scope[@]}" python3 tools/tsunami4/plane_survival.py --bench --workers 12 --count 30)
"${replay[@]}" --csv "$d/synthetic.csv"
cargo build --locked --release --manifest-path crates/triple/Cargo.toml --features x-elite
(
    export OXE_TRIPLE_SILICON=1 OXE_VK_ATTN=0 OXE_VK_VERIFY=0 OXE_VK_ZEROCOPY=0 OXE_VK_QSA=0 OXE_PREWARM=0
    capture=("${scope[@]}" taskset -c 0-9 crates/triple/target/release/triple)
    "${capture[@]}" head-mini "$a" "$d/a"
    "${capture[@]}" head-qwen "${b[0]}" "$d/b"
    for flag in '' --local; do
        "${replay[@]}" --width 2048 --model "$a" --offset 5150240 --rows 130560 --hidden "$d/a/hidden.f32" ${flag:+"$flag"}
        "${replay[@]}" --width 2048 --model "${b[0]}" --offset 21952266336 --rows 248320 --hidden "$d/b/hidden.f32" ${flag:+"$flag"}
    done
)
for asm in off on; do
    OXE_ASM_KERNELS=$asm cargo build --release --locked -p server --bin oxe-server --features flash-npu-device
    cp target/release/oxe-server "$d/server-$asm"
done
for model in mini qwen; do
    run_server() {
        "${scope[@]}" python3 tools/lab/wave3_http.py "$model" "$d/server-$1" "$d/$3" --asm "$1" --mode "$2" \
            >"$d/$model-$1-$2-$3.jsonl"
    }
    run_server off strict http
    run_server on strict http
    run_server on fast http
    run_server off fast http
    run_server off turbo http
    run_server on turbo http
    run_server on strict repeat
    run_server off strict repeat
done
for asm in off on; do
    "${scope[@]}" python3 tools/lab/wave3_http.py qwen "$d/server-$asm" "$d/cpu" --asm "$asm" --cpu \
        >"$d/qwen-$asm-strict-cpu.jsonl"
done
```

The model offsets apply only to the fingerprinted files. For a split model OXE2 hashes each shard’s little-endian u64 length before its contents. The stock probe alone reports capability. Reproducing the 112-byte timings additionally requires an admitted echo service and a dedicated [live launcher](../upstream/LINUX-FASTRPC-QUEUE.md#live-echo-test). No DSP binary is distributed here.
