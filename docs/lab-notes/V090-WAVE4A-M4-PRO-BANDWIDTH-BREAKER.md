# Wave 4A · Qwen4 Metal bandwidth on M4 Pro

16 December 2026 · [Measurements and output hashes](V090-WAVE4A-M4-PRO-BANDWIDTH-BREAKER.json) · [Step implementation](https://github.com/oxstack/oxe/commit/08089e5b675b7f3560336f84511d9d4dfba79fe8) · [Wave 3A](V090-WAVE3A-M4-PRO-METAL-CEILING.md)

**Keep the Metal step opt-in at all widths.** At T=1 the shared interval shrank by 3.94 ms, but the command buffer saved just 1.20 ms. The new shared kernel eliminates intermediate writes and dispatches. The profiler includes waits and overlap, so that earlier 5.34 ms interval overstated the opportunity. Neither decode workload clears the promotion gate.

## Delivered tokens per second

Apple M4 Pro, **16 GPU cores** reported by macOS 27.2.1, 48 GiB, Qwen4-35B-A3B-UD-Q4_K_S, fully resident R4 experts, Q8 K/V, strict greedy. The matched default uses this build with the step flag unset. The final column records the [historical promotion thresholds](V090-M4-PRO-METAL-RESIDENT-DECODE.json).

| Workload | Wave 2A | Wave 3A | Wave 4A | Matched default | Gate |
|---|---:|---:|---:|---:|---:|
| Prose, 44 → 128 | 31.39 | 41.76 | 41.50 | 68.11 | 68.23 |
| Warm edit, 985 cached → 192 | 38.78 | 82.95 | 80.77 | 162.27 | 158.79 |
| Warm whole-prompt prefill, 4096 → 1 | 673.71 | 673.82 | 688.39 | 686.22 | 683.44 |

The release Flash server used Rust 1.100.1, eight decode and eight batch threads, context 18,432, ubatch 2048, native MTP depth three and SAM. Each policy ran three fresh processes with isolated caches, in order of 4K, 16K, prose, code, edit, warm edit and seeded sampling. Only warm edit reused a prompt. The matched default is a throughput control. Greedy parity uses plain decoding on the same Metal backend. The separate warm prefill series disabled reuse and discarded the first of four requests. Prefill code did not change. These are medians. The initial warm prefill series overlapped other host work and measured 656.84 tok/s. The table uses a separate uninterrupted repeat. Both series are recorded. Historical columns come from the earlier builds.

The measurements pin the build based on [e8f4ffa](https://github.com/oxstack/oxe/commit/e8f4ffa850c9a6a7050642ced9aadb63abb68cca). During testing Wave 3A was rebased to include #243, #244 and #246. [The integration commit](https://github.com/oxstack/oxe/commit/78b3015ea5b8c6dab388c1b928597efd8d17b913) retains identical step sources, but changes upstream host behavior. The speculative runs ranged from 40.50 to 41.60 tok/s on prose and 79.49 to 85.14 on warm edit. Wave 3A's warm-edit median falls inside that range.

## GPU profile

| Interval (ms) | T1 · 2A | 3A | 4A | T4 · 2A | 3A | 4A | T8 · 2A | 3A | 4A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU command buffer | 33.813 | 28.756 | 27.554 | 65.731 | 39.430 | 38.228 | 105.899 | 64.799 | 64.364 |
| Host wall including GPU | 35.707 | 30.905 | 29.476 | 74.332 | 48.547 | 47.001 | 115.080 | 73.700 | 73.142 |
| Wall less GPU | 1.896 | 2.064 | 1.941 | 8.611 | 9.102 | 8.824 | 9.022 | 9.061 | 8.808 |
| Host IQ4_NL gather | 0.037 | 0.042 | 0.038 | 0.048 | 0.043 | 0.047 | 0.070 | 0.072 | 0.069 |
| Dense projections | 10.347 | 10.074 | 9.851 | 26.162 | 10.686 | 10.468 | 43.556 | 19.811 | 19.852 |
| Hyperconnections | 7.666 | 6.693 | 6.272 | 10.403 | 9.481 | 8.876 | 13.834 | 13.180 | 12.819 |
| PLE GPU | 0.213 | 0.242 | 0.221 | 0.302 | 0.279 | 0.276 | 0.513 | 0.493 | 0.500 |
| GDN | 1.234 | 1.032 | 0.993 | 1.119 | 0.963 | 0.947 | 1.272 | 1.227 | 1.208 |
| QSA | 1.543 | 1.550 | 1.534 | 1.571 | 1.504 | 1.499 | 1.604 | 1.620 | 1.606 |
| Router and compaction | 1.451 | 0.981 | 1.432 | 1.537 | 0.941 | 1.227 | 1.672 | 1.175 | 2.328 |
| Routed gate/up | 7.725 | 5.463 | 4.758 | 16.215 | 9.746 | 9.348 | 25.820 | 17.883 | 17.017 |
| Routed down and combine | 3.263 | 3.257 | 3.251 | 10.320 | 5.635 | 5.431 | 17.799 | 9.865 | 9.612 |
| Shared expert | 7.863 | 5.342 | 1.398 | 10.421 | 9.710 | 5.305 | 12.696 | 17.069 | 12.249 |
| Q6_K head | 2.961 | 2.318 | 2.282 | 5.379 | 3.167 | 3.139 | 11.867 | 4.982 | 4.982 |
| Argmax | 0.279 | 0.290 | 0.289 | 0.232 | 0.270 | 0.253 | 0.231 | 0.246 | 0.224 |

Wave 2A and 3A are historical. Wave 4A used the same fixed IDs 42–195 and continuation 196–220. A local driver linked the step to the release test object and repeated the first verification on restored state six times. T4 and T8 discard the first call and share a gather observation. T1 uses 24 successive calls after the initial token. Compilation overlapped the diagnostic run. Independent requests used the normal release server with profiling disabled.

GPU totals use command-buffer timestamps. The diagnostic path samples serial compute encoder boundaries, changing scheduling and including waits. Intervals overlap and cannot be added. Host wall includes queueing, encoding, state import and completion. Gather precedes it. The router interval grew at every width and T8 dense time was essentially flat. One call can accept fewer tokens than its width.

### Effective weight bandwidth

| Stage | T1 MB | T1 GB/s | T4 MB | T4 GB/s | T8 MB | T8 GB/s |
|---|---:|---:|---:|---:|---:|---:|
| Dense projections | 1359.22 | 138.0 | 1359.22 | 129.8 | 1359.22 | 68.5 |
| Hyperconnections | 363.76 | 58.0 | 363.76 | 41.0 | 363.76 | 28.4 |
| PLE GPU | 41.94 | 189.6 | 41.94 | 151.9 | 41.94 | 83.9 |
| Router and compaction | 83.89 | 58.6 | 83.89 | 68.3 | 83.89 | 36.0 |
| Shared expert | 134.02 | 95.9 | 134.02 | 25.3 | 134.02 | 10.9 |
| Routed gate/up | 375.39 | 78.9 | 639.89 | 68.4 | 1092.55 | 64.2 |
| Routed down and combine | 230.69 | 71.0 | 393.61 | 72.5 | 671.88 | 69.9 |
| Q6_K head | 417.18 | 182.8 | 417.18 | 132.9 | 417.18 | 83.7 |

Decimal MB and GB/s. Each rate divides logical packed bytes by the corresponding median interval. These workload rates do not measure physical DRAM traffic. A separate fixed-input pass recorded per-layer tile counts. The 40 layers visited 320, 546 and 676 active expert tiles at T1, T4 and T8. Each batch of up to four routes reads another fragment, counted using the layer's actual gate size and 720,896-byte down matrix. Dense counts QKV, Z and output or Q, K, V and output. Hyperconnections include inject. Shared includes its scale vector. PLE counts key and value. Router counts score weights. GDN, QSA, argmax, host and totals mix cache, state, activations and synchronization, so a weight-only bandwidth for those intervals would be misleading.

## Isolated measurements

Each pair compares a 2048 → 8192 projection in GB/s. The step column uses the production Q8_0 kernel and single-output lab probes for the other formats. Q4_K, Q5_K and Q6_K use resident unpacking. Q4_0 and IQ4_NL use comparison-only GGUF readers. The live routed lookup pack uses a different layout. ggml uses [llama.cpp a4b2f3b](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea).

| Format | T1 step | ggml | T4 step | ggml | T8 step | ggml |
|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | 228.8 | 206.3 | 186.8 | 217.5 | 105.6 | 216.3 |
| Q4_K | 59.8 | 213.4 | 33.5 | 122.4 | 20.6 | 120.6 |
| Q5_K | 62.5 | 156.3 | 37.3 | 130.7 | 23.7 | 129.5 |
| Q6_K | 110.2 | 205.0 | 55.4 | 157.7 | 32.2 | 151.3 |
| IQ4_NL | 83.2 | 204.2 | 39.2 | 134.8 | 22.4 | 131.9 |
| Q4_0 | 94.5 | 228.2 | 41.6 | 152.6 | 23.2 | 151.0 |

| Other Metal probes, GB/s | T1 | T4 | T8 |
|---|---:|---:|---:|
| Q8_0, 512 outputs | 110.7 | 55.3 | 42.3 |
| Q8_0, 512 outputs, split K | 114.2 | 51.1 | 34.8 |
| Q8_0, 8192 outputs, half matrix | 117.1 | 115.8 | 115.6 |
| Q8_0, 8192 outputs, integer activations | 155.4 | 44.5 | 22.8 |
| Shared gate/up and activation | 123.5 | 89.1 | 70.6 |
| Q4_K routed gate/up | 90.3 | 63.8 | 32.7 |
| R4 lookup routed gate/up | 109.8 | 65.0 | 35.9 |
| Q5_K routed down | 90.1 | 61.9 | 32.7 |
| Q6_K full vocabulary | 184.0 | 132.6 | 83.5 |

Synthetic resident weights use repeated byte 0x21. Each measurement streams distinct matrices across roughly 400 MB, discards two warmups and takes the median of seven. The step timer measures GPU command execution. The ggml timer includes synchronized graph submission. These are different timing scopes and the values test throughput only. Routed probes give each of eight experts all rows, counting the matrix once even when the second group of four rereads it. The T1 down probe uses the standalone kernel while production fuses the combine.

The 75% target is 204.75 GB/s using 273 GB/s. The large Q8_0 projection can clear it at T1, but narrow projections and routed work fall short. A four-way split of K changes reduction order. The 8×8 matrix experiment uses half activations and a 16-row tile. The integer variant packs symmetric 32-element activation blocks on the fly, omitting the Q8_1 sum because Q8_0 weights have no bias. The integer kernel lost at all widths. At T8 the small matrix kernel beat the FP32 dot path by about 9% in effective bandwidth. These variants change target arithmetic and were excluded from production and from the model KL claim.

## Scheduling and shared expert

The checked shared matrices are Q8_0. Wave 3A dispatched only 128 SIMD groups per gate or up at T1. Wave 4A runs 512 groups, shares one activation load across the pair and writes only the activated product. Narrow Q8 K/V and hyperconnection projections also get one group per output. Experts with one route skip the four-route loop.

The normal path already had one encoder. With the experimental step enabled, it now uses one concurrent encoder and places barriers before dependent work. Independent Q/K/V writes, router score and reset, routed and shared gate/up, and the two wide down projections can overlap. The router still has to produce the indirect grids. One barrier before combine alone would let consumers race their inputs. No new production scratch or host waits were added.

## Greedy Q6_K screen

| T | Refined rows | Fraction | Screen + refine ms | Reachable prefix | With pruning ms | Full head ms |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 33 / 248,320 | 0.013% | 4.383 | 1 | 4.384 | 2.267 |
| 4 | 582 / 993,280 | 0.059% | 17.045 | 1 | 17.089 | 3.147 |
| 8 | 750 / 1,986,560 | 0.038% | 33.992 | 1 | 33.653 | 4.994 |

The lab probe consumes the first eight-row verification's actual head inputs. It masks the low two bits in place, bounds each signed product using both half-rounded endpoints, pads for FP32 accumulation, and chooses a candidate using interval midpoints. The candidate is recomputed exactly, giving a lower bound on the true maximum. Every row whose upper endpoint reaches that score survives. The probe drops a suffix only when the candidate's exact score strictly beats the draft's exact score. This ruled out the first draft edge at widths four and eight. The initial experiment using just the largest lower endpoint retained 5.23% of the T8 vocabulary and took 34.26 ms. All tested dense logits lay inside their intervals, every refined value matched, and retained rows produced identical winners. The prefix experiment uses the fixed synthetic continuation, so it cannot predict SAM acceptance. Timings exclude final winner extraction on both sides. The full-head timing comes from the synthetic bandwidth probe. The live head interval is in the GPU profile above.

R8 interleaves bits 2–3 with the low bits. This screen still reads both streams and costs more than a full scan. It also leaves skipped logits unavailable to sampling and replay. Keep the full Q6_K head in the server. No separate high-plane allocation or cache format was introduced.

## Host costs and acceptance

The separately profiled prose, edit and warm-edit sequence logged 80 native draft calls with median 1.603 ms. This timer excludes catch-up and checkpoints. Warm edit accepted 179 of 189 drafts across 12 target calls, reaching width 25. That suffix accounted for 2057.6 ms of GPU execution and 1.05 ms of embedding gather with 0 neural draft observations. The suffix comes from generated tokens minus the first and accepted drafts, cross-checked against the draft count.

Native blk.40 remains on the host. The linear path already reached 25 rows with SAM. Its snapshot does not measure the counterfactual benefit of siblings. Full tree verification would also require parent-aware GDN, convolution, PLE and commit/rewind state. Adding an attention mask alone would mix sibling histories.

## Strict checks and resources

Plain and speculative Metal matched token-ID and UTF-8 SHA-256 on **18/18** greedy requests and **3/3** cold replays. Sampling was excluded. The live checkpoint test covered widths 1–25, comparing every finite logit at widths 2–25 to sequential decoding and comparing recurrent bytes and next logits after rewind to direct partial commit. Both production and diagnostic runs passed. The integrated branch also passed the live width 1–25 check after the upstream merge. Model-free tests compared ten fused widths byte-for-byte with the prior gate/up and activation kernels, plus 25 recurrence widths, seven QSA contexts and three shrinking indirect grids.

| Reference | Top-1 | Mean KL, nats | Max absolute error |
|---|---:|---:|---:|
| Independent FP32 | 63/64 | 0.00309866 | 4.345611 |
| llama.cpp Metal | 64/64 | 0.00199689 | 3.364222 |

All 46 targeted Qwen4 server tests passed on the integrated branch. Pinned Clippy, formatting, both environment documentation tests and the source tree scan passed.

The [teacher-forced check](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md) uses the same 5548-token prompt, one prefill row and 63 incremental rows, all 248,320 logits finite per row. KL is reference to step.

Speculative process peak RSS in GiB was 19.28, 18.37, 18.35. Idle CPU was 0.00, 0.00, 0.00 percent over three seconds after settling for two. Across the last ten of 14 identical uncached 44 → 12 requests, RSS changed by +2.50 MiB and Mach ports stayed at 134. The Wave 3A median was 16.83 GiB and Wave 4A measured 18.37 GiB. This run had a higher process peak despite unchanged step buffer sizes. Process RSS excludes parts of unified GPU memory.

## Reproduction

Use the production ggml build and a fully resident model. Set `OXE_METAL=auto OXE_METAL_QWEN_STEP=1` before startup. Set `OXE_METAL_STEP_PROFILE=1` only for diagnostics. Leave the window flag unset.

```sh
bash crates/qwen4exp/tests/metal_step.sh
OXE_METAL=auto OXE_METAL_QWEN_STEP=1 OMP_NUM_THREADS=8 KMP_BLOCKTIME=0 \
cargo +1.100.1 test --locked --release -p server --lib --features flash \
  native_metal_window_rejection_replays_full_logits -- --ignored --nocapture

# STEP_OUT contains step_source.h from this release Flash build.
for name in qwen_step qwen_screen
do
    clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal \
      -iquote "$STEP_OUT" "tools/lab/macos/$name.mm" -o "$TMPDIR/$name"
done
"$TMPDIR/qwen_step"
clang++ -O3 -std=c++17 -I"$LLAMA/ggml/include" tools/lab/macos/qwen_ggml.cpp \
  -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lggml-metal -lggml-base -lggml -o "$TMPDIR/qwen_ggml"
"$TMPDIR/qwen_ggml"
```

Set `OXE_MODEL_QWEN4` to shard one for the live test. For the optional screen probe, pass a private local binary fixture to `qwen_screen`. In a diagnostic build capture the first eight-row call after completion, concatenating 417,177,600 bytes from `in.head->data`, 8 × 2048 FP32 elements from `mixed.contents` and 8 × 248,320 FP32 elements from `logits.contents`. The fixture contains model weights. It was removed after measurement.
