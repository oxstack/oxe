# Nano spectral W1 on Snapdragon X Elite

Keep SLRU, route prefetch and spectral W1 opt-in. On this Nano-95B checkpoint, rank 8 captured at most **2.503%** of latent-down energy. No layer cleared the **58%** threshold. The normal `:fast` runs used dense W1. A speedup on the synthetic low-rank fixture does not establish a model speedup.

Measurements used the original #678 stack at `9f5fb441` and main at `912940c3`. After #678 landed at `d8693e46`, W5 was rebased. The W5 implementation and probe files at `506ebc37` match their pre-rebase versions byte for byte.

## Physical replay

Linux aarch64 on Snapdragon X Elite, Oryon CPU and Hexagon v73. Each table row below started a fresh release process with the local four-shard Nano-95B-A7B checkpoint, an existing v2 MXFP4 pack, `q45_had_v` dense policy, a 512-token context and a 20 GiB engine admission budget. The cgroup enforced 26 GiB and zero swap with `OXN_ATTENDED=1`. All six sessions closed normally. The peak column includes cgroup charges such as file cache. RSS is the engine process high-water mark. Peak swap was **0 B** throughout.

A is main at `912940c3`. B is W5 stacked on `9f5fb441` (#678) with `OXE_NEMO_SLRU=80` and `OXE_NEMO_ROUTE_PREFETCH=1`. C adds `OXE_NEMO_SPECTRAL_W1=8` and runs fast replay after strict replay. All arms used the same sparse-capable v73 build, `OXE_NEMO_HMX_PREFILL=1`, `OXN_NEMO_MXFP4_HMX=slabs:2` and `OXE_NEMO_PREFILL_BATCH=256`. Changing the prefill backend would change the arithmetic being checked.

| Run | Cold prefill tok/s | First strict tok/s | Warm strict tok/s | Warm fast tok/s | RSS GiB | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 31.31721 | 6.65980 | 19.67848 | — | 6.133 | 11.291 |
| B1 | 33.76086 | 6.29952 | 18.33771 | — | 6.078 | 11.300 |
| C1 | 33.86043 | 6.55873 | 19.79635 | 19.51601 | 6.144 | 11.292 |
| C2 | 33.80955 | 6.79618 | 17.86852 | 19.63975 | 6.114 | 11.292 |
| B2 | 33.67575 | 4.36763 | 19.35538 | — | 6.117 | 11.294 |
| A2 | 31.66078 | 5.00285 | 19.15205 | — | 6.133 | 11.290 |

- Cold means an empty engine expert cache. The OS page cache was left alone. Whole-prompt prefill covered 268 deterministic token IDs, excluding load. The 256-token pass sent 910 expert jobs to HMX with zero slab fallbacks. The locally built v73 skeleton had SHA-256 `b29e5034b45951c40dacaa2d37a5ceede4004ac77437e153de006574fdc7ac39`. The transposed W2 kernel checks for all-zero tiles when the routed input fits one row tile. The DSP reports dispatch counts only, so the number of empty tiles is unknown. B and C prefetched 196 routes on the 12-token CPU tail.
- First decode scored 16 greedy inputs and incurred 995 misses. Warm decode restored the strict prompt snapshot and scored those same inputs with full vocabulary logits and zero misses. The generated sequence alternated two IDs. This measures a small resident working set. It does not establish performance under eviction pressure. C used the second fast replay for the table and checked a final strict restore.
- B versus A arithmetic means moved **+7.08%** on prefill, **−8.54%** on first decode and **−2.93%** on warm decode. Two samples per arm and two settings changed together cannot establish a universal gain or isolate either setting.
- The last-position prefill logits in every run had the same BLAKE3 digest, `3faff364ae33f479d45c4b9d20dfd19e1581ee487cb0da71faf005c3ad9ffbf9`. Every 16-row decode digest was `10672354c8b63128c56ce6e5b6fcb15065dc01263f93866da3e32b3ef877dbff`. Replays matched bitwise with KL(strict || replay) 0, top-1 16/16 and top-5 overlap 80/80. Both C runs reported zero screened rows.

## Live native-path diagnostic

A separate local build admitted every finite basis in the usual layer range for this measurement only. The shipped threshold remains 58%. The diagnostic kept the same rank, `c=1`, zero threshold, MXFP4 weights and Q8 inputs. This exercised both the NEON screen and the four-pointer SDOT kernel on 26 real layers. It is not a production configuration.

The `text` prompt contains 246 tokens about cache measurements. Prefill ran at 31.68129 tok/s with 1,235 Hexagon experts and no CPU tail. Strict greedy decode produced 24 distinct IDs, 2,966 misses and 3.40641 tok/s. The first fast replay included lazy sketch construction and ran at **0.90542 tok/s**. Every replay had zero misses.

| Warm phase | tok/s | W1 with mask construction, ms | Screened | Skipped |
| --- | ---: | ---: | ---: | ---: |
| Strict | 18.21212 | 194.666 | 0 | 0 |
| Fast | 18.71837 | 158.130 | 25,559,040 | 0 |
| Fast | 17.59278 | 160.207 | 25,559,040 | 0 |
| Strict restore | 17.73703 | 198.281 | 0 | 0 |

W1 times are differences of cumulative `expert_decode_ns`, inclusive of overlapping work. **No row qualified for skipping** in the 76,677,120 checks including setup. The warm difference changes sign across pairs. It cannot be attributed to sparsity. Peak RSS was 12.399 GiB, cgroup peak 13.561 GiB and swap 0 B.

Each 24-row replay had zero differing FP32 logits, KL 0, top-1 agreement 24/24 and top-5 intersection 120/120. The full-row digest was `7b971bc64690921c8d01ad0b9ce07859eb2d7f0d411f2f2e3ae292c3bbc7f38c`. This tests direct row evaluation and switching back to strict from the same strict prompt snapshot. It cannot certify accuracy when real rows are skipped.

The release probe before the rebase at `df1658bc` replayed the same 246-token input with the variance filter intact. It reported zero eligible layers, 30.49293 tok/s prefill and warm strict / fast / fast / strict rates of 18.66041 / 18.67321 / 18.62569 / 18.21968 tok/s. The first fast replay ran at 17.53894 tok/s with no sketches to construct. Both builds produced identical prefill and decode digests.

### Combined prefetch and screening check

A second ABBA returned to the 268-token fixture. B uses the release probe in strict mode. D uses the diagnostic build with the same SLRU, early reads and v73 backend, switching to fast for two passes and restoring strict afterward. Each process recorded 196 prefetched routes, 910 HMX experts, zero slab fallbacks and 0 B peak swap. Each D fast pass screened 17,039,360 real rows and skipped zero. All hashes matched the first table.

| Run | Prefill tok/s | First strict tok/s | Warm strict tok/s | First fast tok/s | Warm fast tok/s | Restored strict tok/s | RSS GiB | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B3 | 33.45971 | 6.34627 | 19.57128 | — | — | — | 6.129 | 11.302 |
| D1 | 33.54355 | 6.56784 | 18.49799 | 1.56775 | 19.05182 | 18.53127 | 6.139 | 11.284 |
| D2 | 33.77016 | 6.33241 | 13.19953 | 1.59763 | 19.07923 | 18.55684 | 6.176 | 11.290 |
| B4 | 31.69516 | 7.28179 | 18.06302 | — | — | — | 6.123 | 11.285 |

The B warm strict mean was 18.817 tok/s. The D warm fast mean was 19.066 tok/s. With zero skips, these rates include the overhead of screening and the change from contiguous eight-row SDOT to four independent cursors. The first-use cost dominates a short generation.

## Oryon microbenchmark

The 4,096 × 768 synthetic fixture uses FP32 inputs for timing. Each invocation takes the median of 21 alternating samples of eight calls on the last generated input, including projection. The table gives the medians of four invocations per build, two parent/W5/W5/parent rounds pinned to CPU 8. Speedup divides each build’s dense median by its screened median. Skip fractions cover all 16 correctness inputs, so they need not match the final timing input.

| Rank | Parent dense µs | Parent screened µs | Parent speedup | W5 dense µs | W5 screened µs | W5 speedup | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 260.046 | 188.500 | 1.380× | 258.845 | 138.919 | **1.863×** | 44.002% |
| 16 | 260.206 | 254.512 | 1.022× | 258.659 | 199.125 | 1.299× | 40.324% |

Both ranks gave zero false skips, maximum absolute activation error 0 and activation-softmax KL 0 on the fixture. Infinite `c` retained all rows and matched dense bits for FP32 and Q8. A separate scalar comparison covers signed nibbles, all 16 lane masks, finite and nonfinite guards, and decisions on the bound and one FP32 step below it.

## Reproduction

Use an attended Linux device with a matching v73 skeleton and a populated pack. Use a disk-backed target directory, `OXN_ATTENDED=1`, `MemoryMax=26G`, `MemorySwapMax=0` and `SendSIGKILL=no`. Allow the session to close on SIGTERM. Keep the model and resolved pack paths local. Run the following inside that environment.

```sh
cargo test --offline --locked -p nemoexp --lib spectral_w1 -- --nocapture
cargo build --offline --locked --release -p nemoexp --features npu-device --example nano_spectral
export OXE_NEMO_DENSE_QUANT=q45_had_v OXE_NEMO_PREFILL_BATCH=256
export OXE_NEMO_HMX_PREFILL=1 OXN_NEMO_MXFP4_HMX=slabs:2
export OXE_NEMO_PACK_CACHE="$(realpath "$PACK")"
export OXE_NEMO_SLRU=80 OXE_NEMO_ROUTE_PREFETCH=1
probe="${CARGO_TARGET_DIR:-target}/release/examples/nano_spectral"
"$probe" "$MODEL" fixture
OXE_NEMO_SPECTRAL_W1=8 "$probe" "$MODEL" fixture :fast
OXE_NEMO_SPECTRAL_W1=8 "$probe" "$MODEL" text :fast
```

For A, copy the fixture probe into the baseline checkout, omit the unavailable `set_spectral_decode` call and leave all three opt-ins unset. The first six runs used a local version of the fixture loop before it was packaged as [nano_spectral](https://github.com/oxstack/oxe/blob/506ebc37753cbd2555db2ad869ce2acfecdf7ac9/crates/nemoexp/examples/nano_spectral.rs). It used the same IDs, full-logit timing and snapshot restores. The shipped text probe respects the variance gate. Check `eligible_layers`, `spectral_rows` and `spectral_skipped` before interpreting a timing.
