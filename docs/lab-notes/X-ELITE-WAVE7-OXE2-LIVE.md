# Wave 7 and compact OXE2 on Snapdragon X Elite

Lenovo Yoga Slim 7x, X1E80100, 12 Oryon cores, Linux AArch64, 2026-12-14.
The release comparison uses v0.5.19 (`fb27b13`) with native weights, PR #95
(`8c3281c`) and the tuning applied to that PR before the port to `fc2ee02`.
All builds used the repository release flags and the same source GGUFs.
Both sidecar builds used the same archive format. Nanbeige was recompiled
with the same packing code after freeing tmpfs for MiniCPM.

## Compact images

| Source | GGUF bytes | Dense v2 bytes | Increase | Compile and verify (s) |
| --- | ---: | ---: | ---: | ---: |
| Nanbeige4.3-3B-Q6_K | 3,722,832,480 | 3,738,492,928 | 0.421% | 14.251 |
| MiniCPM5-15B-A2.5B-Q4_K_M | 9,115,883,936 | 9,365,442,560 | 2.738% | 43.023 |

Each elapsed time covers one `oxe compile --strict --dense` invocation.
Nanbeige used tmpfs, MiniCPM used SSD scratch with 477 GiB free.
Nanbeige's v2 file contains 1,470 dense Q6_K chunks tagged 254.
Their 2,411,458,560 payload bytes represent 11,483,136 blocks of 256
weights at **210 bytes per block**. The whole image includes other
tensors, indices, alignment and certificates. The compiler reported
728,064 and 13,804,032 active rows respectively and zero cold rows.

Five consecutive Nanbeige `oxe2_open` validations took 3904.660, 3872.342,
3876.354, 3874.376 and 3876.591 ms (median **3876.354 ms**). This times
`DenseImage::open` after the GGUF header. Off skips image verification.
The process times below measure launch to HTTP 200 from /health, polled
at 20 ms intervals. They include initialization and are separate runs.
Filesystem caches were left intact. The first process per model built
the native weight cache. Nanbeige was primed in an earlier run. MiniCPM built it in the first baseline process.

## Strict server runs

Each column is a fresh process per decode mode. Both CPU lists were
`0-11`, with `--engine oxe --oxe-npu-prefill none --ctx-size 16384
--ubatch-size 2048 --no-idle-reprefill`, `OXE_VK_ATTN=0`,
`OXE_BATCH_MAX_SEQS=1`, `OXE_DSPARK_TRACE=1` and explicit
`OXE_OXE2_SIDECAR=off` or `on`. The user service was stopped. The
plain runs used `--spec-type none`. Spec used `--spec-draft-n-max 7`
and the named draft. Adaptive verification chooses its own tree and
copy widths. The configured lane capacity does not describe each step.

One sequential pass per cell, in table order within a process. Each
request used /v1/chat/completions, alias lab, temperature 0, thinking
disabled and 128 generated tokens. The rates are the server's
`predicted_per_second`. Prompt counts show evaluated + reused tokens.
Only warm_edit allowed reuse. Peak is the process VmHWM sampled after
the final request. Draft counts sum across all four requests.
Small differences and changes in adaptive draft acceptance can swamp
kernel gains. These are individual observations on a live laptop.

### Nanbeige4.3-3B-Q6_K with Nanbeige4.3-3B-Dflash2-Q4_K_M

| Strict decode (tok/s) | Prompt + cached | v0.5.19 | PR off | PR on | Tuned off | Tuned on |
| --- | --- | --- | --- | --- | --- | --- |
| Plain prose | 52 + 0 | 15.519 | 15.538 | 15.903 | 9.656 | 15.723 |
| Plain rust_lru | 54 + 0 | 16.043 | 15.914 | 15.832 | 16.573 | 14.907 |
| Plain cold_edit | 538 + 0 | 14.697 | 14.769 | 14.985 | 15.366 | 14.917 |
| Spec prose | 52 + 0 | 24.923 | 25.367 | 25.951 | 25.503 | 26.392 |
| Spec rust_lru | 54 + 0 | 28.760 | 32.500 | 26.439 | 31.964 | 32.612 |
| Spec cold_edit | 538 + 0 | 40.581 | 54.430 | 49.305 | 46.407 | 68.964 |
| Spec warm_edit | 16 + 526 | 28.424 | 28.905 | 28.306 | 26.636 | 28.650 |

| Process | v0.5.19 | PR off | PR on | Tuned off | Tuned on |
| --- | --- | --- | --- | --- | --- |
| Plain boot (s) | 1.966 | 0.957 | 4.076 | 0.978 | 4.083 |
| Plain peak (KiB) | 5569424 | 5571180 | 4922264 | 5571324 | 4944464 |
| Spec boot (s) | 2.748 | 1.467 | 4.816 | 1.489 | 4.282 |
| Spec peak (KiB) | 7070660 | 7042660 | 6491148 | 7080116 | 6431016 |
| Drafted / accepted | 1066 / 401 | 1084 / 406 | 924 / 389 | 1368 / 409 | 1166 / 408 |

| Case | SHA-256 of UTF-8 content |
| --- | --- |
| prose | `1364bad11874b877cf1c1a358b63102caa16e55a5a04faca07cd75b64444cfd2` |
| rust_lru | `eaf558c98b04f5688ae1fc85910109bf29f947ec145cb6ce22b505e091a4ef8f` |
| cold_edit | `d82d9631b2494cee147684605965bceea197286294186b40819aab3ce2938861` |
| warm_edit | `01b536e2ea5f9b76f5bdbd402e126a1a5a87cb957558b24dc47f62e2bc756790` |

### MiniCPM5-15B-A2.5B-Q4_K_M with MiniCPM5-15B-A2.5B-DSpark

The 21.179 s baseline plain boot includes building the 8.7 GiB native
cache. All subsequent runs reused the disk cache, with variable OS
page residency. The original PR on run mapped 306 panel projections.

| Strict decode (tok/s) | Prompt + cached | v0.5.19 | PR off | PR on | Tuned off | Tuned on |
| --- | --- | --- | --- | --- | --- | --- |
| Plain prose | 30 + 0 | 57.312 | 61.852 | 22.035 | 61.241 | 52.560 |
| Plain rust_lru | 32 + 0 | 55.218 | 54.342 | 44.530 | 49.495 | 60.339 |
| Plain cold_edit | 415 + 0 | 56.888 | 58.931 | 19.696 | 57.086 | 54.311 |
| Spec prose | 30 + 0 | 58.198 | 46.186 | 20.470 | 49.598 | 48.610 |
| Spec rust_lru | 32 + 0 | 50.367 | 59.886 | 13.540 | 55.482 | 60.986 |
| Spec cold_edit | 415 + 0 | 92.262 | 88.197 | 30.629 | 65.514 | 67.346 |
| Spec warm_edit | 14 + 405 | 168.692 | 176.381 | 15.591 | 148.106 | 154.665 |

| Process | v0.5.19 | PR off | PR on | Tuned off | Tuned on |
| --- | --- | --- | --- | --- | --- |
| Plain boot (s) | 21.179 | 3.020 | 12.880 | 3.323 | 22.109 |
| Plain peak (KiB) | 9959532 | 9958332 | 8589384 | 9654400 | 9649256 |
| Spec boot (s) | 3.326 | 9.901 | 13.323 | 3.748 | 16.095 |
| Spec peak (KiB) | 10780948 | 10796392 | 9647552 | 10749988 | 10756372 |
| Drafted / accepted | 630 / 357 | 647 / 361 | 617 / 327 | 724 / 342 | 749 / 354 |

| Case | SHA-256 of UTF-8 content |
| --- | --- |
| prose | `0da48943510c2bc5dd398df32b4bbaaf39b15dabc2389e93ed8607a094b4d116` |
| rust_lru | `971a96b8a5f388ba6075a5dbe94c6da9d9990d00ccc3bb762f7b74d758a9ff1f` |
| cold_edit | `cce38fc944bea33063b66b921dec67b07c9108e55bf6b05ce88e0ca4676739c7` |
| warm_edit | `9fcd30e74561ef6bb5c1e7bddb9e16f62cd241720b11f08f8f7b95876814bc32` |

### First-request cost

Wall time from POST through parsed response for prose, in seconds.
This includes the first 128 generated tokens. It excludes boot.

| Model and mode | v0.5.19 | PR off | PR on | Tuned off | Tuned on |
| --- | --- | --- | --- | --- | --- |
| Nanbeige plain | 8.787 | 8.773 | 9.694 | 13.752 | 12.943 |
| Nanbeige spec | 5.882 | 5.896 | 6.650 | 5.872 | 6.556 |
| MiniCPM plain | 2.434 | 2.248 | 27.043 | 2.385 | 2.740 |
| MiniCPM spec | 2.513 | 3.149 | 7.823 | 2.952 | 2.906 |

## Checking parity and verify widths

For each paired case I compared SHA-256 of the identical POST body,
UTF-8 assistant content and sorted JSON choice (including finish reason).
All three hashes matched across the five configurations for each case.
The tables give content digests.
The variable HTTP timing fields are outside the hash.

For an independent real-target check I used the engine API from
`crates/oxe-cli/tests/compile.rs` in a disposable build. Nanbeige had a
512-token context, 12 workers, logits enabled and verify capacity 16.
With one continuous KV history, for each M from 1 to 16 I verified
`tokens[i] = i % 7 + 1` for zero-based i and committed M. For each lane
I hashed the predicted u32 followed by every f32 logit bit pattern,
all little-endian. SHA-256 over the 16 concatenated binary digests was
`d1cff4a48b5fe8536df1b5b14e35bd8f0a15677a69a00da88b5d299fb05e227f`.
The original off/on runs loaded 0/132 panel projections. All 16
digests matched individually. This exercises each target width explicitly.
The live DFlash2 requests above use adaptive widths and the server does
not provide an exhaustive width trace for that driver.

## Oryon dispatch

Three passes on CPU 7 with `taskset -c 7`, schedutil governor, Rust
1.100.1 and GCC 16.1.1. Each pass runs the ignored release tests
`wide7_speed`, `wide7_dram`, `staging_speed` from kernels-sys test
wave5. The projection harness alternates nine paired samples. Values
below are medians of three per-pass medians in microseconds, resident
→ forced PR panel (resident time / panel time). The resident projection
is the unchanged native lane kernel used by v0.5.19 for wide verify.
M=1 compares against native decode. The 40960 and 28672 row sweeps
exceed cache. The M2 numbers are from the [air report](ARM64-WAVE7-WIDE-VERIFY.md).
The harness deliberately times the panel even for the small Q4 shapes
that the original engine already avoids at M=13–16.

| CPU 7, K × rows | M=1 | M=4 | M=8 | M=16 |
| --- | --- | --- | --- | --- |
| 2048×40960 Q4 | 1492.889 → 1218.180 (1.226×) | 3110.021 → 3664.912 (0.849×) | 5793.966 → 6694.200 (0.866×) | 10370.344 → 12560.183 (0.826×) |
| M2 2048×40960 Q4 | 1597.691 → 1399.860 (1.141×) | 3915.523 → 3646.734 (1.074×) | 6526.680 → 6067.226 (1.076×) | 12348.097 → 11673.063 (1.058×) |
| 2048×40960 Q6 | 3074.298 → 1549.480 (1.984×) | 3822.452 → 3406.340 (1.122×) | 5358.124 → 5982.949 (0.896×) | 8866.442 → 10970.352 (0.808×) |
| M2 2048×40960 Q6 | 2473.347 → 1976.499 (1.251×) | 4237.645 → 3218.677 (1.317×) | 6451.806 → 5550.503 (1.162×) | 10695.275 → 9684.037 (1.104×) |
| 3072×28672 Q4 | 1565.493 → 1286.880 (1.217×) | 3258.697 → 3835.088 (0.850×) | 6003.957 → 6955.122 (0.863×) | 10562.618 → 13117.766 (0.805×) |
| M2 3072×28672 Q4 | 1688.211 → 1506.984 (1.120×) | 3808.519 → 3567.402 (1.068×) | 6545.843 → 6115.056 (1.070×) | 12283.697 → 11747.078 (1.046×) |
| 3072×28672 Q6 | 3240.626 → 1648.802 (1.965×) | 4057.501 → 3578.589 (1.134×) | 5611.864 → 6278.624 (0.894×) | 9210.896 → 11487.719 (0.802×) |
| M2 3072×28672 Q6 | 2440.160 → 1868.417 (1.306×) | 4290.583 → 3261.885 (1.315×) | 6499.582 → 5759.110 (1.129×) | 11156.294 → 10136.055 (1.101×) |
| 2048×8192 Q4 | 295.047 → 256.714 (1.149×) | 615.431 → 728.918 (0.844×) | 1158.883 → 1312.134 (0.883×) | 2061.108 → 2547.370 (0.809×) |
| M2 2048×8192 Q4 | 299.809 → 253.351 (1.183×) | 760.096 → 707.825 (1.074×) | 1253.882 → 1165.174 (1.076×) | 2369.995 → 2265.788 (1.046×) |
| 2048×8192 Q6 | 567.881 → 316.583 (1.794×) | 737.564 → 682.226 (1.081×) | 1042.715 → 1197.632 (0.871×) | 1769.579 → 2191.053 (0.808×) |
| M2 2048×8192 Q6 | 481.515 → 329.538 (1.461×) | 841.678 → 653.389 (1.288×) | 1283.839 → 1126.403 (1.140×) | 2215.932 → 2013.851 (1.100×) |
| 2048×512 Q4 | 18.640 → 15.375 (1.212×) | 37.581 → 45.066 (0.834×) | 69.270 → 81.665 (0.848×) | 120.310 → 154.059 (0.781×) |
| M2 2048×512 Q4 | 19.162 → 15.378 (1.246×) | 49.958 → 47.666 (1.048×) | 83.082 → 78.082 (1.064×) | 147.977 → 146.623 (1.009×) |
| 2048×512 Q6 | 29.645 → 19.661 (1.508×) | 44.129 → 42.358 (1.042×) | 65.329 → 74.322 (0.879×) | 107.498 → 136.951 (0.785×) |
| M2 2048×512 Q6 | 29.469 → 18.934 (1.556×) | 52.386 → 39.672 (1.320×) | 79.749 → 68.860 (1.158×) | 135.624 → 124.290 (1.091×) |
| 3072×512 Q4 | 27.940 → 23.820 (1.173×) | 56.197 → 68.030 (0.826×) | 104.191 → 125.466 (0.830×) | 180.544 → 231.246 (0.781×) |
| M2 3072×512 Q4 | 28.733 → 23.056 (1.246×) | 70.558 → 66.141 (1.067×) | 120.832 → 114.728 (1.053×) | 222.476 → 221.810 (1.003×) |
| 3072×512 Q6 | 45.460 → 29.921 (1.519×) | 67.645 → 64.280 (1.052×) | 98.774 → 112.733 (0.876×) | 161.638 → 204.684 (0.790×) |
| M2 3072×512 Q6 | 44.010 → 29.081 (1.513×) | 78.466 → 59.616 (1.316×) | 122.082 → 105.415 (1.158×) | 202.810 → 186.248 (1.089×) |
| 3072×10752 Q4 | 590.769 → 478.768 (1.234×) | 1198.882 → 1434.898 (0.836×) | 2169.331 → 2548.550 (0.851×) | 3784.572 → 4746.337 (0.797×) |
| M2 3072×10752 Q4 | 624.972 → 539.182 (1.159×) | 1491.963 → 1396.547 (1.068×) | 2529.014 → 2373.579 (1.065×) | 4660.886 → 4541.846 (1.026×) |
| 3072×10752 Q6 | 1189.014 → 621.734 (1.912×) | 1529.740 → 1342.864 (1.139×) | 2079.988 → 2352.825 (0.884×) | 3380.532 → 4310.435 (0.784×) |
| M2 3072×10752 Q6 | 956.073 → 703.679 (1.359×) | 1666.503 → 1269.674 (1.313×) | 2536.472 → 2184.247 (1.161×) | 4270.245 → 3926.624 (1.088×) |

* Q4K M=2 I8MM measured 1.010–1.095× resident throughput across the six geometries.
* Q6K M=2 SDOT measured 1.292–1.694× resident throughput across the six geometries.
* Q6K M=3 SDOT measured 1.040–1.142× resident throughput across the six geometries.
* Q6K M=4 I8MM measured 1.082–1.191× resident throughput across the six geometries.
* Q6K M=8 I8MM measured 1.023–1.048× resident throughput across the six geometries.

| Staging (ns) | v0.5.19 | PR | Tuned |
| --- | --- | --- | --- |
| norm 256 T=1 add=false | 289.1 | 308.5 | 278.5 |
| norm 256 T=1 add=true | 290.9 | 316.2 | 280.4 |
| norm 512 T=1 add=false | 551.9 | 570.3 | 543.8 |
| norm 512 T=1 add=true | 554.3 | 578.1 | 545.6 |
| norm 2048 T=1 add=false | 2139.6 | 2149.3 | 2130.1 |
| norm 2048 T=1 add=true | 2143.5 | 2160.8 | 2135.3 |
| gate 2048 W4 | 1207.5 | 1206.2 | 1206.3 |
| norm 2048 T=4 add=false | 3045.6 | 3059.6 | 3040.0 |
| norm 2048 T=4 add=true | 3063.4 | 3092.2 | 3067.7 |
| norm 2048 T=8 add=false | 6100.2 | 4305.9 | 4306.4 |
| norm 2048 T=8 add=true | 6148.6 | 5020.4 | 5009.4 |
| norm 2048 T=16 add=false | — | 8577.0 | 8606.9 |
| norm 2048 T=16 add=true | — | 10116.2 | 10114.5 |

The CPU 7 results explain why the M2 dispatch lost on X1. With Q4_K
at M=3–16 the PR panel takes longer than the native lane kernel across
all six shapes. On Q6_K the SDOT path loses at M=5–16. A dedicated
I8MM leaf does win at M=8, but alternating between native and panel
storage at adjacent widths would repeatedly discard mappings. The
engine therefore chooses a layout using the maximum verify capacity.
On `qcom,x1e80100`, the continuous winning range ends at two lanes
for mixed/Q4 panels and four for Q6-only panels. Narrow runs use I8MM
at Q4 M=2 and Q6 M=4 when available. Larger engines keep the native
layout, including their short steps. This also applies to a batch engine
with spare lane capacity. The forced kernels remain available to tests.

The original MiniCPM plain prose run spent 21.232 s on its first prompt
after boot. Its prefill and decode use different, multi-GiB expert
layouts. Dropping native pages for decode and switching back for prefill
makes the model sensitive to storage and available page cache. The
intermediate capacity fix alone left plain decode exposed to this cost.
It measured 11.998, 23.615 and 24.260 tok/s on prose, Rust and cold
edit. The final X1 Elite MiniCPM5 MoE path verifies the image, releases
it, and keeps the normal native cache backing and output head. Thus
**tuned on includes verification but uses native projections for
MiniCPM and wide Nanbeige**. The plain Nanbeige run still reads the
compact panels. The fix does not accelerate the raw wide SDOT routines.

Staging compares the second timer in each version of `staging_speed`.
The original test and engine constructed 16 lane descriptors for a
single row. The tuned test and engine both prepare descriptors in
groups sized for 1, 4, 8 or 16 lanes. The normalization wrapper uses
one row directly or reuses eight descriptors. All six single-lane medians beat v0.5.19. At K=2048 with eight lanes
and no residual, the median fell from 6.100 to 4.306 µs. PR #95 already
reached 4.306 µs at this width. The baseline ends at eight lanes. For comparison, air reported 4351 / 8777 ns for M=8 / 16
normalization and 4895 / 10039 ns with the residual.

## Reproduction details

Build each revision in isolation. Use a fresh scratch cache shared
across model runs and a same-stem GGUF symlink beside each image.
Point the draft argument to the original draft file. For plain mode
replace both draft arguments with `--spec-type none`. Use loopback,
wait for health and terminate each test process with SIGTERM, waiting
for exit before starting the next. Restore the user service afterward.

```sh
cargo build --release --locked -p oxe-cli -p server --bin oxe --bin oxe-server
target/release/oxe compile --strict --dense "$gguf" --out "${gguf%.gguf}.oxe2"
cargo run --release --locked -p gguf --example oxe2_open -- "$gguf" "${gguf%.gguf}.oxe2"
for bench in wide7_speed wide7_dram staging_speed; do
  taskset -c 7 cargo test --release --locked -p kernels-sys --test wave5 "$bench" -- --ignored --nocapture
done
OXE_OXE2_SIDECAR="$mode" OXE_VK_ATTN=0 OXE_BATCH_MAX_SEQS=1 OXE_DSPARK_TRACE=1 \
  target/release/oxe-server --host 127.0.0.1 --port 19673 --alias lab --engine oxe \
  --oxe-cpus 0-11 --oxe-prefill-cpus 0-11 --model "$gguf" --ctx-size 16384 \
  --ubatch-size 2048 --oxe-npu-prefill none --no-idle-reprefill \
  --draft-model "$draft" --spec-draft-n-max 7
```

Exact prompts and request construction in Python, using one user message per POST.

```python
src='\n'.join(f'pub fn scale_{i}(v: i64) -> i64 {{ v * {i} }}' for i in range(1,21))
edit='Rewrite this Rust file using saturating_mul. Output only the entire updated file.\n'+src+'\n'
queries=dict(prose='Explain in detail how a river shapes a valley over thousands of years. Include examples.',rust_lru='Write a complete LRU cache in idiomatic Rust using only the standard library. Include tests.',cold_edit=edit+'Keep function names.',warm_edit=edit+'Keep function names and add inline annotations.')
for q, v in queries.items():
    if q == "warm_edit" and not speculative:
        continue
    body = dict(model="lab", messages=[dict(role="user", content=v)],
                temperature=0, max_tokens=128, cache_prompt=q == "warm_edit",
                chat_template_kwargs=dict(enable_thinking=False))
```
