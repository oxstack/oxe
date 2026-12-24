# Wave 6 qualification on Apple M4 Pro

Development measurements on macOS with 48 GiB unified memory. The branch
starts at `67332532` and includes the audit fixes from `2640a267`.
The release profile disabled incremental compilation, LTO and debug info
and used eight codegen units. Times are milliseconds unless indicated.
ABBA means A1, B1, B2, A2 in execution order. These short samples do
not quantify statistical uncertainty. Compilation overlapped some GPU
tests. No release or cross-device speed claim follows.

## M6A · Strict MiniCPM5 chaining

The isolated Q4_K_M probe compared one synchronous command buffer per
token with eight tokens per command buffer and at most two buffers in
flight on one queue. Each arm zeroed the KV backing and started from
the indicated seed. Each GPU winner supplied the next embedding. The
probe retained all 64 vocabulary rows and winner records before timing
the next arm. It checked every finite FP32 logit (130560 per row), CPU
argmax, GPU record and all KV bytes against the synchronous reference.
The first arm includes cold startup.

| Seed | A1 | B1 | B2 | A2 | A1 gap | B1 gap | B2 gap | A2 gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1462 | 841.53402 | 716.19999 | 716.65704 | 764.86909 | 15.0760 | 0.0043 | 0.0040 | 37.1376 |
| 2193 | 747.70594 | 725.27301 | 720.07203 | 738.06393 | 22.2535 | 0.0072 | 0.0040 | 19.0057 |
| 2924 | 734.46298 | 716.93707 | 716.27498 | 729.87998 | 15.4301 | 0.0041 | 0.0039 | 14.1098 |
| 3655 | 726.49896 | 716.61305 | 718.28496 | 727.93996 | 12.5872 | 0.0048 | 0.0042 | 13.2849 |
| 4386 | 754.50397 | 716.86792 | 715.25097 | 754.77695 | 23.0429 | 0.0038 | 0.0042 | 25.0348 |

All 320 unique positions passed on both B arms and A2. The SHA-256 of
the 320 little-endian winner IDs was
`95e628664c4b03bec600561d230c2013b8975d49b89d38ba69d32a6062c93381`.
The change in Metal currentAllocatedSize after preallocating the probe
was 0 B on all 20 runs. Mean elapsed time fell from 752.02 to
717.84 ms (4.55% less). Excluding the first seed gives
2.85% less time.

Gap columns sum signed GPUStartTime minus the previous GPUEndTime
within each run. The A arms have 63 boundaries and B has seven.
Mean gap per boundary was 312.64 and 0.64 microseconds.
Summed GPU duration divided by elapsed time was 95.955% and
99.837%. These timestamps cannot measure idle time
inside a command buffer or establish compute occupancy.

The temporary encoder had a fixed horizon without stop handling,
streaming, turn cancellation or rejected-tail rollback. Qwen4 needs
per-token PLE inputs and recurrent state management. This probe does
not qualify Qwen4 chaining. No chaining default or switch ships.

The merged MiniCPM5 session now reads the native pruning policy for
its state tag, including device selection and the off override. Exact
copy uses the audited full routing policy. The older relaxed copy rates
cannot be attributed to this configuration.

The retained `mini_decode --strict-widths` replay passed 320/320 at
each width from 1 through 16, with the same digest and zero growth
after warming scratch. The first plain 64-step replay under wall
profiling had a median interval of 0.3479 ms across 63 boundaries,
including host logging and logit capture.

## M6B · Qwen4 35B A3B UD-Q4_K_S

The graph and Metal step both support 25 rows. The Metal route tile
has 25 entries and the width telemetry uses a 32-bit mask indexed by
width. A 32-row submission would need coordinated changes to those
layouts and the verifier. The copy policy prioritizes wide matches
only for strict greedy requests on resident backends. Sampled branch
reuse has a 16-lane mask. Relaxed pruning is also limited to 16 rows.
None of those bounds were bypassed.

In `native_metal_copy_abba`, A uses plain greedy decode and B uses
the native speculative scheduler with depth 3 and plain fallback.
Each arm restores the strict prompt snapshot and emits 64 winners,
including any stop markers. Rates divide 64 by mean elapsed seconds
and exclude prefill, save, restore and text conversion. Calls count
outer iterations. Equality compares all 64 IDs with A1 in the same
preset. The warm edit restores a 512-token prefix after processing
a different suffix. The repeated-code prompt is 4096 tokens. The
separate perfect-acceptance rows replay known strict inputs through
the verifier and compare winners and final recurrent bytes.

| Workload | A1 | B1 | B2 | A2 | A tok/s | B tok/s | B calls | B equal |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| prose strict | 1242.810 | 942.856 | 933.159 | 1191.747 | 52.6 | 68.2 | 35, 35 | true, true |
| prose fast | 1241.493 | 940.593 | 924.050 | 1210.852 | 52.2 | 68.6 | 35, 34 | true, false |
| prose turbo | 1236.596 | 838.106 | 734.954 | 1243.588 | 51.6 | 81.4 | 34, 30 | false, false |
| Rust strict | 1227.034 | 618.617 | 615.893 | 1222.663 | 52.3 | 103.7 | 20, 20 | true, true |
| Rust fast | 1237.060 | 672.531 | 671.333 | 1228.285 | 51.9 | 95.2 | 22, 22 | true, true |
| Rust turbo | 1226.236 | 721.602 | 677.638 | 1206.010 | 52.6 | 91.5 | 23, 23 | false, false |
| warm edit strict | 1478.061 | 629.457 | 639.380 | 1243.033 | 47.0 | 100.9 | 18, 19 | true, true |
| warm edit fast | 1263.842 | 655.376 | 641.365 | 1263.020 | 50.7 | 98.7 | 19, 18 | true, false |
| warm edit turbo | 1239.294 | 506.984 | 502.928 | 1261.833 | 51.2 | 126.7 | 17, 17 | false, false |
| repeated code strict | 1380.630 | 412.425 | 410.689 | 1334.403 | 47.1 | 155.5 | 5, 5 | true, true |
| repeated code fast | 1319.949 | 424.242 | 425.696 | 1331.994 | 48.3 | 150.6 | 6, 6 | true, true |
| repeated code turbo | 1337.943 | 413.569 | 412.366 | 1349.683 | 47.6 | 155.0 | 6, 6 | true, true |

| Workload | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Perfect M=16 | 1299.389 | 394.606 | 394.163 | 1322.670 |
| Perfect M=25 | 1321.637 | 386.578 | 388.037 | 1297.685 |

All strict arms matched. Relaxed divergence appeared on prose, Rust
and warm editing. These are throughput comparisons within presets,
without a quality-equivalence claim. The repeated-code prompt gave
155.5 tok/s in strict mode. M=16 perfect replay reached 162.3 tok/s
and M=25 reached 165.2 tok/s including the shorter final block.
Even replay with no proposal overhead fell short of 200 tok/s.

The separate `native_metal_strict_320` test used five one-token
prompts (1462 through 4386 in steps of 731), taking the prefill
winner as input to 64 ordinary decode steps. Both M=8 and M=16
verified all 320 positions with bitwise finite logits and identical
compact snapshots including token history, KV and recurrent state.
`native_metal_window_rejection_replays_full_logits` also passed
widths 1 through 25 including partial commits, rewind and branch
poisoning. These tests exercise known-input verification. An
autoregressive chain must also produce each next input on device.

### Production schedule with host profiling

The table uses the first plain strict arm for each workload. It excludes
the interval spanning restore, includes host logging and reports the
median of the 63 remaining intervals. GPU time spans the full step,
including any internal prefix-to-suffix gap. Values are milliseconds.

| Prompt | GPU median | Encode median | Gap median | Gap maximum |
|---|---:|---:|---:|---:|
| prose | 18.8930 | 0.3903 | 0.2576 | 0.6827 |
| Rust | 17.7099 | 1.1745 | 0.9667 | 2.2322 |
| warm edit | 18.5580 | 1.0844 | 0.9919 | 1.6645 |
| repeated code | 19.7316 | 1.1046 | 0.9840 | 2.0419 |

## M6C · Synthetic 1024² image graphs

A uses the original 32×32 SIMD-group tile. B uses a 64×32 tile for
both the Klein projections and VAE Winograd products, halving the
number of row groups. B reuses each weight fragment for eight row
fragments and doubles the number of FP32 accumulator matrices from
16 to 32. Both keep FP16 operands and the same K order. This is a
register-pressure risk. No spill counters were collected.

Each process warms once per graph then times two repeats. The Klein
fixture runs one full model step with five double blocks and twenty
single blocks. The VAE decodes an independent synthetic latent. Every
repeat checked finite reference values, bitwise equality and zero
change in Metal currentAllocatedSize.

| Workload | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Klein repeat 1 | 7250.6139 | 81799.7105 | 83072.2909 | 7233.3886 |
| Klein repeat 2 | 7247.9756 | 81791.5867 | 82738.1915 | 7241.7051 |
| VAE repeat 1 | 1434.5171 | 13678.0001 | 13374.6727 | 1416.9902 |
| VAE repeat 2 | 1429.7411 | 13615.8744 | 13340.1155 | 1418.1577 |

The 64×32 experiment regressed both paths and was removed. Increasing
the per-group tile again to 64×64 would double the accumulator count
again. No 64×64 result was measured. RoPE already combines normalization
and rotation in one dispatch. AdaLN rereads the 3072 elements for
variance and normalization after the mean. Combining those reductions
would change their order. FlashAttention stages keys and values in
threadgroup memory and retains the online softmax in FP32.

A second ABBA kept the 32×32 GEMM tile and compared staging 16
versus 32 keys and values for 32 queries. B halves the staging
barriers and doubles threadgroup storage from 8 to 16 KiB, keeping
the eight-key softmax update order. The VAE was unchanged.

| Workload | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Klein repeat 1 | 7231.4685 | 7325.8038 | 7419.9015 | 7360.9538 |
| Klein repeat 2 | 7267.6748 | 7329.3547 | 7406.9865 | 8071.7410 |

Both B arms were slower than A1. The last A2 repeat was the slowest
sample and reversed the mean comparison. The result is inconclusive,
so the original 16-key staging remains.

SHA-256 over little-endian FP32 output

- Klein `8ab1428440df660a32cd9aa872688b864c0f1df6e01a55db066c244c07b544f8`
- VAE `091255b3b6cc511d298978bb8783d5fdc44bb6754fbb6d3a9f7e28674d77cc77`

Trained image and Qwen3-TE weights were unavailable. No trained
end-to-end latency, turbo trajectory or RGB PSNR was measured.
No steps were skipped. The VAE missed 1.30 seconds.

## M6D · Apple CPU qualification

A uses `bc8ccc63` from main. B uses the merged Apple kernels.
The int8 GEMM panel test compares SMMLA and SME on identical packed
inputs with 40 repetitions per sample. Each SME result must match the
SMMLA result bitwise. Chunk sizes are in K elements. The Qwen3-TE
Klein conditioning probe measures 100 single-thread tiny Q8 fixture
encodes with equality checks. This graph uses the reference CPU
linears. Nanbeige4.3 3B Q6_K uses four workers, a warm 128-token
prefill and 32 greedy steps. The SME selector permits eligible kernels.
It does not establish which kernels every model operation executed.

The final rows isolate M=2 SDOT assembly on synthetic panels of 4096
output channels. B uses the generator from `2fe9589c` with
`OXE_FORGE_PROFILE=apple` in a temporary build. A uses either the
Darwin Forge output from main or its generic Wave 7 SDOT leaf.
Each pair warmed both functions before timing 60 calls per arm.
Every output was finite and bitwise equal. The shared Wave 7 macro
body was identical in both generators. Small differences there do
not justify a new dispatch policy.

| Workload | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| MulAdd 256 SMMLA | 10.3276 | 4.1219 | 3.1471 | 3.1582 |
| MulAdd 256 SME | 2.9009 | 0.9902 | 0.7938 | 0.7966 |
| MulAdd 1024 SMMLA | 7.1147 | 3.3841 | 2.765 | 2.7636 |
| MulAdd 1024 SME | 0.8464 | 0.5443 | 0.4497 | 0.4523 |
| MulAdd 4096 SMMLA | 5.1832 | 3.115 | 2.6922 | 2.6736 |
| MulAdd 4096 SME | 0.6846 | 0.4133 | 0.3637 | 0.3636 |
| Fma 256 SMMLA | 5.2188 | 3.4805 | 3.101 | 3.0966 |
| Fma 256 SME | 0.9373 | 0.6769 | 0.6233 | 0.6235 |
| Fma 1024 SMMLA | 4.2511 | 2.9089 | 2.7436 | 2.7451 |
| Fma 1024 SME | 0.6113 | 0.4164 | 0.4096 | 0.4069 |
| Fma 4096 SMMLA | 3.908 | 2.7289 | 2.6689 | 2.6994 |
| Fma 4096 SME | 0.4843 | 0.3526 | 0.3526 | 0.3526 |
| Qwen3-TE tiny Q8 | 34.5823 | 34.6703 | 34.7031 | 34.6184 |
| Nanbeige pp tok/s | 84.81 | 87.27 | 87.91 | 86.23 |
| Nanbeige tg tok/s | 25.71 | 25.34 | 25.7 | 25.94 |
| main q4 k2048 | 9.576 | 9.587 | 9.581 | 9.573 |
| main q6 k2048 | 9.628 | 9.647 | 9.626 | 9.638 |
| main q4 k2560 | 11.988 | 11.985 | 11.962 | 12.017 |
| main q6 k2560 | 12.052 | 12.025 | 12.032 | 12.033 |
| generic q4 k2048 | 9.578 | 9.573 | 9.580 | 9.584 |
| generic q6 k2048 | 9.626 | 9.646 | 9.642 | 9.647 |
| generic q4 k4096 | 19.181 | 19.145 | 19.175 | 19.221 |
| generic q6 k4096 | 19.331 | 19.320 | 19.365 | 19.471 |

The common generated SDOT macros had SHA-256
`2e85285b4aa54db73348c1f13d67818a558ded8059bf1a7593ae8dbd702a8793`.
All four Qwen3-TE outputs had SHA-256
`5947798316b93be0af6fee345bf59fdbbe3a5b6b295f3a78aacfe360a0029b1f`.
All four Nanbeige full-logit streams including the final prompt row
had SHA-256
`4284b69339a51f0f62d3e4c0b4304bb8232ecd620366cf71b4438c8f6e56148d`.

The first panel timings show a substantial cold-start effect in both
kernels. B2 and A2 were close. Nanbeige prefill improved by about
2.4% on average while decode fell by about 1.2%. The tiny encoder
and assembly controls showed no consistent material benefit. No new
CPU routing or assembly default was selected.

## Reproduction and qualification

Use a prevalidated Qwen4 expert sidecar and MiniCPM5 weight cache.
Reserve disk space for any missing repack before launching. The
temporary Nanbeige cache used 3.58 GiB. Its first series was interrupted
for disk headroom and discarded. Only the restarted series is tabulated.

```sh
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=off
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_PROFILE_RELEASE_DEBUG=0
export OXE_METAL_QWEN_PREFILL=1 OXE_METAL_QWEN_STEP=1 OXE_PREWARM=1
# Set OXE_MODEL_QWEN4 to the first shard and MINI to the Q4_K_M file.
cargo test --locked --release -p server --features flash --lib \
  native_metal_copy_abba native_metal_strict_320 \
  native_metal_window_rejection_replays_full_logits \
  -- --ignored --nocapture --test-threads=1
OXE_METAL_STEP_PROFILE=host cargo test --locked --release -p server \
  --features flash --lib native_metal_copy_abba -- --ignored --nocapture
OXE_MINI_METAL_DECODE=on OXE_METAL_RESIDENT_PROFILE=wall \
  cargo run --locked --release -p oxe-metal --example mini_decode -- \
  "$MINI" --strict-widths
```

The chaining encoder, image variants and CPU comparison harnesses were
local experiments. The retained tests cover the ordinary Metal
verification paths. No new environment switch was introduced.

- Formatting and both environment registry tests passed.
- Targeted release Clippy completed with four existing range-loop
  warnings and one unfulfilled lint expectation in the server. The
  build also reported unavailable optional Vulkan shaders.
- Release library tests passed for int8 GEMM (42), Forge (3) and Metal
  (3). Five filtered server tests and the MiniCPM5 exact-copy and
  state-tag test passed.
