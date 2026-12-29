# Track C grouped W4A8 MoE streaming on Snapdragon X Plus

**Archived negative result (PR #825 closed without merging; `OXE_W4A8_GROUPED_PREFILL` is not present on `main`).** On Qwen4-35B-A3B-UD-Q4_K_S, streaming grouped INT8 HMX reduced aggregate prefill throughput from 341.15 to 303.44 tok/s (-11.05%). Every paired mean was slower, and all four full-vocabulary KL means exceeded the 0.02-nat target (0.117 nats mean). The measurements below preserve the physical Snapdragon X Plus qualification of the experimental branch based on `91ac265d`, where `OXE_W4A8_GROUPED_PREFILL=1` enabled streaming grouped INT8 HMX for `:fast` and `:turbo` prefill batches of at least 64 rows while keeping decode and strict prefill on native weights.

## Whole-prompt ABBA

The [per-request CSV](V012-MOE-TRACK-C-W4A8-GROUPED-X-PLUS.csv) includes prompt time, decode time, client elapsed time, memory peaks, device counters and positional token agreement with A1. Each table entry averages two observations. Rates are tokens per second from the server. Seconds are mean prefill wall times. Changes use the unrounded rate means. Each decode sample is only 16 tokens.

| Tokens | Mode | Slots | A prefill | B prefill | Change | A s | B s | A decode | B decode | Change |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | `:fast` | cold | 280.49 | 272.38 | -2.89% | 14.739 | 15.040 | 25.70 | 27.45 | +6.81% |
| 4,096 | `:fast` | warm | 401.01 | 348.49 | -13.10% | 10.214 | 11.754 | 31.06 | 31.10 | +0.14% |
| 4,096 | `:turbo` | cold | 309.05 | 272.28 | -11.90% | 13.256 | 15.044 | 28.27 | 28.01 | -0.91% |
| 4,096 | `:turbo` | warm | 403.50 | 347.31 | -13.93% | 10.152 | 11.794 | 32.14 | 32.08 | -0.17% |
| 10,357 | `:fast` | cold | 314.90 | 289.96 | -7.92% | 32.949 | 35.719 | 27.59 | 26.51 | -3.93% |
| 10,357 | `:fast` | warm | 366.16 | 316.38 | -13.60% | 28.286 | 32.736 | 29.62 | 31.20 | +5.31% |
| 10,357 | `:turbo` | cold | 327.70 | 290.54 | -11.34% | 31.605 | 35.648 | 27.76 | 26.32 | -5.18% |
| 10,357 | `:turbo` | warm | 366.52 | 315.88 | -13.82% | 28.259 | 32.788 | 31.28 | 31.06 | -0.70% |

Across 115,624 prompt tokens per arm, A spent 338.922 s in prefill and B spent 381.045 s. Dividing total tokens by total prefill time gives 341.15 and 303.44 tok/s (−11.05%). Client time including decode rose from 347.823 to 389.908 s. Decode averaged 29.18 and 29.22 tok/s across requests (+0.13%). Individual differences ranged from −5.18% to +6.81%. The two repeats and short output length cannot establish zero regression for every decode workload. The first cold 4,096-token A1 was slow at 253.54 tok/s against 307.44 on A2. Both observations are included.

| Timed requests | Native A | Grouped B |
|---|---:|---:|
| Completed requests | 16 | 16 |
| Peak process RSS (KiB) | 19,905,636 | 19,913,332 |
| Peak memory in any scope (bytes) | 20,612,153,344 | 20,619,444,224 |
| Peak swap in any scope (bytes) | 0 | 0 |
| MoE calls | 8,001 | 8,716 |
| Completed kind 8 waves | 0 | 11,232 |
| CPU retries / wait failures / unpack failures | 0 / 0 / 0 | 0 / 0 / 0 |
| Expert uses on HMX | 324,081 | 323,920 |
| Zero-copy expert uses | 134,939 | 97,528 |
| Staged expert uses | 189,142 | 226,392 |

Every request made MoE calls and every B request completed grouped waves. Two waves can share a charged RPC. The per-request counts are differences of cumulative audit tallies. Expert uses and zero-copy counts are shutdown totals summed across servers, with staged uses calculated by subtraction. Scope peaks include the test driver. The CSV reports process and scope high-water marks through each request, so warm peaks include the cold run.

## Placement and cost

Both arms admitted 233/256 native experts per layer (16.44 GiB including 12 hot RPC slots per layer). B streamed layers 8–39 within DualPipe and kept LUT4 layers 0–7 native. One session used 31/32 FastRPC slots and a 128 MiB weight ring. A 64 MiB half holds 31 grouped experts before other wave limits. Neither arm allocated a duplicate mirror. The grouped host bank stayed inactive in all timed runs. Its cap is 1,024 MiB and it requires surplus after the full native footprint, DMA padding, rounding and the OS reserve. Emulation exercised direct staging, host-bank fills and cache hits.

B staged 19.69% more expert uses and made 8.94% more MoE calls for a similar number of HMX expert uses. The grouped format requires conversion of native weights and writes 2,121,728 bytes for each fresh pack. A faster packer still leaves substantial work compared with native hot slots. The measurements do not isolate UDMA time or HMX execution time inside the overlapped graph.

A separate 2,048-token `:fast` pair with `OXE_QWEN4_PROFILE=1` measured 74 calls per stage per request. On the warm request, launch took 530.072 ms longer and collection took 202.718 ms longer with streaming. These are host graph stage totals including waits, measured outside the ABBA sweep.

| Stage (ms) | A cold | B cold | A warm | B warm |
|---|---:|---:|---:|---:|
| `ffn_moe_launch` | 2,529.835 | 3,075.251 | 162.212 | 692.284 |
| `ffn_moe_hmx_collect` | 667.573 | 1,159.422 | 721.525 | 924.243 |

## Vocabulary quality and isolation

Run the release `qwen_grouped` example once under A and once under B, passing the first GGUF shard and both prompt ID files.

```sh
"$CARGO_TARGET_DIR/release/examples/qwen_grouped" "$MODEL" ids4096.json ids10357.json
```

For each length B ran strict, fast, turbo and a strict replay, resetting the context between passes on the same engine. The probe sets strict prefill controls and prepares the requested expert path just as the server does. The first row is the next-token distribution after the entire prompt. For the next 15 rows, feed the strict greedy IDs to both paths with each path's decode controls active. This isolates the same histories while including the requested decode policy in the later rows. KL is `D_KL(strict || candidate)` in nats, with finite checks and FP64 log-sum-exp over all 248,320 logits. Match counts use the greedy argmax on each common history.

| Tokens | Mode | First KL | Mean KL | Max KL | Match |
|---:|:---|---:|---:|---:|---:|
| 4,096 | `:fast` | 0.525952442 | 0.068124090 | 0.525952442 | 14/16 |
| 4,096 | `:turbo` | 0.525952442 | 0.080367120 | 0.525952442 | 13/16 |
| 10,357 | `:fast` | 0.149656580 | 0.175562812 | 1.364455807 | 14/16 |
| 10,357 | `:turbo` | 0.149656580 | 0.144039299 | 1.560869518 | 16/16 |

All four means exceed the 0.02-nat gate. Across 64 teacher-forced rows, mean KL was 0.117023330 and 57/64 argmax choices agreed (89.06%). In the separate timed free-running requests, B matched 104/256 positions against the corresponding native A1 and A2 matched 123/128 against A1. The 10,357-token cold native `:fast` A2 differed at five positions. Once greedy text diverges these positional comparisons use different histories.

Strict prefill retained the 2,048-token graph limit. For each length all three strict sequences (A, B before relaxed requests, B after both relaxed requests) gave identical full-logit digests. B issued zero additional kind 8 waves during strict. The table hashes the concatenation of 16 × 248,320 little-endian FP32 values for each prompt.

| Tokens | Strict SHA-256 |
|---:|---|
| 4,096 | `1f8409f71dadd60dab603f77a12d771fdce6c056728e9a84cf321e27ef4fa249` |
| 10,357 | `c0e1c3d42e60bef6676d7174f2f701993e0d07340fe293459956d35a42be195c` |

The arithmetic identity reported `w4a8_moe=0` for A and `w4a8_moe=grouped layers=ffffffff00 fast_only=1` for B. The mask also participates in state identity. Inside B, the existing fast and prefill taint boundaries protect strict reuse within one profile.

With prompt caching on, a fresh B server ran a 4,096-token relaxed request followed by a strict request on the same prompt plus the 16 generated IDs. After both `:fast` and `:turbo`, strict reused **0/4,112** tokens and logged no new grouped waves. Appending the next 16 IDs to the strict continuation gave **4,127/4,128** reused tokens as a positive control. An uncached replay of the 4,112-token input matched all 16 strict output IDs and the 16-row vocabulary digest in each case. A final uncached strict request on the original 4,096 tokens recovered the native digest above.

## Direct packing on Oryon

The Q4_K path reads the 8×8 native layout, finds the actual row peak from sub-block extrema, keeps the input nibbles and emits the Q7 coefficients and INT8 row correction. The Q5_K down path maps each 16-value group to four bits using a NEON lookup and fits an affine grid from integer reductions in one pass. It retains only a row of codes and coefficients. Gate and up use 32-value groups and 41,216 bytes per 32-row strip. Down uses 16-value groups and 12,544 bytes per strip. One full expert occupies 2,121,728 bytes.

The `moe_grouped` example used eight GGUF experts and eight fixed synthetic input rows per expert. The timed operation packs gate, up and down from native records on one CPU core, excluding initial GGUF repacking and RPC time. Each cell is the median of seven calls after one warmup. The two worst-row columns compare the resulting full HMX FFN output with independent FP32 dequantization, matrix products and SiLU. The last two columns compare direct with scalar fit over the same activations. The KL here uses softmax over the 2,048 FFN coordinates in the direction fit to direct. The model quality gate uses vocabulary logits separately.

| Layer | Fit µs | Direct µs | Speedup | Fit worst cosine | Direct worst cosine | Direct vs fit cosine | Mean KL (nats) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 15,195.983 | 1,916.881 | 7.93× | 0.997989683 | 0.997925756 | 0.999726892 | 0.000134146 |
| 16 | 15,150.201 | 1,888.755 | 8.02× | 0.997909329 | 0.997860008 | 0.999711470 | 0.000084026 |
| 24 | 15,156.607 | 1,943.443 | 7.80× | 0.997831789 | 0.997738727 | 0.999706849 | 0.000110215 |
| 39 | 15,156.191 | 1,879.798 | 8.06× | 0.997579326 | 0.997547812 | 0.999703276 | 0.000129027 |
| 11 | 15,164.264 | 1,800.474 | 8.42× | 0.997830438 | 0.997805051 | 0.999709299 | 0.000090137 |
| 19 | 15,151.191 | 1,825.162 | 8.30× | 0.997816829 | 0.997801445 | 0.999707179 | 0.000100855 |
| 30 | 15,153.014 | 1,803.182 | 8.40× | 0.997640837 | 0.997707575 | 0.999710002 | 0.002260696 |
| 36 | 15,170.045 | 1,901.152 | 7.98× | 0.997683984 | 0.997617680 | 0.999694188 | 0.000171453 |

The median across experts fell from 15,156.399 to 1,884.277 µs, an 8.04× speedup. The worst FP32 row cosine for coarse W4A8 was 0.948444963. For grouped weights the minimum direct-to-fit expert cosine was 0.999694188 and mean FFN KL over all 64 rows was 0.000385069 nats. The physical single-expert HMX call took 152.265 µs for fit and 152.110 µs for direct (median of eight medians, 21 repetitions per expert). These calls have prepacked weights and a single padded tile. They cannot predict multi-expert prefill speed.

The emulator produced a worst direct-to-FP32 row cosine of 0.997568535. Unit tests check exact packed bytes for both matrix shapes on representable Q4_K and Q5_K grids, including the INT8 correction. A full emulated FFN checks exact output halves on those grids. Arbitrary Q5_K weights undergo lossy conversion and the two fits can differ.

The table uses the original scalar packing arithmetic as the baseline. A second run after matching the scalar reference and emulator to HVX halfword wraparound measured 15,820.203 µs for fit and 1,681.073 µs for direct (9.41×). All eight direct-to-fit cosines, KL values and worst-row cosines agreed with the first run to the precision shown. The varying pack times are one reason to use the full server sweep for the default decision.

## Physical setup

Snapdragon X Plus, 32 GiB, Linux AArch64, Hexagon v73. Qwen4-35B-A3B-UD-Q4_K_S used the installed 592,796-byte v0.11.1 DSP skeleton. The host checked grouped capability and submitted kind 8 to the existing MoE operator. The 45 TOPS figure is the INT8 peak rating. All throughput below is measured on this workload.

The experiment used one release build of this branch based on `91ac265d`. Subsequent edits corrected the reported `cpu_tail_layers` count and matched scalar and emulator halfword overflow to HVX. They leave the timed device paths unchanged. A set `OXE_W4A8_GROUPED_PREFILL=0` and B set it to `1`. Both used `OXN_W4A8_MOE=off`, `OXE_NPU_STRICT=1`, `OXE_QWEN4_EXPERT_LIMIT_MIB=16880`, `OXE_TRIPLE_AUDIT=1`, `OXE_PREWARM=0` and `OXE_BATCH_MAX_SEQS=1`. Each server ran in its own scope with `MemoryMax=25G` and `MemorySwapMax=0`.

```sh
cargo build --locked --release -p oxn --example moe_grouped --features device
cargo build --locked --release -p server --bin oxe-server --example qwen_grouped --features flash-npu,npu-device
taskset -c 6 "$CARGO_TARGET_DIR/release/examples/moe_grouped" "$MODEL"
"$CARGO_TARGET_DIR/release/oxe-server" --engine qwen4 --model "$MODEL" --alias lab \
  --host 127.0.0.1 --port "$PORT" --ctx-size 12288 --ubatch-size 2048 \
  --threads 6 --threads-batch 7 --oxe-npu-prefill device --spec-type none \
  --no-idle-reprefill --prompt-cache off --echo off
```

Use the first GGUF shard as `MODEL` and an unused local port as `PORT`. For each prompt length and mode, launch fresh processes in A1, B1, B2, A2 order. Send two identical `/completion` requests per process with temperature 0, seed 1234, `n_predict=16`, `ignore_eos=true`, `speculative=false`, `return_tokens=true`, `cache_prompt=false` and the indicated `oxe_mode`. Cold and warm refer to expert slots on the first and second request. No system page-cache flush. Each request evaluated the whole prompt. Profiling was off during ABBA.

The prompt follows the [Track A procedure](V012-MOE-TRACK-A-X-PLUS.md) with both documents pinned to `91ac265d`. Concatenate `docs/CPU-TARGET-AND-PLACEMENT.md` and the first 55,000 characters of `docs/ENVIRONMENT.md`. Encode without adding or parsing special tokens. Truncate the body IDs to fit the separately encoded suffix `\nWrite a detailed summary of the above technical document.\nSummary:\n`. Append the suffix IDs. SHA-256 of the compact JSON arrays without a trailing newline is given below.

| Tokens | SHA-256 |
|---:|---|
| 4,096 | `44ad0d106b3678a5f06b81664beeb2cc19f3b3705fc0a304d61e088890e88182` |
| 10,357 | `5a5149b1b37018d4668bcb906c38dca0b64b8de3371e72cd764e27f9d7f2700c` |
