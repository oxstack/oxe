# v0.9.0 preview — Qwen4 GSQ-RCO Q3_K_XXS on Snapdragon X Elite

On [be6f9f50](https://github.com/oxstack/oxe/commit/be6f9f50db03cedba5461592828f5361c35989e3), strict native MTP decoded code at **14.80 tok/s** under a 16 GiB cap and **65.46 tok/s** with all 256 experts resident. The first code requests reached 9.28 and 36.88 tok/s respectively. Repeating a prompt can improve speculative reuse even with zero cached KV tokens.

[Raw samples, executable hashes, deltas and replay fingerprints](V090-XELITE-Q3K-XXS-REBENCH.json) cover a 12-core Snapdragon X Elite X1E-80-100, Linux aarch64, 32 GiB installed. The 16 GiB result is a service limit on that host. Both configurations used the read-only ISTA-DASLab 14.46 GB first shard, existing R4 sidecar and the IQ4_NL n-gram table from [#242](V090-GSQ-RCO-AND-16GB-QWEN4.md). The published BF16 table was outside this test.

## The original #242 workload

The archived XXS results were **4.17 plain and 10.27 MTP** on two requests during concurrent builds. The 24.13 MTP figure belongs to UD-Q4_K_S. The new runs used three requests per fresh server, with builds and tests finished. The live control is [e61d1981](https://github.com/oxstack/oxe/commit/e61d1981609c7db7fa2c688b5a1851faf2997e09).

| 16 GiB | Live control → main prefill | Live control → main decode | Decode vs live | Decode vs archived | Main wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 19.23 → 21.16 | 8.70 → 8.30 | −4.62% | +99.06% | 6.13 s |
| MTP 3 | 16.83 → 18.13 | 17.19 → 17.25 | +0.36% | +67.93% | 4.09 s |

These are median tok/s for the original greedy chat prompt, 45 tokens in and 32 out, context 4,096 and prompt caching off. All 12 replies matched the archived content SHA-256. Queue, rendering and tokenization together took at most 0.561 ms per request. The large historical differences cannot be attributed to Q2 kernels.

## Extended workload

Each cell shows **control → main**, median tok/s over three passes including the first. The 4K column measures whole-prompt prefill. Other columns measure decode. RSS is main's peak process VmHWM in GiB.

| Limit and mode | 4K | Prose | Code | Edit | Warm edit | Sampled | RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 GiB plain | 134.69 → 135.63 | 9.13 → 9.47 | 6.71 → 6.81 | 7.92 → 8.48 | 11.57 → 13.25 | 6.86 → 6.95 | 6.35 |
| 16 GiB MTP 3 | 137.51 → 141.08 | 10.55 → 12.14 | 14.87 → 14.80 | 16.21 → 16.64 | 19.07 → 22.35 | 11.96 → 11.62 | 7.20 |
| 32 GiB plain | 176.71 → 180.53 | 26.73 → 27.12 | 26.31 → 26.33 | 26.53 → 26.94 | 26.94 → 26.55 | 26.08 → 26.63 | 12.77 |
| 32 GiB MTP 3 | 161.45 → 157.05 | 56.53 → 29.52 | 56.30 → 65.46 | 21.47 → 65.99 | 20.74 → 42.48 | 58.29 → 47.17 | 13.68 |

**16 GiB control.** The older MTP server exhausted a 76-slot layer pool on the first code request. Its incomplete group is excluded. Both rows use main with grouped Q2 dispatch as control. To reproduce it, remove lines 16242–16268 from [flash_graph.cpp](https://github.com/oxstack/oxe/blob/be6f9f50db03cedba5461592828f5361c35989e3/crates/qwen4exp/csrc/flash_graph.cpp#L16239-L16273) in a private build so Linux AArch64 calls `fg_q2_grouped` directly. The older plain run also completed and appears in the JSON. Main's MTP warm edit improved 17.23% over grouped, while code fell 0.50% and sampled fell 2.79%.

**32 GiB control.** Both rows compare e61d1981 with main. These revisions also differ in speculation, sampling and admission. MTP edit rose 207.40%, while prose fell 47.78% and sampled fell 19.08%. Main's three prose rates were 29.52, 57.02 and 24.64 tok/s. This small sequential comparison cannot establish a general speedup or isolate a single kernel.

### Reproduction and resource checks

- Build with `cargo build --locked --release -p server --features flash --bin oxe-server`. Use CPU prefill as in #242. For 16 GiB only, build with `T2B_BENCH=10` for the 86-slot budget before weighting and ten-row verification cap. Logs confirmed a 3.30 GiB arena with a 76/256 minimum. Automatic sizing at 32 GiB admitted 256/256 across all 40 layers in 9.82 GiB.
- Run one server per group under `MemoryMax=16G` or `32G` and `MemorySwapMax=0`. Set `OXE_PREWARM=1`, `OXE_BATCH_MAX_SEQS=1` and `OXE_DSPARK_SAM=1`. Use `--alias lab --engine qwen4 --ubatch-size 512 --no-idle-reprefill --reasoning off` and either `--spec-type none` or `--spec-type mtp --draft 3`. Wait six seconds after health readiness. Shut down with SIGTERM.
- For the extension use context 4,608 and [mtp_replay.py](https://github.com/oxstack/oxe/blob/be6f9f50db03cedba5461592828f5361c35989e3/tools/lab/snapdragon/mtp_replay.py) with only the 16,384 case omitted. Keep one session, prime once, then run 4,096 → 8, prose 12 → 96, code 15 → 96, edit 828 → 96 twice and sampled prose 12 → 96. Only warm edit reused KV, all 828 tokens. Sampling used temperature 0.6, seed 42, top-k 32 and top-p 0.9. Other cases were greedy.
- Every completed timing group recorded **0 B VmSwap, 0 B cgroup swap peak and 0.00% idle CPU**. Idle means zero server user plus system ticks over five seconds after a two-second pause. Host swap settings stayed unchanged.

## Exactness

All 27 outputs per extended case matched in token IDs and UTF-8 across nine completed groups, including all seeded repeats. This checks this seed and schedule. It cannot establish distributional equivalence.

For an independent numerical check, run the [#257 full-row test](https://github.com/oxstack/oxe/blob/be6f9f50db03cedba5461592828f5361c35989e3/crates/server/src/tests_qwen4_strict_gate.rs#L224-L299) on main in a private checkout with the device argument set to `None` and the NPU-call assertion removed. Use `cargo test --locked -p server --features flash-npu --lib native_mtp_full_row_replay -- --ignored --nocapture` with CPU execution, prewarming and the same service limits. Leave the expert ceiling unset for full residency and set `OXE_QWEN4_EXPERT_LIMIT_MIB` to 3380 and 3420 in separate constrained processes.

The prefill fingerprint after reset, compact state and all 39 finite FP32 rows matched at **0 ULP** across 76, 77 and 256 minimum slots. Each row covers 248,320 logits. The test prefills 4,096 tokens twice, verifies widths 2, 4, 8 and 25, commits all but the last lane and checks argmax replay and filtered sampling distributions including discarded rows. The numerical result applies to those windows.

## Where time went

The first shard contains 911 tensors. Of 120 routed tensors, 87 use Q2_K, 24 Q2_0, eight Q3_K and one Q4_K. The remaining tensors include 360 Q8_0, 335 F32, 78 BF16, 17 Q4_K and one Q5_K. No Q6_K tensors appeared.

Separate main MTP profiles used one short replay pass, including the prime and excluding 4K. Linux perf sampled user CPU at 199 Hz across server threads. The JSON gives symbol patterns and counts. These shares include spinning and omit blocked time. Shared routines prevent an exact split by weight type.

| Selected symbols | 16 GiB, 66,899 samples | 32 GiB, 34,162 samples |
| --- | ---: | ---: |
| Pool and fusion barriers | 34.47% | 25.37% |
| I/O worker | 19.93% | 0.00% |
| Q8_0 dense kernels | 13.33% | 22.44% |
| Q2 fixed-width dispatcher including Q2_K | 3.87% | 6.71% |
| Q2_0 assembly | 1.30% | 2.50% |
| Grouped Q2 | 4.93% | 10.20% |
| Q3 / Q4 / Q5 kernel subsets | 0.51 / 0.23 / 2.52% | 0.83 / 0.43 / 4.34% |

Constrained MTP code requests incurred a median 6.32 GB of process storage reads compared with 32 KiB resident. The constrained run also marked 8.39 GB of 11.02 GB of speculative expert traffic wasted. Engine counters count logical slot traffic separately from process storage reads. The grouped Q2 path remains active for wider batches, but the profile alone cannot predict the effect of splitting them. No candidate demonstrated a repeatable interleaved win with cross-model parity and UD-Q4_K_S regression coverage. Engine defaults are unchanged.
