# Magic 2 · CPU and Hexagon prefill on Snapdragon X Elite

14 December 2026 · Linux AArch64 · X1E80100 · 12 Oryon cores · 32 GiB ·
2 GiB CMA · Hexagon v73 · experimental builds from `371b6a4`.

**Keep the current defaults.** With the existing opt-in doorbell and
full passes disabled, plain MiniCPM5 exceeded 1,000 tok/s on both 2,129-token
trials. The benefit did not hold across longer prompts and draft decoding.
Prewarmed Qwen4 peaked at 345.90 tok/s. Neither new scheduling trial nor
the DSP trial cleared all gates. No inference code changed.

## Where the time goes

The DSP dequantization counter cannot be interpreted as a percentage of
time spent unpacking weights. In `oxn_moe_ffn.c`, the projection loop
submits dequantization of the next strip before HMX reads the current one.
It can also prepare the first strip of the next projection or expert on
the last multiply. The counter includes the initial fill, exposed worker
joins, activation repacking and SwiGLU. A worker can do several of those
jobs before the join. Dense GEMM also pipelines weights when VTCM permits.
A high counter can reflect a slow worker at a join even if most conversion
ran under HMX.

Qwen4 already staggers attention and FFN across two slices after the PLE
layers in `flash_graph.cpp`. The second half-step pairs B's FFN with A's
attention in the next layer. Serial dependencies remain within a slice.
CPU barrier samples alone do not distinguish a load imbalance from a
necessary wait for device results.

## Experiments

* The DSP trial changed only `moe_deq_chunk` in a private source copy.
  For totals divisible by four and at least 16, claim a quarter of the
  work per atomic increment. Otherwise keep the existing 1/2/4 policy.
  This trades fewer atomic updates for less work stealing.
* The host trial used a 9/16 first slice rounded down to 32 tokens for
  Qwen4 ubatches of at least 1,024. The second slice attends to longer
  histories. The default splits at half rounded down to 32.
* For MiniCPM5 paired passes, the host trial skipped CPU tail work
  between packing the first and second banks. After submitting both it
  budgeted two CPU chunks together. Unpaired waves kept their schedule.
  Separately, a placement trial requested 98% NPU MoE. Moving an expert
  between arithmetic paths requires its own parity check.

## Reproduction

Built the server with `FASTRPC_INC=/usr/include/fastrpc cargo build --locked
--release -p server --features flash-npu-device`. Built both images with
`npu/oxn/dsp/build.sh`, SDK 6.7.0.0 and Hexagon Clang 21.0.04 under
x86-64 emulation. Selected private images through `DSP_LIBRARY_PATH`.
The installed skeleton stayed in place.

The linked audit used SDK `hexagon-llvm-objdump -d --mcpu=hexagonv73
--mattr=+hvxv73,+hvx-length128b,+hmx` and a scratch copy of
`open_abi/audit.py`. SDK Clang outlined `oxn_native_q3_tile_hvx` and
`oxn_native_q4_tile_hvx`. After checking the two calls from
`native_dequant_worker`, I added those exact names to the worker regex
in that copy. Both images passed with **102 T0 symbols and zero HVX**,
13 activation/weight pairs and seven clears. The unmodified open-toolchain
audit stops at the first unclassified helper on the SDK baseline.

| Private artifact | SHA-256 |
| --- | --- |
| Server | `130d9ef9b8ad0edb84ec6618e778f23de113848b05dbd204d69f55226c03f958` |
| Host trial | `deaf27902abc1e08216dfcc545db774b0c96b0b94ae36241ff4d0cf320aa8e61` |
| v73 | `00894c879fe18f9164004d7efd7a0a5dd087c74136a58e7bb3ad8a5fd87e6232` |
| v73 chunk trial | `acc663e79bb77bc76f02af7f5ac9419fc00afa33b6b7252dbd79b040eb549e4d` |

Used the [Wave 23 source](WAVE23-DOORBELL-LIVE-AND-HEXAGON-ASM.md)
and [Wave 20 prompt recipe](X-PLUS-WAVE20-DSP-PINGPONG.md) including
the offset for 4,064. One server per run under `MemorySwapMax=0`.
MiniCPM5 ran short then long. Each request used token IDs, no prompt
reuse, strict greedy, ignore EOS, 17 predictions, context 8,192, no
checkpoints or idle reprefill, one sequence and device prefill. Ubatch
4,096 except Qwen4 at 2,048. Depth seven for draft runs. Triple silicon
off, strict NPU on, W8A8 off, W4A8 MoE on for MiniCPM5. Audit enabled
throughout, so rates include full row collection and hashing.

The [measurement file](MAGIC2-OVERLAPPED-NPU-PREFILL.json) lists runs
in order. Initial letters m, q and n denote MiniCPM5-15B-A2.5B Q4_K_M,
Qwen4-35B-A3B UD-Q4_K_S and Nanbeige4.3-3B Q6_K. Uppercase M adds
DSpark and Q adds DFlash2 BF16. The second letter identifies FastRPC
(b), doorbell (d), the DSP chunk trial (s), full passes (p) or the host
trial with full passes (h). Full passes were explicitly off for b/d/s.
The trace pilot included concurrent compilation and tests and is excluded
from speed comparisons. Its c arm changed only the requested expert share
relative to b. The first b pilot had just 59 hot slots per layer. The d
and c pilots both had 161. Only c changed both hashes on both prompts.

## Scheduling and DSP results

| Full passes, plain | Stock prefill | Trial prefill | Stock decode | Trial decode | Logits |
| --- | ---: | ---: | ---: | ---: | --- |
| MiniCPM5 2,129 | 983.19 | 912.68 | 43.19 | 42.32 | exact |
| MiniCPM5 4,064 | 812.01 | 763.87 | 49.67 | 50.29 | exact |
| Qwen4 5,548 | 266.39 | 250.04 | 27.56 | 27.95 | changed |

The Qwen4 split preserved all output IDs, but the row digest changed
from `053e3589…` to `389fadbd…`. The routed expert count changed from
13,004 to 13,011 and zero-copy visits from 5,882 to 5,488. This test
does not isolate the first differing operation.

For Qwen4 without expert prewarm, the larger DSP work claims moved
dequantization from 3,226,569,590 to 3,227,181,226 cycles. HMX moved
from 2,533,764,918 to 2,533,778,272. Both reported 557 MoE calls and
13,004 expert visits. The slight throughput change (239.45 to 245.21
tok/s) has no corresponding reduction in worker stalls. With the doorbell
the host GEMM timer fell from 4.923 to 4.749 s, but device time only
fell from 4.505 to 4.499 s. Timers overlap CPU work.

## Doorbell comparison

Rates in tok/s, shown in the same column order regardless of run order.
The repeat reversed the order for each MiniCPM5 and Nanbeige pair.
All MiniCPM5 rows here used 161 hot slots per layer. Qwen4 had space for
256 experts per layer. Only the three runs marked warm waited for all
40 layers to finish prewarming. No prompt KV was reused.

| Workload | Order | FastRPC prefill | Doorbell prefill | FastRPC decode | Doorbell decode |
| --- | --- | ---: | ---: | ---: | ---: |
| MiniCPM5 2,129 | b → d | 883.84 | 1086.36 | 43.40 | 43.27 |
| MiniCPM5 2,129 | d → b | 1000.12 | 1076.19 | 42.15 | 41.96 |
| MiniCPM5 4,064 | b → d | 790.38 | 833.98 | 50.71 | 50.60 |
| MiniCPM5 4,064 | d → b | 836.98 | 828.25 | 49.13 | 50.14 |
| MiniCPM5 DSpark 2,129 | d → b | 860.61 | 966.11 | 47.78 | 36.62 |
| MiniCPM5 DSpark 2,129 | b → d | 818.95 | 1006.62 | 49.38 | 56.73 |
| MiniCPM5 DSpark 4,064 | d → b | 735.47 | 705.60 | 48.17 | 44.88 |
| MiniCPM5 DSpark 4,064 | b → d | 779.21 | 774.55 | 48.18 | 42.93 |
| Qwen4 5,548 | b → d | 239.45 | 254.04 | 27.60 | 28.13 |
| Qwen4 5,548 warm | d → b | 328.15 | 345.90 | 27.92 | 25.84 |
| Qwen4 DFlash2 5,548 | d → b | 246.65 | 255.11 | 42.27 | 39.83 |
| Nanbeige 2,414 | b → d | 477.40 | 520.00 | 15.01 | 14.77 |
| Nanbeige 2,414 | d → b | 496.73 | 499.77 | 14.43 | 14.71 |

Every doorbell comparison matched both SHA-256 digests. The hashes cover
17 complete prediction rows (little-endian f32) and 17 output IDs
(little-endian u32). They establish zero ULP on those rows only.
The trace placement trial and the asymmetric slice were the only
mismatches across 40 requests. Draft counts varied, including just one
DSpark proposal in the first short doorbell run. These short decodes
cannot establish sustained decode parity. No doorbell default change
is justified by the two short plain prefill wins.

With expert prewarm the chunk trial reached 334.00 tok/s prefill and
28.70 decode. Its 3,227,319,227 dequantization cycles again exceeded
the control's 3,226,297,487. Total device cycles also rose in both
orders. With one pair per cache state and no measured kernel gain, keep
work stealing unchanged.

## Resource checks

Across the 34 non-pilot requests the median local HTTP elapsed time
minus reported prefill and prediction time was 2.11 ms. Two exceeded
3 ms (4.09 and 7.13 ms). This measures nonstreaming completion with
pretokenized inputs. Peak process VmHWM reached 22,306,616 KiB on
Qwen4 with DFlash2 and excludes separate driver allocations.

All 27 servers exited zero after SIGTERM. Available CMA pages returned
to 506,640 after every process. The installed DSP matched its backup
byte for byte. The restored service returned HTTP 200 on port 8090.
Its CPUUsageNSec stayed unchanged for five seconds without a loaded model.
