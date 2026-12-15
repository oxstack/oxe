# Wave 20 on Snapdragon X Plus 8c

14 December 2026 · Hexagon v73 · strict greedy decoding · preview

**Keep the three-pass W8A8 combine change.** Nanbeige rose from 185.76 to 359.92 tok/s (+93.76%) over 2,414 prompt tokens. Audit DSP time fell from 11,783 to 4,478 ms. Audit HMX share increased from 16.1% to 42.6% of reported cycles, short of continuous HMX execution. Timing VmHWM was 6,689,828 → 6,678,264 KiB. The new code runs whenever three-pass W8A8 is selected. Format defaults, weights, KV policy and decoding are unchanged.

**No demonstrated MiniCPM5 or Qwen4 speedup.** The selected image retains the existing W4A8 and W8 paths. MiniCPM5 timing was mixed and missed 1,100 tok/s. The short timing result was 11.5% slower. Its audit went the other way. Both audits had 126 hot slots per layer with 9,262 of 10,011 expert visits zero-copy. Both timing runs had 161 hot slots per layer. A single pair per order is insufficient to attribute those changes to the DSP.

Qwen4 minimum residency was 223 → 227 of 256 experts in audit and 226 → 224 in timing. Total DSP cycles moved less than 0.1%. All four selected pairs reproduced the [Wave 15 reference hashes](X-PLUS-WAVE18-19-DSP-TRIPLE-LIVE.json).

## Whole-prompt prefill, tok/s

Each workload ran in fresh processes in order 15 → 20 with audit, then 20 → 15 with audit disabled. Both columns display 15 → 20. Change uses unrounded timing results. Every pair matched at 0 ULP across nine complete prediction rows and returned identical output IDs. The last column shows the start of the common logit hash.

| Model | Input | Audit | Timing | Change | SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | --- |
| Nanbeige W8A8 | 2414 | 185.28 → 367.55 | 185.76 → 359.92 | +93.76% | `25beb99901224cb6` |
| MiniCPM5 W4A8 | 2129 | 389.25 → 401.97 | 757.86 → 670.45 | -11.53% | `118565aec13f4ae1` |
| MiniCPM5 W4A8 | 4064 | 458.82 → 447.57 | 483.93 → 494.20 | +2.12% | `3f3f732e6c66a5f6` |
| Qwen4 W8 | 5548 | 183.92 → 183.51 | 201.92 → 199.00 | -1.45% | `6dfc54898533b4a3` |

## DSP cycles in millions, Wave 15 → Wave 20

Sum of successful per-request device returns, including routed MoE and attention. For Nanbeige deq includes activation prep and exposed combine or worker joins. For the other models the field includes expansion and other HVX work. Wait counts DMA waits. Overlap and unclassified work prevent adding these fields to recover total latency. These are audit counters.

| Input | Total | HMX | Deq incl. prep/combine | Wait |
| ---: | ---: | ---: | ---: | ---: |
| 2414 | 16513.84 → 6274.20 | 2657.25 → 2674.24 | 13520.41 → 3263.91 | 46.16 → 44.05 |
| 2129 | 1567.33 → 1577.11 | 788.58 → 789.38 | 479.09 → 488.41 | 41.53 → 41.77 |
| 4064 | 3344.70 → 3353.90 | 1567.08 → 1567.65 | 1119.23 → 1129.24 | 85.46 → 85.07 |
| 5548 | 10923.73 → 10931.90 | 3824.75 → 3824.56 | 6082.82 → 6088.86 | 390.91 → 394.01 |

## What changed

The [Wave 18/19](X-PLUS-WAVE18-19-DSP-TRIPLE-LIVE.md) 156,296-cycle figure came from a synthetic **W8A8** pair with T=96, K=128 and FF=640. It does not measure nibble expansion in MiniCPM5. The new private pair reported 67,935 and 68,794 exposed HVX cycles against 48,559 and 49,294 HMX cycles. Both comparisons against mapped operations passed. There is still a bubble.

Each W4A8 record already pairs low and high nibbles in HMX vector order. Four workers can unpack the inactive weight bank while T0 runs HMX on the active bank. Source strips and output buffers alternate, with three scale slots covering previous, current and next. No additional rpcmem copy, new format or larger VTCM allocation is needed.

The W8A8 row-outer path also has alternating output slots. Prep already combines quantization with HMX packing. The pool stays active and spins between jobs. On a dedicated four-worker run the next HMX step executes before the previous combine joins. The join timer therefore measures only the remaining stall.

### Nanbeige diagnosis

Private diagnostic builds of the base source and the vector-scale candidate repurposed the W8A8 steps field to sum the two activation prep intervals. Each interval used the same cycle delta charged to deq. The standalone column field also recorded the path and slot count. The 88 direct calls showed row-outer execution and four slots. The 174 batches report aggregate counters. Exclude the 44 attention calls from the split below. Temporary host logging captured successful device returns by operation before aggregation. Compilers were active during these two probes. Use the isolated runs above for throughput.

| DSP cycles, billions | Base probe | Vector-scale probe |
| --- | ---: | ---: |
| HMX | 2.529 | 2.546 |
| Activation prep incl. join | 0.918 | 0.917 |
| Exposed combine incl. join | 12.302 | 2.055 |
| DMA waits | 0.040 | 0.041 |

The dominant cost was the three-pass combine. The original loop issued four scalar VTCM reads for each group of four rows, then splatted the scales. The worker now loads 32 aligned scales at once and uses `vdelta` to broadcast the four IEEE f32 bit patterns. It XORs the byte offset of the selected word with the destination word offsets. This preserves the sf rounding after multiplying activation and weight scales, qf32 accumulation order and final FP16 conversion. The unpack interleaves each unsigned low halfword with its sign-extended high byte to reconstruct a signed 24-bit dot. The linked combine function has no vector stack accesses.

A single T=96, K=O=768, K-block=256 three-pass device sample charged 124,108 exposed cycles on the base probe, 122,363 with the shorter unpack and 48,559 after adding vector broadcasts. The separate scheduling trial measured 49,179. These samples distinguish the two changes but do not isolate instruction latency or worker wakeup time.

### Rejected scheduling trial

Tried splitting complete W4A8 column groups round-robin across four dedicated workers, and W8 dense expansion into four contiguous tile ranges. Retained the dynamic cursor for uneven work and T0 participation. Both changes used existing ping-pong buffers. Neither is in the selected image.

* On MiniCPM5 the two audits had 161 hot slots per layer and all 10,080 expert visits were zero-copy. Routed cycles increased from 856.0 to 874.0 million at 2129 and from 1,662.3 to 1,686.0 million at 4064. The 390 → 609 tok/s short timing pair had 126 → 161 slots. It cannot establish a speedup. This initial trial used characters 0 through 19,999 for 4064. The selected pair uses the [Wave 3](../../tools/lab/wave3_http.py) long offset instead.
* At Qwen4 5548 the 543 dense GEMMs charged 11.51 → 12.02 million exposed dequant cycles. HC chain and routed MoE together charged about 6 billion deq cycles, including activation functions and worker waits. The 181.27 → 186.99 timing pair also changed minimum residency from 227 to 232 of 256 experts. There was no comparable three-pass row-scale load to remove here.
* Nanbeige with this trial reached 343.25 versus 182.75 tok/s on Wave 15 in the reverse-order timing pair. The isolated three-pass change in the selected image uses the same compiled W8A8 object.

## Reproduction and limits

Base `8cf2acba5f9366f22724c109133a1eb272471d75`. Linux AArch64, the X Plus mini PC, X1P42100, 32 GiB, schedutil, v73. Built the server with `FASTRPC_INC=/usr/include/fastrpc cargo build --locked --release -p server --features flash,flash-npu-device`. The same temporary diagnostic host served both arms. It logged DSP counters only during audit. Each process ran alone with the service stopped, in a user scope with MemorySwapMax=0. FastRPC searched the selected directory first, followed by the v73 system shell directory. An inotify open event checked the selected image on every launch.

Used the Wave 18/19 source recipe, strict greedy, no prompt caching, nine outputs ignoring EOS, depth seven, context 8192, one sequence, no checkpoints or idle reprefill. Device prefill, NPU strict, triple off, prewarm off and Wave 16 passes off on both images. Ubatch 4096 except Qwen4 at 2048. MiniCPM5 short then long in each process. Tokenize with special tokens the string `Example {n} from a Rust HTTP server. Continue the source.\n` plus 32,000 characters of `crates/server/src/service.rs` starting at character 0 (20,000 for 4064), then take the first n IDs.

* n uses Nanbeige4.3-3B Q6_K and DFlash2 Q4_K_M with `OXN_W8A8=auto`.
* m uses MiniCPM5-15B-A2.5B Q4_K_M and DSpark with dense W8 and `OXN_W4A8_MOE=1`.
* q uses Qwen4-35B-A3B UD-Q4_K_S and DFlash2 BF16 with W8. W8A8 was off for m and q.

The selected, scheduling_trial and probes groups in the [measurements](X-PLUS-WAVE20-DSP-PINGPONG.json) use a for audit, t for timing. MiniCPM5 profile counts are cumulative across the two requests. Each cycle array contains call count, total cycles, HMX, deq and DMA wait. Per-request counters can overlap host work. VmHWM excludes separate driver allocations. HTTP residual is client elapsed minus prompt and predicted time. Audit SHA-256 covers nine full little-endian f32 prediction rows. Token SHA-256 covers nine little-endian u32 IDs. Compare only within each format. Strict decoding does not make W4A8, W8A8 and W8 numerically interchangeable.

Built privately with `npu/oxn/dsp/build.sh --sdk "$HOME/.local/opt/qualcomm/Hexagon_SDK" --out "$scratch"`, SDK 6.7.0.0, Clang 21.0.04 under x86_64 emulation. Linked-image check with `hexagon-llvm-objdump -d --mcpu=hexagonv73 --mattr=+hvxv73,+hvx-length128b,+hmx` found zero vector register, predicate or vmem hits in 44 entry and driver symbols including invoke, all 16 `op_*` handlers, six locked dispatchers, HMX dot drivers, MoE projections, HC chain and attention. The two undecoded words were zeros in `oxn_dmatest` and `push`. Wave 11, 13A, 16 and 18 live device tests passed.

| v73 image | SHA-256 |
| --- | --- |
| Installed Wave 15 | `8b7df24c80aed284657c118b172e43bce1c922420b83b533ca63075ba247d7a1` |
| Wave 20 | `8998d625dbd42a83c10b0bf90b37784489d877bb571684cfd37e224ad09536e3` |
| Scheduling trial | `0a98477c03f3469053f9143cda173b5b8b7d9e118512864544ea0fcaaab7530f` |
| Base probe | `8264636a95174b9bb29e8fde02421a48d863cb3896dd57d01dcf19a32ddbe176` |
| Vector-scale probe | `792edeace4f136c6278d5952221d1b20acd3692e483902007b0e4353cd81fe10` |
| Clean rebuild | `4fbe6a977e8984c5e44c28484d1a544a63dcc14ea7cc0892820dcce169ad8531` |

The tested image came from a private incremental link. A full build from the selected sources reproduced all ten objects and the linked `.rodata` byte for byte. Whole ELF hashes vary. The linker records paths in `.comment` and assigned different PLT slots even on a second link in the same directory. The clean rebuild passed the same driver check. Its entire `.text` disassembly matched the tested image after replacing PLT target addresses and instruction encodings at those sites with the resolved symbol names.
