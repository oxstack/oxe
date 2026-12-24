# V0910 F2 Wave 23 on Snapdragon X Elite

The experimental build regressed strict and turbo prefill and warm edits. It failed the free CMA gate. Only the field-borrow fix from #713 remains in code. These diagnostic results do not qualify for publication as release benchmarks.

## What ran

A used `e740fc04` with the Qwen4 winner borrow fix in `d27c861f`. B added a single-entry SPSC handoff for dense jobs and completions during automatic streams, pinned the RPC worker to CPU 0, polled with yield, and cached up to 96 dense descriptor lists on that worker with activation slot and offset patching. The routed MoE queue retained its lock and bank merging. The two changes were measured together. B also allowed fully resident Qwen4 to request the prefill stream. Both builds used offline locked release settings with `flash,flash-npu-device`.

The installed v73 skeleton reported capabilities `0x3fffffff`. At 2,048 rows MiniCPM5 already requests the mapped doorbell in A. The comparison does not measure a switch from one synchronous invoke per operation to the ring. It retains the existing DualPipe banks and fused attention/output and SwiGLU/down paths. No new cross-chunk banks, persistent KV or three-way decode were validated.

## MiniCPM5-15B-A2.5B Q4_K_M with DSpark depth 7

Linux AArch64, 32 GiB, 16,384 context, 2,048 microbatch. Decode and prefill used 11 cores in order 11,1,5,9,2,6,10,3,7,8,4. Each arm used a fresh process. W8 strict ran separately. W4A8 MoE with HMX-only attention ran fast then turbo in one process with 4,347/4,347 hot slots. Each prompt used 4,096 uncached tokens and generated 16. The input was the first 4,080 and final 16 chat-template tokens of a user message containing the decimal value 4096 plus the zero-based mode index, followed by the first 35,000 characters of `crates/server/src/workspace_sam.rs` at the baseline.

Separate strict processes ran prose, code, cold edit and warm edit in that order. Prose asked for a detailed explanation of virtual memory. Code requested a thread-safe Rust LRU cache and tests. Edits requested a first-comment change to the first 3,100 characters of the same source. Input lengths were 34, 42, 939 and 939. Only the warm edit reused tokens, all 939. Output lengths were 128, 160, 192 and 192. Temperature was zero, repeat penalty one and thinking off.

The first three rows measure prompt tok/s. The rest measure generation tok/s. Means and changes use unrounded observations. The wide spread on prose and warm edits precludes attributing decode gains to this prefill experiment.

| Workload | A1 | B1 | B2 | A2 | A mean | B mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| strict-4096 | 681.92 | 621.22 | 659.12 | 688.24 | 685.08 | 640.17 | -6.56% |
| fast-4096 | 867.65 | 834.84 | 865.30 | 829.73 | 848.69 | 850.07 | +0.16% |
| turbo-4096 | 923.83 | 923.28 | 917.21 | 962.14 | 942.98 | 920.24 | -2.41% |
| prose | 41.32 | 56.61 | 57.40 | 59.04 | 50.18 | 57.01 | +13.61% |
| code | 55.23 | 67.37 | 64.55 | 57.53 | 56.38 | 65.96 | +16.99% |
| cold | 200.13 | 198.30 | 189.86 | 179.95 | 190.04 | 194.08 | +2.13% |
| warm | 180.21 | 217.28 | 145.18 | 217.13 | 198.67 | 181.23 | -8.78% |

Each arm matched a separate plain greedy W8 control on all 688 strict output IDs across the five prompts. Fast and turbo outputs also matched across arms within each mode. This comparison covers only those prompts.

## Scope safety

Each server ran with `OXN_ATTENDED=1` in its own user scope with `MemoryMax=26G` and `MemorySwapMax=0`. Each exited with status zero after SIGTERM and reported zero bytes in `memory.swap.peak`. The table gives system-wide `CmaFree` in KiB before launch and two seconds after exit. Only one of twelve timed scopes returned the exact starting value. The server logged DMA release, but the changing counter cannot establish zero net CMA loss.

| Scope | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| W8 | 1932340 → 1969216 | 1969216 → 1979456 | 1979456 → 1979456 | 1979456 → 1979424 |
| W4A8 | 1979456 → 1596112 | 1694140 → 1934444 | 1942948 → 1803356 | 1844512 → 1922100 |
| Decode | 1926176 → 1722404 | 1726360 → 1656896 | 1662184 → 1759832 | 1779388 → 1599368 |

The plain control recorded 1611192 → 1977408 KiB. Two excluded setup runs recorded 1851948 → 1851400 KiB with CPU fallback and 1851400 → 769368 KiB with live W4A8 while the candidate compiled. Subsequent launches required device initialization.

## Qwen4-35B-A3B UD-Q4_K_S

The baseline loaded 336 W8 dense projections on Hexagon. No admission met the required 256 experts per layer. Each process was stopped before timing prompts. No 4K or 8K comparison qualified.

| Context | Microbatch | MTP | Checkpoints | Minimum resident | Free CMA before → after (KiB) |
|---:|---:|---|---:|---:|---:|
| 16384 | 2048 | 5 | 2 | 239/256 | 1080652 → 1979456 |
| 8704 | 2048 | off | 0 | 246/256 | 1979424 → 1922080 |
| 8704 | 1024 | off | 0 | 252/256 | 1977408 → 1977408 |
| 8256 | 512 | off | 0 | 248/256 | 1981504 → 1770560 |

The proposed 240 MiB reduction assumes four full-prefix dense copies. In `flash_graph.cpp`, `IDX_TOP_K` is 2048 and `fg_npu_qsa_try_dispatch` requires every selected row to cover its entire causal prefix. Sparse later chunks fail that check. The single session also shared one 8 MiB scratch buffer among layers and used a sequence-length-dependent head stride and V offset. Keeping a position counter on that buffer would let other layers overwrite the retained prefix. The experiment left these checks and memory admission unchanged.
