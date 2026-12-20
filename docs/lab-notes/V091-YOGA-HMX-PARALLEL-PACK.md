# Yoga FLUX.2 Klein parallel weight packing

[Raw timings, hashes and per-linear profile](V091-YOGA-HMX-PARALLEL-PACK.json) · [PR #327 baseline](https://github.com/oxstack/oxe/commit/fc59759ead8717b0744715d7a08c7de10fc71cb6) · [rebased implementation](https://github.com/oxstack/oxe/commit/5f281143404043e7c5ad830c0ec50dcb1e99ec5d)

All three pairs improved on both requests. Median HTTP time fell **24.580 → 21.257 s cold** (13.5%) and **19.260 → 18.458 s warm** (4.2%). The fastest paired warm response took 18.286 s. These samples missed the 18 s warm and 0.5 s packing goals.

## Paired loopback requests

Each cell gives HTTP seconds followed by `pack_s` in parentheses. Medians are per column and per metric. The three-pair sample includes substantial variation in denoising time.

| Pair and order | #327 cold | Pipeline cold | #327 warm | Pipeline warm |
|---|---:|---:|---:|---:|
| 1 · #327 first | 24.580 (2.522) | 21.143 (0.672972) | 19.260 (2.384) | 18.286 (0.553561) |
| 2 · pipeline first | 24.635 (2.388) | 23.047 (0.574607) | 19.231 (2.632) | 18.458 (0.573373) |
| 3 · #327 first | 23.294 (2.644) | 21.257 (0.594893) | 21.714 (2.508) | 18.749 (0.590289) |
| Median | 24.580 (2.522) | 21.257 (0.594893) | 19.260 (2.508) | 18.458 (0.573373) |

Yoga ran Linux on a Snapdragon X Elite with 12 Oryon cores, 32 GiB RAM and Hexagon v73. Both servers were built on a Snapdragon X Plus host with Rust 1.100.1, Oryon-1, release optimization, 16 codegen units, LTO and debug info off, and the server's `npu-device` feature. The direct comparison used local candidate `ebec59c0` atop `fc59759e`. After #327 merged, the branch moved to main `58aa4fd6`. The packing code stayed the same apart from a logging borrow cleanup. The rebased check below is separate.

Each pair used a fresh server for each build with `MemorySwapMax=0` and `OXI_NPU_STATS=1`. Cold means the first request after the server accepted connections. The filesystem cache was left intact. Warm repeats reused conditioning and VAE and rebuilt the DiT. We timed both POSTs to `/v1/images/generations` through the full JSON body, excluding base64 decoding and hashing. Both used `klein:fast`, “A letterpress card reading OXE”, 512×512, four steps and seed 7. The manifest enabled NPU encoding and DiT with FLUX.2 Klein 4B and Qwen3-4B Q8_0 GGUFs and the FLUX.2 VAE.

## What the pack timer measures

The [earlier 2.503 s observation](V091-YOGA-HMX-FLUX-72.md) came from a separate oxi run. We timed a fresh #327 HTTP build with nested monotonic probes around all 80 offers, 72 successful placements, and their slab reservations. Times include instrumentation overhead.

| Baseline profile (seconds) | Cold | Warm |
|---|---:|---:|
| Slab reservation, including rpcmem allocation, zeroing and mapping | 0.360700 | 0.351324 |
| Placement after reservation, including worker creation, dequantization, FWHT, quantization, tiling and direct stores | 2.088744 | 1.979733 |
| Remaining offer time including CPU fallback decisions | 0.001909 | 0.001861 |
| All offers | 2.451354 | 2.332917 |

The original inner loop already ran parallel output strips per blob. Workers wrote directly into mapped memory, so there was no separate slab copy to time. The profile groups arithmetic, stores and scheduling together. It does not isolate their individual CPU costs.

The new path keeps the same serial placement and feeds 11 scoped workers from a bounded queue of up to 1,536 descriptors. Workers take disjoint groups of up to 16 complete records. Each reads just its 512 Q8 columns and uses a vectorized 64-point transform and signed rounding on little-endian AArch64 NEON. The comparison test checks every output byte against the scalar writer, including permuted rows, K chunks and split slabs. All 72 placements here were rotated W8A8. W4A8 had no placements in this workload and its writer is unchanged.

Pipeline `pack_s` includes worker startup and extends through the final record, including any intervening loader work. It excludes the subsequent CPU-only tail. Reservation overlaps packing, so the two counters cannot be added. Reservation alone ranged from 0.414051 to 0.512241 s in the six paired candidate requests. Workers join before the context can run inference or close. No packed model cache or DSP session survives the DiT stage.

## Device checks

All **12/12** paired PNGs matched the published #327 SHA-256 over decoded PNG bytes, `5bee8b03cb4dd93dd07240219a7c94647cbde10606909ace92eaf5ec72f10068`. This checks one fast-mode prompt and seed. The candidate logged zero non-finite delivered values on all 24 steps. Each request placed 3,239,608,320 bytes across 72 HMX linears and kept eight on CPU. The candidate counted 30 DiT buffers including the batch command buffer. Peak cgroup swap was 0 B in every server. Cgroup memory peaks alone can omit DMA and shared file costs.

The rebased server took **22.561 s cold and 17.431 s warm** in one additional unpaired check. Its pack times were 0.557571 and 0.567719 s. Both PNGs matched, with zero non-finites and 30 DiT slots. This single sub-18 s observation is outside the three-pair comparison.

After the paired run, a fresh MiniCPM5-15B Q4_K_M server answered “hello” on a short prompt that made zero NPU prefill calls. After the rebased run, a longer prompt elicited “hello” with **57 NPU prefill calls**, no reported device error and 3,573,563,392 reserved DMA bytes released. The separate chat session used 32 slots including its command buffer, as in #327. The 31-slot limit here applies to the image stage. The reopen tests check immediate recovery. They cannot rule out slow leaks across longer workloads.
