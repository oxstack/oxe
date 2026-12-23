# W5-1b and W5-6S on Snapdragon X Elite

Base `973d9080`. All experiments remain **off by default**. Local release
builds used `--offline --locked`. Each physical series ran with
`OXN_ATTENDED=1`, `MemoryMax=26G`, `MemorySwapMax=0` and
`SendSIGKILL=no`. Swap figures refer to the benchmark cgroup. The host
already had swap in use. Tables give mean [min, max] across two legs per
configuration. These are small samples on an attended machine.

## Nano-95B

PCIe 4.0 ×4 NVMe, 8 MiB memlock. A uses the existing registered issuer.
`OXE_NEMO_RING=defer` selects single-issuer deferred task work.
`sqpoll` attempts a 20 ms poller first. Each experimental issuer attempts
one 4 MiB registration. One packed expert per flight uses four split
READ_FIXED operations. Other simultaneous regions keep their queue depth
using ordinary reads. Completion copies into the original cache slot and
releases the bounce mapping before publication.

Run `nano_cold` with the checkpoint directory, `OXE_NEMO_DENSE_QUANT=q8_0`
and an existing MXFP4 sidecar via `OXE_NEMO_PACK_CACHE`. Each leg opens a
fresh session with a 16 GiB planner budget, 16 prompt tokens and eight
greedy full-logit decode steps. Cold means empty expert cache. No global
page-cache drop. The separate `bounce_abba` test retains 64 distinct
3.1875 MiB direct reads per leg, including allocation and copy time.

| ABBA leg | 16-token prefill s | Eight decode steps s | Peak RSS GiB | Swap |
|---|---|---|---|---|
| A before/after poll | 1.877 [1.772, 1.982] | 1.857 [1.333, 2.382] | 7.216 [7.216, 7.216] | 0 B |
| B SQPOLL | 1.921 [1.852, 1.990] | 1.432 [1.192, 1.672] | 7.223 [7.221, 7.224] | 0 B |
| A before/after defer | 1.749 [1.737, 1.760] | 1.514 [1.343, 1.685] | 7.216 [7.215, 7.216] | 0 B |
| B DEFER_TASKRUN | 1.760 [1.746, 1.774] | 1.283 [1.247, 1.320] | 7.221 [7.218, 7.224] | 0 B |

Every leg had 1828 prefill and 876 decode misses. All nine finite
full-vocabulary rows per leg yielded the same combined BLAKE3 digest
`5aac1975603ff49e14ecd2e9cb8bb23711f14c6ccee2f2b1e580d2e2459f7efa`.
Both requested modes were active with 4194304 registered bytes.
Peak cgroup memory was 13.9 GiB. Both B means improved on decode and
regressed on prefill. Offline builds and unit tests overlapped some legs,
and decode varied considerably. No default change or tail pruning.

| Direct I/O ABBA | A µs/expert | B µs/expert |
|---|---|---|
| SQPOLL | 1283 [1281, 1285] | 1409 [1398, 1420] |
| DEFER_TASKRUN | 1305.5 [1300, 1311] | 1508.5 [1440, 1577] |

Every retained payload matched the fixture bytes. The copy cost outweighed
any registration benefit in this one-expert-at-a-time workload.

## Klein 4B Q8, 1024²

Run `amdahl_typography_veto` with the images root and
`flux2-klein 1024 0 fast` plus a PNG destination. Fresh process, four
steps, seed 1729, `OXE_IMAGE_PROFILE=1`, `OXE_KLEIN_FULL_HMX=1`,
`OXE_KLEIN_REQUIRE_HMX=1` and `OXE_VAE_HMX=graph`. A uses CPU attention
and Hexagon v73 projections and convolutions. B adds both Adreno paths.

* `OXE_KLEIN_VULKAN_ATTN=chunk2` computes the first 128 query rows against
  all 4608 keys for all 24 heads in the first two double blocks of each
  step. `chunk4` extends this to four blocks. CPU scaling, softmax and value
  reduction remain in place. Each submission covers one head panel.
* `OXE_VAE_VULKAN_ATTN=1` offloads the first 256 of 16384 queries in the
  512-channel mid attention. Each of 16 submissions consumes 1024 keys.
  FP32 online softmax state passes between fences. Remaining queries and
  GroupNorm stay on their existing paths.
* The 15 ms cutoff detects a late fence and stops further work on that
  path. It cannot preempt an already submitted command or guarantee a
  deadline under driver stalls.

The first experimental full FP16 DiT attention substitution failed image
quality at 19.52 dB RGB and 7.47 dB worst patch. The original full-key
VAE probe reached 25.57 ms. Both designs were rejected for the new modes.
The full-query split-key VAE took about four seconds in mid attention.
It achieved 47.952 dB RGB and 41.068 dB worst patch. Matching CPU input
quantization gave 47.952 and 40.726 dB. Both missed the 48 dB RGB gate.

| Final ABBA | A CPU + Hexagon v73 | B with Adreno |
|---|---|---|
| End to end s | 33.472 [33.378, 33.567] | 33.727 [33.321, 34.133] |
| DiT sampling s | 25.179 [25.106, 25.253] | 25.576 [25.429, 25.722] |
| VAE decode s | 4.503 [4.339, 4.667] | 4.364 [4.176, 4.553] |
| Mid attention ms | 220.472 [218.650, 222.294] | 324.539 [314.529, 334.550] |
| Peak RSS GiB | 5.226 [5.225, 5.228] | 5.227 [5.225, 5.229] |
| Peak swap | 0 B | 0 B |

Both A images matched byte for byte. Both B images scored **48.420 dB RGB**
and **41.452 dB worst 64×64 patch** against A using the harness comparison.
Peak submit-to-fence was 8.157 ms for DiT and 4.254 ms for VAE across
both B legs. Neither fell back. Mid attention and end-to-end means
regressed. Keep both paths opt-in. Quality evidence covers this one prompt.

Each process had 38 tracked DMA-BUF inodes sampled through fdinfo every
150 ms, with 0 B remaining across accessible process descriptors after
exit. This check cannot see kernel-only references. The Hexagon v73
disassembly audit found zero HVX instructions in 249 Thread 0 symbols.

One separate `chunk4` check with VAE offload disabled produced a
byte-identical PNG to A, with 16 QK panels across four steps and a
7.851 ms peak submission. Total time was 33.910 s. This was a functional
check only.
