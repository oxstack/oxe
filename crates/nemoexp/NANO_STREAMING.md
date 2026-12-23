# Nano MXFP4 prefill on Hexagon v73

Use matching host and DSP builds for slab modes. Older skeletons reject the
compact exponent tag. The updated skeleton still accepts the original raw
256-byte trailer and untagged row-major or transposed weights.

## Ownership and memory

The prefill guard raises votes on entry, drains the stream, releases any
outstanding VTCM hold and requests quiet power on exit. Firmware power
requests are best effort. The mapped expert data survives this transition.
Short GDP and MXFP4 passes also use the guard.

With `OXN_NEMO_MXFP4_HMX=slabs:28`, two auxiliary sessions share 28
128 MiB slabs across the 28 routed layers. Each layer pins 40 immutable
pairs at the Nano dimensions. A packed pair occupies 816 pages of 4096
bytes. An extra page holds its trailer and preserves direct-read alignment.
The first fill can read a valid packed sidecar directly into the destination.
The file reader falls back to buffered reads if direct I/O fails.

Once a layer fills its slice, the registered issuer can read the next
scratch batch during the current HMX call. Sixteen pairs split into four
requests each give up to 64 outstanding reads. A batch owns its buffers
until completion. The host validates each returned pair and copies it into
RPC memory before reuse. Cancellation leaves pending reads with the issuer.
The memory plan includes a whole pending batch per auxiliary session.
Missing or invalid entries use the checkpoint loader.

The compact trailer stores W1 maxima from 96 through 159 as six-bit
offsets in 96 bytes. W2 uses up to 32 raw bytes. Other exponent ranges
use the full trailer without clipping. Both formats exclude reserved 255
from maxima. Workers recompute the maxima while unpacking each VTCM strip.
A mismatch or a nonzero extra unpack count fails the command.

## Measurement

Run the release `nano_prefill` example with `npu-device`, a local checkpoint,
a memory budget in GiB and two lengths of 1024. Use an attended process
with swap disabled. Evict only the model and sidecar before opening the
session. The second prompt reuses the same session after a sequence reset.
Neither run assumes the whole expert set fits in RAM.

The example reports process read bytes per wall second. This measures
observed traffic and can exclude work charged to other tasks. It does
not establish the drive's maximum bandwidth. Session counters are cumulative.
`slab_hits` counts immutable pair reuse, `slab_in_place` counts direct
destination fills including buffered fallback, `slab_ring_pairs` counts
validated read-ahead pairs and `emax_128` counts compact trailers written.

Plain decode follows each prefill. Speculation restores the same prompt
snapshot after plain decode, so expert residency may improve between the
two measurements. Proposals use committed history or the session drafter.
The example compares all 32 generated IDs and exits with an error on a
mismatch. These measurements do not establish cross-backend numerical parity.

## Early slab I/O experiment

On Linux, set `OXE_NEMO_EARLY_SLAB_IO=1` with 17–32 slabs and a populated
packed sidecar to use two anonymous staging banks shared across the two
sessions. They use the existing pending-batch allowance of 102 MiB.
The first batch waits for the router and its own data. Once the current
bank drains, the other bank starts reading the following batch. During
each synchronous HMX call the host drains, validates and copies the next
batch. Immutable slab fills use fresh slots. Scratch rows alternate between
the weight buffer and the auxiliary session’s existing activation and
output mappings. Dense operations use session 0. The caller joins the RPC
before recycling descriptors or reading results. A batch holds at most 16 pairs.
Each pair has four 816 KiB requests at Nano dimensions.
The fixed buffer count depends on the locked-memory limit. The counters
`slab_fixed_pairs` and `slab_ordinary_pairs` count submitted pairs.
The slab ring reserves its fixed slots before the phase readers. Unregistered
requests use ordinary aligned host buffers. Set the option to `auto` for
legacy I/O on ring setup failure. The default remains off.
`slab_fallback_pairs` sums short or failed reads (`slab_short_pairs`),
hash failures (`slab_invalid_pairs`) and absent slots (`slab_missing_pairs`).
Short and invalid pairs bypass the sidecar for the recovery read.
On the tested Snapdragon X Elite,
both fixed-buffer registration and direct reads into a system FastRPC
allocation failed with EFAULT. The host still copies into RPC memory.

Session totals include submission and waiting for packed completions
(`sync_wait_ms`), validating bank data, staging weights and computing trailers
(`copy_pack_ms`, including any synchronous fallback reads), and dispatch
through synchronous RPC return (`aux_session_ms`, including queueing).
The device-reported `mxfp4_hmx_dsp_ms` is inside the dispatch interval.
Wait and copy can overlap dispatch. Do not add them to estimate wall time. Subtract earlier totals to
isolate a second pass. The example reports `nvme_gbps` in decimal GB/s
and `read_MB_per_tok` from process read counters. Both are observed I/O
over the measured wall interval. A is committed tokens per round,
including the anchor. Replay follows plain decode and can have more hits.

For independent A/B runs, `OXE_NEMO_PROTECT_QUARTER=1` protects the
highest-frequency quarter of eligible trunk decode entries and uses
recency for the remainder. This affects the mutable cache only. The
`mxfp4-load-pair` Cargo feature uses a single pointer update per 17-byte
block in the AArch64 SDOT and FP32 decode loops. It preserves the load
bounds and arithmetic order. All three experiments default to off.

## Concurrent sessions and cache experiments

On a multi-session device, a Nano auxiliary call releases any resource
hold, then takes a shared lease and keeps its own PD locked until the
synchronous command returns. General backend operations drain these
leases before changing mappings, streams or resource ownership. A private
PD 0 FFN batch can use its own buffers in PEROP mode during this interval.
The accelerator still arbitrates access to HMX and VTCM. The early I/O
path uses two persistent workers for validation and dispatch. Its single
ring still owns both staging banks and admits one sweep at a time.

The following controls default to off.

* `OXE_NEMO_HOT_SLABS=1` leaves three quarters of each PD's slots evenly
  distributed. After each layer on that PD has submitted work, the spare
  quarter is assigned by the first sweep's route counts beyond each
  guaranteed share. Slots never move. A pool with an unobserved layer
  keeps its reserve unused. The tags, alignment and slab budget stay fixed.
* `OXE_NEMO_SLRU=1` uses probationary admission across the trunk. A decode
  hit promotes the page. Under eviction pressure, frequency and recency
  determine demotion before LRU eviction. Current and in-flight ranks
  stay pinned. MTP retains its own partition.
* `OXE_NEMO_ORACLE_GATE=1` with `OXE_NEMO_ORACLE_PREFETCH=auto` limits
  asynchronous reads to two high-scoring candidates for the next routed
  layer. The worker owns predictions separately until demand consumes
  them. A poor hit rate pauses submissions while training continues.
* `OXE_NEMO_CYCLE_COPY=1` tests a repeated suffix against the next anchor.
  Matching cycles can propose up to eleven tokens. The verifier may
  shorten the window or reject any proposal. Record committed tokens
  per round alongside throughput, since repetitive outputs can favor
  this experiment.

Eight-row local trunk verification can group repeated routes like wider
windows. Each distinct expert needs only one read per group. The CPU
retains the target reduction order. The FP16 prefill kernel has a different
arithmetic identity. Its limit of 16 descriptors counts experts, while
eight tokens can require as many as 80 distinct experts.
