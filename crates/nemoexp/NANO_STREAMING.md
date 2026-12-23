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
