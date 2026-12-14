# Compile a GGUF for OXE2

Use the offline compiler to separate active Q4_K and Q6_K weights from cold
data and read the resulting planes through a memory map.

```sh
oxe compile --strict model.gguf --out model.oxe2
oxe compile --verify model.oxe2
oxe compile --verify model.oxe2 --out restored.gguf
cmp model.gguf restored.gguf
```

Strict is the default. Keep inputs immutable while mapped. Output paths must be
new. The CLI verifies a sibling file before publishing a compiled model via a
hard link. Budget room for the archive, which can exceed the original size on
dense data. Keep the original GGUF for serving.

## Serve dense weights

```sh
oxe compile --dense model.gguf --out model.oxe2
oxe-server --engine oxe --model model.oxe2
# Equivalent with a verified sibling
oxe-server --engine oxe --model model.gguf
```

The explicit path selects a companion. The same-stem GGUF supplies model
metadata, tokenizer, cache identity, and the existing native fallback for
prefill and unsupported weights. The CLI's model
loader accepts the same paths. Keep both files immutable while mapped.

* `OXE_OXE2_SIDECAR=auto` (default) checks for a sibling on supported builds.
  A missing file costs one existence check and triggers no model scan. An
  invalid automatic candidate logs a warning and falls back. An explicitly
  named image must verify.
* `on` requires a verified v2 sibling. `off` uses only the GGUF, including
  when the command line names its companion.

Verification reads the image and the actual source GGUF, matches SHA-256
independently of cache overrides, and checks reconstructed bytes and row
flags. Budget for this startup I/O. Direct panel execution keeps the image and native cache file-backed.
The source and archive hashes run concurrently. AArch64 builds use
hardware SHA-256 when available. Up to four workers restore dense chunks
while the owner hashes the results in file order. Each worker can have
one chunk of at most 8192 blocks in flight. Linux drops completed
validation windows from the mapping. This advice allows refaults from
the filesystem cache. The loader releases the final validation windows before inference.

The loader resolves each projection once. A row number selects the
chunk by division and the panel by a checked offset into the immutable
mapping. There is no heap copy of the model. When decode or verification
through 16 lanes follows native prefill, the loader advises Linux to
release whole native cache pages for the indexed projections. Switching
back releases resident OXE2 pages. Consecutive jobs in the same layout
keep their pages warm. Explicitly locked native weights stay pinned.
The native cache still needs disk space. Page release is advisory and the
OS can keep data from both files in the filesystem cache.

On Snapdragon X Elite (`qcom,x1e80100`), the engine keeps a single
layout across adaptive verification steps. It uses panels for verify
capacities up to four lanes on Q6_K-only projections or two lanes on
mixed/Q4_K projections. Wider engines use native weights even on short
steps. MiniCPM5 MoE on this SoC keeps its normal native cache backing
and output head at every width. The loader still verifies the image
before selecting native execution. See the [Yoga measurements](lab-notes/X-ELITE-WAVE7-OXE2-LIVE.md).

Linux AArch64 CPU projections read four-row panels directly with Q8_K
activations. Wave 7 covers 2–16 lanes sharing the same projection,
including tokens routed to the same expert. At 13–16 lanes the engine
prefers its native wide kernel for Q4_K projections with at most 512 rows
per expert when available. Partial chunks and flattened expert ranges
are supported. A gap, unsupported CPU, disabled ASM, or incompatible
floating-point contraction falls back to the original packed GEMV. Q8_0
and other passthrough tensors keep their native path. The x86_64 build
supports compilation and verification and retains its stub-only server.
The [Wave 7 measurements](lab-notes/ARM64-WAVE7-WIDE-VERIFY.md) cover
individual kernels and verified image opening. Check the number of indexed
projections in the `oxe2_matrices` field of `oxe cache --model model.gguf`.

## Optional dense panels (strict v2)

Use `oxe compile --strict --dense model.gguf --out model.oxe2` to prepare
weights for the AArch64 streaming kernel. The default compiler still writes
v1. Older readers reject v2. Verification and byte-for-byte GGUF restoration
use the same commands for both versions.

The little-endian version after `OXE2` is 2. New dense images carry
`PRJ1` at byte 48 and a little-endian IEEE CRC-32 of bytes 0–51 at byte 52.
The outer SHA-256 still covers the full header and payload. A zero extension
selects the original v2 layout. Older readers reject the new tag. PRJ1 adds
rank-two Q4_K/Q6_K `.weight` projections to the v1 selection, excluding
`token_embd.weight` (the tied output alias is selected once). Chunk capacity
rounds down to a multiple of four rows when at least four rows fit.
A final incomplete panel uses the lossless v1 representation.

A chunk with a whole number of four-row
panels and no silent rows or silent partners uses one raw index byte
(`0xff` for Q4_K or `0xfe` for compact Q6_K), a raw low plane, and empty
high and cold planes. All other chunks use the v1 representation. A panel contains consecutive K blocks. Within
each block the row number varies fastest for each metadata field and each
four-byte code word. All fields are little endian.

* Q4_K uses 592 bytes per panel block. Eight groups of four unsigned
  scale bytes precede eight groups of four unsigned minima. Both are
  bounded by 63. Next come four binary16 scales and four binary16 minimum
  scales, then the 32 four-byte words of nibble codes interleaved by row.
* Compact Q6_K uses 840 bytes per panel block. Sixteen groups of four
  signed scales precede four binary16 scales. Split the 16 groups of
  codes into consecutive quartets. Each quartet stores three 64-byte
  planes interleaved by four-byte word, then row. For a fixed coordinate,
  let `a,b,c,d` be the four centered codes as six-bit two’s complement.
  Plane `i` stores `([a,b,c][i] << 2) | ((d >> (2*i)) & 3)`. The reader
  sign-extends the upper six bits and assembles the fourth group from
  the three low pairs.
* Older `0xff` Q6_K panels retain the same metadata followed by 1024
  signed bytes in activation order. These images remain readable for
  restore and single-lane execution. Recompile for compact wide verify.
  Readers predating Wave 7 reject the compact marker.

Per 256 weights, Q4_K uses 148 bytes versus 144 in GGUF and compact
Q6_K uses 210 bytes in both formats. Directory and page padding are extra.
Zero groups in dense panels stay in the live stream. The reader checks code ranges,
reconstructs the original packing, verifies paired row flags and checks
both certificates. The 8192-block limit still applies. See the
[Wave 6 measurements](lab-notes/ARM64-WAVE6-UNLEASHED.md) for workload
and hardware limits.

## Strict v1

The source certificate covers every original byte, including metadata,
alignment gaps, unused bits, signed zeros and trailing data. The compiler
selects `output.weight` (including tied heads) and `*_exps.weight` in Q4_K
and Q6_K. Other tensors pass through unchanged. The compiler accepts GGUF v2
and v3 with up to 32 MiB of header including alignment. Selected matrices
require whole 256-value blocks, at most 8192 per row.

1. **Separate silent data.** For matching gate/up expert matrices, if either
   row is silent both move to cold storage. Other matrices move only their own
   silent rows. Inside an active row a group is cold only if every dequantized
   value is zero. Q4_K includes the affine minimum and Q6_K subtracts 32 from
   the six-bit code. Nonfinite scales stay active. The cold stream retains
   arbitrary original codes. These predicates describe stored weights. Exact
   GEMV verification uses the original accumulation order after restoration.
2. **Pack the planes.** Active rows appear in source order. A consumer can
   borrow the index and low plane separately from the Q6_K high bits and the
   cold stream. The compiler does all splitting offline. Each plane uses a
   dense or zero-run encoding. AArch64 uses a single NEON `tbl` to expand a
   partial tile after loading its payload and run index. Loop control, loads
   and downstream work cost additional instructions.

`gguf::oxe2::Archive::open` checks both SHA-256 digests, replays the row and
group decisions, and matches each peer bit sequence against the other
matrix's independently derived silent flags. It reconstructs at most 8192
blocks at a time. Verification reads the full file. Afterwards `Archive::visit`
exposes borrowed `Chunk` views. `Tiles::raw` provides a slice for dense data,
`Tiles::visit` streams 16 bytes per callback, and `Tiles::decode` materializes
a single plane. Use `decoded_len` to trim final tile padding. SHA-256 detects
corruption. Verify the source digest against a trusted external reference
when provenance matters.

### Wire layout

All lengths are little-endian u64. Every page is 4096 bytes. Page padding
must be zero.

- Page zero contains ASCII `OXE2`, version 1 as u32, GGUF file length and
  32 bytes of source SHA-256.
- Page one starts the original GGUF. Its tensor table determines the layout.
  Walk selected tensors in ascending source offset. Copy the untouched range
  up to each selected tensor verbatim and pad to a page. Replace that tensor
  with chunks of as many complete rows as fit in 8192 blocks. Copy the final
  untouched range and pad once more.
- Each chunk starts with a directory page holding four (decoded length,
  encoded length) pairs for index, low, high and cold. The payloads follow
  in that order, each padded to a page. Empty planes occupy zero pages.
- The last page ends with SHA-256 of all preceding bytes, including its
  4064 bytes of padding.

Each row begins in the index with one byte. Bit 0 means silent and bit 1
means silent partner. Either bit puts the whole original row in the cold
stream. Otherwise each block contributes its original metadata (first 16
Q4_K bytes or last 18 Q6_K bytes) and a u16 cold-group bitmap. Q4_K has
eight groups of 32 values. Q6_K has sixteen groups of 16. The two halves
of a group's low nibbles share bytes, first half in bits 0–3. The Q6_K
high plane stores the four quarters of a group at shifts 0, 2, 4 and 6.
Cold groups append low then high bytes to the cold stream instead.

Equal encoded and decoded lengths mean raw bytes. A shorter plane is a
sequence of runs followed by a 16-byte zero guard for overlapping loads.
Each run has a four-bit word mask in a byte and a byte holding tile count
minus one. For every 16-byte tile only the indicated four-byte words follow
in lane order. Missing words read as zero. Dense and highly fragmented masks
use raw storage when compression would expand the plane or average fewer
than about eight tiles per run.

## Experimental expert census

```sh
oxe compile model.gguf --prune-report routes.csv --out census.json
oxe compile model.gguf --prune-report routes.csv --out replay.json
cmp census.json replay.json
```

Supply an event for each selected expert. CSV has header `layer,expert`
and integer rows such as `0,3`. JSON uses an array such as
`[{"layer":0,"expert":3}]`. IDs start at zero. The limit is 8 MiB per trace,
65536 experts per layer and 262144 overall. Each layer with recognized
rank-three gate, up or down expert tensors must have observations. Unknown
routes and inconsistent dimensions fail.

The deterministic `oxstack.experimental.census.v1` report binds the exact
GGUF and trace bytes by SHA-256 and lists per-layer counts and zero-hit
indices. Zero hits apply only to this trace. Check trace provenance and
coverage separately. The report always sets `pruning_authorized` to false
and leaves `qual_board_signoff` null. Creating a pruned model requires
explicit Qual Board signoff and a separate versioned oxstack identity.
This command has no pruning or signoff override.

## Native verification

```sh
cargo test --locked -p oxe-cli --test compile
cargo test --locked -p gguf
# On Linux AArch64, or with an AArch64 target and QEMU runner
cargo test --locked -p kernels-sys --test wave5 dense6_parity
cargo test --locked -p server --lib dense_oxe2_preserves_strict_server_state
cargo build --locked --release -p gguf --example oxe2_tiles
taskset -c 5 target/release/examples/oxe2_tiles
```

The CLI tests compile synthetic MiniCPM5 MoE, Qwen4 experimental and
dense Qwen3.5 GGUFs. They check complete files, paired experts, stale images,
both trace formats and corrupt archives with recomputed outer hashes.
On both x86_64 and AArch64, a scalar test independently reads the GGUF
blocks and mapped four-row panels and compares Q4_K and Q6_K projection
bits with exactly representable inputs. AArch64 tests also check Wave 6
against both the scalar calculation and native GEMV. Engine and server
tests compare strict logits and snapshots with automatic and explicit
image selection.

### Synthetic ARM64 results

Measured on a 2022 Apple M2 MacBook Air running native Linux aarch64,
CPU 5, Rust 1.99.1, repository release flags. Other workspace tests were
running concurrently. Each generated head has 131072 rows of width 2048
(144 MiB Q4_K or 210 MiB Q6_K). Each rate is the median of seven warm
single-thread scans after one warm-up. Both scans fold tiles into a NEON XOR
checksum. The archive scan consumes all four planes, including cold data.
The numerator for both columns is the original GGUF tensor size in decimal
GB. Ratios include the entire archive and GGUF, including page padding.

| Head | Pattern | Archive / GGUF | Raw GB/s | Plane scan, equivalent GB/s |
|---|---|---:|---:|---:|
| Q4_K | Dense | 1.0209 | 44.51 | 43.62 |
| Q4_K | Half | 0.5799 | 44.60 | 51.92 |
| Q4_K | Runs | 0.2640 | 44.31 | 186.32 |
| Q6_K | Dense | 1.0167 | 43.31 | 39.35 |
| Q6_K | Half | 0.5620 | 44.19 | 52.39 |
| Q6_K | Runs | 0.2596 | 43.71 | 155.04 |

Half forces regular zero words in the packed planes. Runs zeroes three of
every four 256-block spans. XOR can skip a whole zero run. A separate
256 MiB tile-only measurement reached 53.74 GB/s with a repeated two-word
mask (44.09 raw, ratio 0.5005). Random masks took the dense fallback
(44.18 GB/s versus 43.64 raw, ratio 1.0000). Actual savings depend on the
model. Dense heads incur overhead.

Timing excludes compilation, archive validation, writing expanded output,
GGUF reconstruction, dequantization and GEMV. These measurements cover
register delivery on the Air only. Snapdragon LPDDR5X bandwidth and
end-to-end inference speed require separate measurements on that hardware.
