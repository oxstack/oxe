# OXF-3 selective weight cache

OXF-3 keeps the original model and caches selected row ranges. The first
implementation lives in `oxw::oxf3` and `oxw::packer`. OXW1 and OXE2 readers,
writers and on-disk formats stay unchanged. Inference does not automatically
load these files.

## Choosing a panel

Bind an immutable source file once with `Source::bind`. Use its BLAKE3 digest,
the graph and tokenizer identities, and the source reader's checked tensor
inventory to build an `Oxf3Root`. Source identities distinguish GGUF,
safetensors and OXE2. Tensor ranges must describe contiguous native blocks.
An OXE2 sparse record needs its existing reconstruction step before it can
serve as a dense input. Do not interpret record headers as weight blocks.

Use `Oxf3Extent::rows` to select a tensor, one expert and a contiguous row
range. Supply the variant's ISA requirements, kernel ABI and working set.
`publish` derives the physical metadata and reads only those rows after
source binding. The strict break-even rule is
`expected_reuse * saved_ms_per_run > pack_ms`. Include verification and
I/O in the measured cost. Ties and non-finite estimates skip publication.

## File format

One file holds one panel. All offsets are in bytes. The file starts with
four ASCII bytes `OXF3`, a little-endian u32 manifest length and a 32-byte
BLAKE3 digest of the following UTF-8 JSON manifest. The manifest carries
schema version 1 and endian marker 0x1234. Zero padding aligns the panel to
128 or 4096 bytes. The panel digest covers every byte from there to EOF.

The manifest is limited to 1 MiB, 4096 tensors in strictly increasing name
order, 16 companions and 128 break-even entries per companion. Each panel
is limited to 64 MiB. Tensor dimensions are experts, rows and columns.
Extent dimensions are rows and columns. Each plane records its row stride
and quantization block stride in bytes.

| ABI 1 layout | First plane | Second plane | Tail |
| --- | --- | --- | --- |
| HmxV73Tile | Eight-row Q4_K strips with interleaved metadata and weights | None | None |
| GpuVec4Aligned | 128 nibble bytes per 256 weights | Two binary16 factors and 12 scale/min bytes per block, forming one 16-byte record | None |
| OryonSmmla | Two signed I8 rows interleaved in eight-column groups | None | None |
| Mxfp4PlusEmax | 16 nibble bytes per 32 weights | One E8M0 byte per block | Zero pad to 128 bytes, then 128 bytes of tile maxima |

For MXFP4 each maximum covers up to 32 successive rows of the selected
expert. A panel holds at most 4096 rows. Reserved scale 255 is preserved in
the scale plane and excluded from maxima. Empty slots are zero. All
layouts preserve the source bits. The packer implements HmxV73Tile, OryonSmmla,
GpuVec4Aligned and Mxfp4PlusEmax. Quantized provenance remains schema-only. The packer rejects unsupported combinations.

For SMMLA, select an even number of rows with K divisible by eight.
Each 16-byte operand holds eight consecutive weights of the first row
then eight of its partner. The two strides advance one row pair and one
operand respectively. Accumulation is I32. GPU panels align both Q4_K
planes to vec4 boundaries for Metal and Adreno. New panels include an
extent CRC32. Readers also accept older manifests without this field and
always check the BLAKE3 digests. Older strict readers may reject manifests
with the additional field.

`verified_panel` returns a borrowed payload from a complete immutable
mapping after header, length, alignment and integrity checks. Keep the
mapping alive through the last fence. Apple Silicon consumers must match
the specific layout and kernel ABI before binding the bytes. SME2 kernel
qualification remains device-specific.

## Publication and reuse

Use a dedicated local directory. Cooperating writers lock its inode,
count all existing files including abandoned temporary files, and check
the complete file size before writing. A same-directory temporary file
is read back and verified, synced and published under its manifest hash
without replacing an existing file. The directory is synced last.
Readers can retain open descriptors. There is no automatic eviction.

`verify` checks file integrity, source identity, physical geometry and
sidecar consistency. A digest in a file does not authenticate its author.
Use a trusted cache directory and compare the requested inventory, graph,
tokenizer, kernel features and available memory before dispatch. On a
miss or validation error, use the original source.

## Calibration

On Linux, `oxe calibrate` previews a worker count and a RAM budget for
the current process. Use `oxe calibrate --write oxe.toml --json` to save
the recommendations and capture the measurements in one run.
`oxe settings calibration oxe.toml` validates and prints the saved file.
Measure with an optimized build inside the intended memory limits.
The values are recommendations. Saving a file leaves running services
and their admission limits unchanged.

`oxe calibrate --plan --json` measures each available team in the fixed
sweep, including 6, 7, 8, 10 and 12 where available. The highest measured
stream bandwidth selects `core_team`. The command atomically writes a
schema 3 profile to `oxe/plan.json` in the config directory. Use
`--write PATH` to save an independent candidate and `oxe settings plan
[PATH]` to validate and display it. A legacy JSON report with `workers`
is readable as schema 1. The flat `oxe.toml` workflow is unchanged.

Supply independently measured policies with `--ycol-3pd` (three sessions
instead of the default four), `--prfm-distance BYTES` and
`--gpu-cpu-split PCT` (0 through 50, rounded down to whole 128-row tiles).
Profiles accept 1 through 1024 workers. A nonzero prefetch distance must
be a power of two or a multiple of 64, up to 65536 bytes.
Defaults leave prefetch distance and split at zero. The offline CPU sweep
does not benchmark accelerators. A decision log reads the default profile
once at creation and reports its canonical fingerprint. The fingerprint
identifies the loaded recommendation. It does not certify kernel selection.
