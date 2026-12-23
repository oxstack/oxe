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
| GpuVec4Aligned | 128 nibble bytes per 256 weights | Two binary16 factors and 12 scale/min bytes per block, forming one 16-byte record | None |
| Mxfp4PlusEmax | 16 nibble bytes per 32 weights | One E8M0 byte per block | Zero pad to 128 bytes, then 128 bytes of tile maxima |

For MXFP4 each maximum covers up to 32 successive rows of the selected
expert. A panel holds at most 4096 rows. Reserved scale 255 is preserved in
the scale plane and excluded from maxima. Empty slots are zero. Both
layouts preserve the source bits. HMX, SMMLA and quantized provenance
have schema entries only. The packer rejects unsupported combinations.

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
