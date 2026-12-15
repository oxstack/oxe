# oxe-ane

The shared `AneBackend::gemm` interface takes a row-major M × K input and a
resident K × N `Program`. The output is row-major M × N. Discard the output
on error. `open_or_emu` selects hardware when available and otherwise uses
the ordered FP32 emulator. Hardware accumulation and rounding can differ.
The H13 and H14 tile sizes and packing match the
[Linux backend](https://github.com/oxstack/oxe/commit/17d8a913c52ba4ddef06c0d6a39ec9c40e9ec428).

## Apple Silicon on macOS 15+

`cargo test -p oxe-ane` builds with the Apple SDK. Live tests run when Core ML
enumerates an ANE. `oxe doctor` reports enumeration only. The tile API caches
one model by shared program identity and batch size, with up to 32 rows per
prediction. Core ML can schedule small tiles on the CPU.

For large matrices, `macos::Resident::projection` accepts output-major N × K
filters. A shape outside the scout allowlist returns `Ok(None)` so the caller
can keep its Metal path. The DFlash2 integration uses a separate fused graph
for gate, up, SiLU, multiply and down. Both constructors check the preferred
device for every convolution before admitting a resident model. Core ML
controls actual scheduling. Keep the returned handle alive across calls.

The compiler encodes a fixed set of Core ML 6 operations directly in the
Model and MIL protobuf formats. It uses inline FP16 constants or signed W8
with a symmetric scale per tensor. Each graph accepts at most 56,623,104
weight elements, with M ≤ 1024. The draft owns five models and retains CPU
weights for fallback. No on-disk weight cache or background polling thread
is created by oxe-ane. System framework caching is managed by macOS.

Each resident reuses a fixed-shape Core ML input and feature provider.
The text generation opt-in changes only draft proposals. Explicit `OXE_ANE=1`
also enables an experimental W8 route for 1024-token gate/up projections in
the approximate Ideogram Qwen3-VL encoder. The strict encoder stays on CPU. See [environment controls](../../docs/ENVIRONMENT.md)
and [live measurements](../../docs/lab-notes/V072-APPLE-ANE-SCOUT.md).
## Format references

Original Rust implementation. No upstream code, program files or firmware
are vendored. The tests pin SHA-256 digests of both ANEC prefixes, H14 load
records and a patterned weight permutation against the
[H13 and H14 fixtures](https://github.com/joshuaswarren/omarchy-ane/tree/15ccaf35944a01727900356a06be29d94946258b/fixtures).
The [DRM interface](https://github.com/joshuaswarren/omarchy-ane/blob/15ccaf35944a01727900356a06be29d94946258b/ane/src/uapi/drm/ane_accel.h)
and [task and weight descriptions](https://github.com/joshuaswarren/mil-hwx-compiler/blob/145478ff6d5fd3e41dbc87e8595fcd496cbf045d/docs/ane/task-descriptors.md)
describe the two generations. Aurora's in-tree UAPI adds GET_CAPS and reserves
EXEC padding. Tests pin request values and record sizes on Linux.
