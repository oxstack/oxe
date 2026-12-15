# oxe-ane

The shared `AneBackend::gemm` interface takes a row-major M × K input and a
resident K × N `Program`. The output is row-major M × N. Discard the output
on error. `open_or_emu` selects hardware when available and otherwise uses
the ordered FP32 emulator. Hardware accumulation and rounding can differ.

The MIT Rust library exposes Linux DRM (`linux_drm`) and Apple Silicon
Core ML (`macos_coreml`). Only the macOS target builds the Objective-C++
framework bridge. Linux needs no Apple SDK. Model routing requires explicit
`OXE_ANE=on`. See [environment controls](../../docs/ENVIRONMENT.md).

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

The [M4 Pro promotion trial](../../docs/lab-notes/V072-MACOS-ANE-DEFAULT-ON.md)
compares CPU drafting, Core ML, IOSurface and CPU overlap. It also measures
the tiled FP32/FP16 conversion used by large projections. Run
`examples/ane_probe/run.sh --images` for the prepared-buffer comparison.
The live `image_projections` test includes host conversion and reports
setup separately.

## Linux
### Run

```sh
cargo test --locked -p oxe-ane
cargo run --release -p oxe-ane --example projection -- emu
oxe doctor
```

On an already configured Linux machine with a working ANE accelerator node,
select the matching generation explicitly. Hardware mode fails if the device
is unavailable. It never prints an emulator measurement as a hardware result.

```sh
cargo run --release -p oxe-ane --example projection -- h14
# For M1 use h13
```

The example compares all eight output rows against an independent dot product
before timing 100 warm GEMMs. Small integer values keep all partial sums exactly
representable. This checks layout and dispatch. Qualifying arbitrary FP16
requires measuring device rounding, reduction order, subnormals and overflow.

For the [M2 Linux measurements](../../docs/lab-notes/V072-M2-LINUX-ANE.md),
run the H14 sweep with optional Vulkan comparisons. Omit the feature for
ANE and CPU only. The sweep checks native spatial blocks against Emu and an independent
row-major FP32 loop, then times 100 warm calls per shape.

```sh
cargo run --release -p oxe-ane --features bench-vulkan --example h14_bench
```

## Contract

- `Program::new(chip, k, n, weights)` takes row-major K × N FP16. Reuse
  the same program or a clone across calls. `AneBackend::gemm` infers M
  from the input and checks lengths before execution. M rows run serially.
  K and N each fit one tile. Smaller matrices are zero padded.
- H13 uses a 512 × 512 tile, 64-byte channel spacing, command and bootstrap
  BOs and ABI 1 SUBMIT. H14 uses a 256 × 256 tile, dense halfwords in 16 KiB
  surfaces and six firmware records for ABI 2 LOAD, CREATE and EXEC.
- `Program::h14(rows, d, weights)` accepts square FP16 weights with
  D in 256, 512, 1024 or 2048 and row blocks of 8, 32, 64 or 256.
  D=2048 also supports 7 rows. GEMM accepts whole blocks and submits
  each block in one EXEC. Use `program.surface_size()` for either dense
  surface. At M=256, D=1024 and 2048 use two and eight output panels
  respectively, each reducing the entire K dimension on the ANE.
  `Program::anec` emits the Linux ANEC container around HWX task records and
  packed constants.
- Linux `drm::Projection::load` takes output-major N × K FP16. It retains
  a set of rectangular H14 programs. K and N are multiples of 64 through
  16384 with at most 12288² elements. Select a spatial block of 8, 32,
  64 or 256 rows. `run` accepts 1–512 token-major FP32 rows, pads tails,
  rounds inputs to FP16 and sums FP16 partials in FP32. Discard output
  on error. The driver can still evict programs. Run the `rect` example
  to check the device before the [live LLM trials](../../docs/lab-notes/V072-M2-LINUX-ANE.md).
- `drm::Device` retains one program with its mappings and file description.
  Replacement and failed submission evict it. Discard all results on error.
  `with_surfaces` gives direct CPU access to mapped BOs around synchronous
  dispatch. The M2 driver has private BO handles. No DMA-BUF export or
  Vulkan synchronization is implemented.
- On out-of-tree ABI 2 drivers supporting the repeated-call extension,
  `repeat` accepts 1–16 calls with identical bindings per block. Older drivers
  may reject or ignore this extension. Aurora reserves this field and the
  runner rejects repeats there. Callers must verify driver support before
  measuring repeated-call throughput.
- `open_or_emu` falls back at device selection. `emu::Emu` defines ordered
  FP32 accumulation with one ties-even FP16 rounding and canonical NaN.
  `Emu::int8` provides signed INT8 × INT8 with exact i32 sums for K up to
  131071. Native INT8 and hardware numerical parity remain unverified.
- `oxe doctor` checks the device tree, driver and DRM identity without
  running a workload. An accessible node alone cannot establish correctness.

## Format references

Original Rust implementation. No upstream code, program files or firmware
are vendored. The tests pin SHA-256 digests of both ANEC prefixes, H14 load
records and a patterned weight permutation against the
[H13 and H14 fixtures](https://github.com/joshuaswarren/omarchy-ane/tree/15ccaf35944a01727900356a06be29d94946258b/fixtures).
The [DRM interface](https://github.com/joshuaswarren/omarchy-ane/blob/15ccaf35944a01727900356a06be29d94946258b/ane/src/uapi/drm/ane_accel.h)
and [task and weight descriptions](https://github.com/joshuaswarren/mil-hwx-compiler/blob/145478ff6d5fd3e41dbc87e8595fcd496cbf045d/docs/ane/task-descriptors.md)
describe the two generations. Aurora's in-tree UAPI adds GET_CAPS and reserves
EXEC padding. Tests pin request values and record sizes on Linux.

The spatial emitter uses the [decoded H14 register observations](https://github.com/joshuaswarren/mil-hwx-compiler/tree/145478ff6d5fd3e41dbc87e8595fcd496cbf045d/research/oracles/h14)
for constant matmuls, including `matmul_m8_k256_n256_ty1`,
`env_mm_r2rb_m32_k2048_n2048_tx0_ty1`, `matmul_m64_k2048_n2048_ty1`
and the chained `env_mm_r2rb_m256_k2048_n2048_tx0_ty1`.
Scheduling hints are estimates. The supported combinations were checked
on M2 Linux with the benchmark above.
