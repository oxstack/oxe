# FITQ containers and ARM64 A8 projections

> **When to use FITQ 2.0 vs GGUF:** Use **GGUF** by default on all platforms (especially Snapdragon X Linux, where GGUF is 1.84–4.15× faster in our [Snapdragon X Plus showdown](../../docs/lab-notes/V012-FITQ2-VS-GGUF-X-PLUS-SHOWDOWN.md)). Use **FITQ 2.0** primarily on RAM-constrained **Apple Silicon Metal** or GPU systems where sub-4-bit (`2.5–3.75 bpw`) trellis compression keeps a larger model or longer context resident. See [docs/FITQ2.md](../../docs/FITQ2.md).

This crate does not enable any model or change inference policy. Treat checkpoint
files as immutable throughout validation and use. The SHA-256 fields detect
inconsistency; they do not authenticate the publisher.

* `container_v1::Container::open` validates one complete file. `part` borrows
  the mapped bytes for any storage kind. `projection` expands only FP16 row
  scales into caller-supplied scratch.
* `container_v2::Folder::open` validates metadata without touching any shard.
  `shard_for` and `load` select the shard to map and verify. `Shard::projection`
  borrows both streams and scales. Load the input signs record separately if
  `sign_in` is non-null. Unknown required features are rejected. Null A8 block
  size permits inspection but not A8 execution.
* `Folder::open_with_options(path, OpenOptions { groups: Some(&["core",
  "experts"]), preverified: false })` maps and verifies matching groups.
  `mapped(index)` borrows a selected shard. All files must be present with
  the declared sizes; skipped shards are only statted. Only set `preverified`
  for immutable checkpoints already verified externally: it omits both body
  hashes, **not** manifest signature, mapped tensor bounds, alignment, scale
  and padding checks. Explicit `load(index)` always rechecks both hashes.
* `ActivationCache::prepare` takes token-major FP32 and produces block-major
  A8. Use a new activation ID for each batch and a distinct group ID for each
  sign vector. One cache entry can serve all experts sharing those inputs.
  Native projection requires K divisible by 128, N divisible by 16, T=1–16,
  and ARM64 dot product. `Activation128::prepare_rows` writes caller storage.
  Workers can use `prepare_blocks` with disjoint slices of T entries per K
  block. Both accept identity or 128-wide input rotations.
  On I8MM cores, `Backend::Auto` selects SMMLA from T=4 for plain8,
  fq2, fq3, fq4 and t1p5. The threshold is T=8 for fq2p5 and fq3p5,
  except that Snapdragon uses T=4 for fq3p5. Snapdragon also uses SMMLA
  from T=6 for t3p5, t4 and t5. For fq4p5, fq5, fq5p5 and fq6 it runs
  at T=4 and T>=6. When `calibrated_x_elite()` is true, all six RCO
  codes use SMMLA from T=4 except fq3p5, fq4 and fq6 at T=5.
  Other cases use SDOT. Both paths can be forced.
  See [dispatch measurements](dispatch.md).
  Plain8 uses raw row-major bytes, not a packed trellis. SyAv uses denominator
  256 rather than 2 so the fractional centre survives integer accumulation.
* `reference-decode` exposes the offline decoder and FP64 inverse rotations;
  production dispatch never calls them. Unsupported execution returns an error.

## Ultra safetensors

T1p5 uses trellis wire ID 7. The Rust enum discriminant indexes the existing
native dispatch table separately. A 16 × 16 tile occupies 12 little-endian
words. Each step advances six bits around the ring and decodes four bytes
from a 24-bit window using the SyAv multiply and mask. The centre is
32347/256. The codec works in output-major v1 and input-major v2 manifests.

Use `mmap_vq::UltraShard::open(path, sha256)` with a trusted lowercase
whole-file digest for standalone ultra shards. Keep each shard immutable.
`expert(prefix, index)` selects one grouped matrix from the four `tq_*`
tensors. Pass index zero for a single matrix. Call the expert's
`prepare_rows` with at least `rotation` scratch floats and then call
`projection.project_range`. The native kernel gathers one tile at a time
from groups of up to 32 tiles. The packed row scales include the unit.

`vq(prefix)` borrows the mapped PLE codes, centroids and optional FP16
gains. `MmapVq::open` also works directly on a standalone shard. Call
`lookup(row, out)` with `dim()` FP32 slots. The 32 × 4 book uses eight
LSB-first indices per five bytes. The 256 × 8 book uses byte indices.

## Verification

Run `cargo test -p fitq --release` and `crates/fitq/check-asm.sh` on ARM64.
The assembly check permits NEON `tbl` for splicing 24-bit and 32-bit coarse
windows in `fitq_dual.inc`. It rejects `tbx` throughout and any `[sp` stack
access in the checked decoder and dot loops.

For the Linux PMU benchmark, pin to a single core and run
`cargo test -p fitq --release microbench -- --ignored --nocapture`.
The median of seven warm 32-pass runs measures a 2048 × 512 packed matrix,
including integer panel setup and dispatch but not FWHT or FP32 epilogue.
Cycles count user-mode CPU cycles per 256-weight tile across all T tokens;
effective decimal GB/s counts packed weight bytes once, not physical DRAM traffic.

Run `cargo test -p fitq --release expert_scaling -- --ignored --nocapture`
with eight CPUs available for separate expert buffers and Auto dispatch.
This pins the single-thread PMU measurement to the highest allowed CPU and
reports median aggregate bandwidth over seven synchronized 32-pass runs on
the highest eight allowed CPUs (2048 × 512 for fq2p5/fq3p5, 2048 × 2048 for fq6).

## Format credit

Original Rust and assembly: MIT. `src/vectors.txt` reproduces the unmodified
vector data from **FITQ weight file format**, §6.8 (2026), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribution and
copyright notice: [original specification and its credited author](https://api.github.com/repositories/1480196166/contents/FORMAT.md?ref=231bc88e20e3c3f49fb6e76bb116a91d6ab42cad).
The specification's reference code is Apache-2.0. The native implementation
is independent. FITQ 2.0 layout and code IDs follow the
[2.0 format writer and code table](https://api.github.com/repositories/1325923153/contents/gptqmodel/exllamav3/modules/quant/exl3_lib/fitq2.py?ref=bc982122b6f787bc1579e30c86780741a9597f91).

The [ultra format extension](https://api.github.com/repositories/1494263296/commits/2c12de2a9485c7ad4407811bf0d7776ce2c5c967)
defines the trellis and PLE layouts. Its implementation is Apache-2.0.
The readers and kernels here were written independently.
