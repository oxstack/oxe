# FITQ containers and ARM64 A8 projections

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
  identity or 128-wide rotations, and ARM64 dot product. `Backend::Auto`
  selects SMMLA for fq2p5 at T >= 8 with I8MM, otherwise SDOT. Both can be forced.
  Plain8 uses raw row-major bytes, not a packed trellis. SyAv uses denominator
  256 rather than 2 so the fractional centre survives integer accumulation.
* `reference-decode` exposes the offline decoder and FP64 inverse rotations;
  production dispatch never calls them. Unsupported execution returns an error.

Run `cargo test -p fitq --release` and `crates/fitq/check-asm.sh` on ARM64.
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
