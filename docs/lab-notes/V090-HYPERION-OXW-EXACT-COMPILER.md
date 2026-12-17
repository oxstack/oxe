# H5B · OXW1 exact weight compiler

Build with `cargo build --release -p oxw --locked`. Keep input inodes immutable for the duration of compilation, inspection and mapped use. Use a separate output path with enough free space for a complete new cache alongside any previous one.

```sh
oxw inspect model.gguf
oxw compile metal-agx-v1 model.gguf model.oxw
oxw inspect model.oxw
```

This standalone weight cache preserves GGML codes and scale bits. The original GGUF remains authoritative for tokenizer, architecture, metadata and source identity. No runtime dispatch changes or inference speedups are assumed.

## Container

All integers are little endian. All unspecified bytes are zero. Strings are NUL-terminated UTF-8. File offsets are absolute. The 4096-byte header starts with the following fields.

| Offset | Field |
|---:|---|
| 0 | Four bytes `OXW1` |
| 4 | Target string in 28 bytes |
| 32 | SHA-256 of the entire original GGUF |
| 64, 72, 80 | Three u64 values giving tensor count, experts used and PLE lookup rows per token. Zero activity means unknown |
| 96 | SHA-256 over the header with this digest zeroed followed by the unpadded directory |

The directory at 4096 contains 256-byte records in GGUF order. Each contains a 128-byte name, four u64 dimensions at 128 (missing dimensions are one), u64 GGML type at 160, u64 payload offset at 168, layout byte at 176 and SHA-256 at 192 over exactly the tensor payload including tile tails. Round the directory end and each payload end up to 4096, including EOF. Layout 0 copies the original block bytes. Other sizes follow from shape and tile stride.

`Cache::open` takes a trusted target and source digest from `binding`. It validates the entire mapping before returning borrowed tensor slices. Replacing a cache by rename preserves existing mappings. Truncating or modifying a mapped inode in place violates the unsafe API contract. Inspection uses the file's declared identity and cannot establish freshness against a missing source. SHA-256 detects accidental corruption. A writer able to replace the file can also recompute digests.

Compilation streams the source hash before and after repacking, syncs a sibling temporary file and atomically renames it. The streaming GGUF v2/v3 reader skips large metadata arrays. Limits include 65,536 unique tensor names of at most 127 bytes, one million metadata keys, 4096-byte keys, eight nesting levels and 16,777,216 variable-length array elements. The type table comes from the workspace GGUF crate. Shape products, extents and offsets are checked. The directory is at most 16 MiB, the input row buffer at most 8 × 1024 × 176 bytes and the output buffer 1 MiB. Names, entries, hash buffers and uniqueness checks keep total compiler scratch well below 256 MiB. File-backed OS caches and validation page faults are separate.

## Tile ABI

For shape [K,M,A,B], walk B, A, groups of eight M rows, then K blocks (fastest). A tile starts on a 64-byte boundary. Missing final rows have zero bytes and must be masked. K must contain whole source blocks. Expert planes never share tiles.

| ID | Layout | K per tile | Bytes before → after for eight rows |
|---:|---|---:|---:|
| 1 | OXW_METAL_Q4K_8x256 | 256 | 1152 → 1216 |
| 2 | OXW_METAL_Q5K_8x256 | 256 | 1408 → 1472 |
| 3 | OXW_METAL_IQ4XS | 256 | 1088 → 1152 |
| 4 | OXW_AARCH64_Q2K_INTERLEAVED | 256 | 672 → 2240 |
| 5 | OXW_AARCH64_Q2_0_INTERLEAVED | 64 | 144 → 576 |

- `metal-agx-v1` and `vulkan-coop-v1` use 1–3. Each successive 16-byte code vector occupies one 128-byte plane across eight rows. Q5 high bits occupy two more such planes at 1024. At 1024 (Q4) or 1280 (Q5), eight groups of eight unsigned scale bytes precede the corresponding 64 minimum bytes and eight FP16 scale/min pairs. IQ4 stores 64 unsigned scale codes at 1024 and eight FP16 scales at 1088.
- `aarch64-oryon-v1` and `aarch64-apple-v1` use 4–5. Each 64-byte stripe holds eight consecutive K values per row for eight rows. Adjacent rows form a 16-byte register for integer dot kernels. Q2_K preserves codes 0–3, then 16 scale/min bytes per row at 2048 and FP16 pairs at 2176. Q2_0 stores signed codes −1 through 2 and eight FP16 scales at 512. This trades extra bandwidth for less unpacking. Measure before adoption.
- `hexagon-v73-v1` is a distinct raw-only ABI. Unmatched types on every target use layout 0.

The mapping is invertible. Vector transposition permutes whole bytes. Splitting the 96 Q4/Q5 parameter bits yields sixteen disjoint six-bit fields. IQ4 combines each four-bit field with its two high bits. Q2 extraction consumes four disjoint pairs per source byte and signed rebiasing is bijective on the four codes. The inverse reverses these operations without interpreting FP16 values. With the same code, group scale, minimum and evaluation order, each FP32 result matches the source. Ordered accumulation then preserves equality by induction. Reassociation, fused operations and device-specific denormal handling need separate checks.

## Inventory and verification

`inspect` groups by GGML format and tensor naming convention. It counts a full dense pass, shared experts, selected routed planes from `expert_used_count`, one embedding row, the full output head (tied embeddings counted once), PLE projection weights and lookup rows from `ple.head_vocab_sizes`. It reports logical source and compiled payload bytes per token separately, excluding page padding. Missing counts or unknown tile sharing produce `unknown`. Nonstandard names fall back to dense. These are static workload assumptions, not observed bus traffic.

```sh
cargo test --locked -p oxw
cargo test --locked -p oxw --test exact -- --ignored --nocapture
```

The C++17 test compiles the shared Metal/C++ header with contraction disabled. To additionally check upstream dequantizers, set `GGML_SOURCE` to the ggml directory and `GGML_BIN` to the directory containing its shared ggml-base library with Q2_0 support. Optional `GGML_FIXTURES` supplies eight original blocks of each type in layout ID order. The external run used blocks generated by ggml reference quantizers from dequantized real Q6_K model samples. No model data is distributed.

On x86-64 Linux the independent ggml check passed 1,024 blocks per layout, comparing every decoded value and checking ordered dot parity with the scalar source evaluator. Finite values and signed zeros compare by bits. Arithmetic NaNs compare by classification because payload propagation varies. Inverse tests compare raw bytes including every binary16 scale pattern. File tests cover row tails, multiple experts, the 1024-block chunk boundary, digest failures, truncation and atomic replacement failure.

One loaded x86-64 test-profile run measured the following hot-tile reference costs in ns per eight rows. These are smoke measurements with concurrent builds.

| Layout ID | Pack | Scalar FP32 dot |
|---:|---:|---:|
| 1 | 1381 | 58646 |
| 2 | 670 | 57005 |
| 3 | 1352 | 46580 |
| 4 | 8379 | 53541 |
| 5 | 1817 | 9630 |

A 473 MiB Q6_K/F32 GGUF copy-path compile took 17.59 s with 12,536 KiB peak child RSS and matching logical inventories. This first run allowed swap.

A separate Linux x86-64 test-profile run compiled and fully validated a 20,233,322,592-byte synthetic GGUF under a cgroup with `MemoryMax=192M` and `MemorySwapMax=0`. The input was one sparse, zero-filled Q4_K tensor of shape [4096, 16384, 536]. The `metal-agx-v1` cache occupied 21,357,404,160 bytes. Compilation took 719.20 s with peak child RSS of 14,552 KiB. The whole job including mapped inspection took 935.66 s and reached 192 MiB of cgroup memory including file cache, with 0 B swap. Sparse input exercises the full transform and digest paths but does not model physical source disk reads. No routing count was supplied, so inspection correctly reported unknown activity.

Actual Metal and AArch64 kernel execution for these layouts and the proposed 230–250 GB/s throughput remain unverified.
