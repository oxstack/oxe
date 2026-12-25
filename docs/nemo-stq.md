# Experimental OXSTQ1 and OXSTQ2 routed experts

Use this local format to fit more Nano routed experts in the same cache. It is lossy. The server uses the pack only for local NemoChonk `:fast` decode and speculative verification. Strict requests, `:turbo` and prompt prefill keep MXFP4 routed experts. Dense weights come from the original checkpoint throughout.

For experimental OXSTQ2 packing, add `--features stq-fisher` before `--bin` in the pack command. The packer uses down-column energy to try three to five trellis scales per tile for up rows. This costs extra packing time. The output size, reader and decode path stay the same. The default packer remains unchanged.

## Apple Silicon

On little-endian ARM64 macOS, the resident store uses the same STQ tiles, row projections and sparse down kernels as ARM64 Linux. The build selects these kernels independently of the Linux-only graph assembly. The projection checks for dot product support at runtime. Build with `--features portable-stq` for the Rust reference.

At 2.5 bits per weight plus scales, 14,336 trunk experts require 27.5625 GiB of payload. The additional 512 experts bring the total to 28.547 GiB. A 48 GiB machine still needs room for dense weights, KV, the retained MXFP4 slots, scratch and the rest of the system. Records enter the arena on demand. Check the resident count and miss counters on the actual workload before assuming all routes hit.

To compare native and portable output bits, run these tests separately and compare the `STQ2 bits=` lines for each rate and batch width. The fixture uses ten warm experts with identical routing across rows and checks for zero misses. It measures a single routed layer.

```sh
cargo test --locked --release -p nemoexp --lib bench_sparse_layer -- --ignored --nocapture
cargo test --locked --release -p nemoexp --features portable-stq --lib bench_sparse_layer -- --ignored --nocapture
```

## Server discovery

The server checks for [OXQ2H](nemo-oxq2h.md) before OXSTQ, using `model.oxq2h` in a checkpoint directory or `<stem>.oxq2h` beside a GGUF. Set `OXE_NEMO_STQ_PATH` to select a specific pack when both exist.

For a safetensors checkpoint at `/models/nano`, create `/models/nano/model.oxstq`. For `/models/nano.gguf`, create `/models/nano.oxstq`.

```sh
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- /models/nano /models/nano/model.oxstq 2.25 --format stq2
```

Start the server with the original checkpoint and append `:fast` to the model name in the request. To select a different file, set `OXE_NEMO_STQ_PATH=/models/custom.oxstq` in the server or `oxe serve` environment. An explicit path takes precedence. An absent sibling leaves `:fast` on MXFP4. A missing explicit file or an invalid selected pack fails the fast request. The server validates the header, checkpoint identity, rates and derived file length before generation. It checks each payload against its BLAKE3 digest on a cache miss, so a corrupt expert can fail a stream in progress. Restart the server to replace a loaded pack.

The first `:fast` request reserves 4 MiB for fixed metadata and scratch plus worker panels and buffers for up to 25 decode or verification rows. Decode borrows budget from the MXFP4 expert cache, keeping at least 80 MXFP4 slots for prefill. Consecutive fast requests can reuse the STQ ring. KV growth or a strict or turbo request can reclaim it. The server keeps the strict checkpoint identity and limits strict reuse and disk persistence to the untainted prefix.

Read the Nano request log for `stq_format` (`oxq2h`, `oxstq1` or `oxstq2`), `stq_capacity_estimate`, `stq_resident`, `stq_routes` and `stq_misses`. Routes and misses count only STQ work in this request, including draft and verification. A loaded format with zero routes indicates no STQ execution.

With `oxq2h_full_resident=1`, the block 40 MTP drafter can use up to `OXE_NEMO_DRAFT_RESIDENT_K` routed experts (default 4) alongside the shared expert. A partial OXQ2H ring or an OXSTQ ring uses only the shared expert at positive K. Set K to `0` for unrestricted routing, which can incur reads. Check `mtp_draft_resident_hits` and `mtp_draft_cold_skipped` for routing decisions. Confidence and measured verification cost can still limit proposals.

## Standalone use

From the workspace root, pass the original Nano GGUF or safetensors checkpoint directory and a new output path.

```sh
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- /models/nano /models/nano.stq 2.25
```

Choose `2`, `2.5` or `3` for uniform payload rates. Use `2.25` or `mixed-2.5` to assign 3-bit codes to the highest-energy quarter or half of experts and 2-bit codes to the rest. Energy is the sum of squared MXFP4 weights over both projections. This is a sensitivity proxy. Mixed conversion makes an extra checkpoint pass. Conversion holds one expert and its working buffers at a time, parallelizes row tiles and publishes the temporary file without overwriting a destination.

Open with `nemoexp::Engine::open_stq(checkpoint, pack, context, available_bytes)`. The base checkpoint supplies all other weights under the existing dense policy. The pack is tied to the same checkpoint identity as the Nano loader, including canonical paths and file metadata. Moving or touching checkpoint files may require repacking. A distinct plan fingerprint separates snapshots. This standalone API uses STQ throughout the local session. It bypasses MXFP4 sidecars and rejects MXFP4 warmup hints and profiles.

### Portable thin bundles

On the machine holding the full safetensors checkpoint, export the dense tensors from the same unchanged checkpoint used to create the pack. Choose a new output directory.

```sh
nemo_stq_pack --write-thin-bundle CHECKPOINT OUT_DIR
```

Transfer the exported directory and the matching pack together. Both `model.oxstq` and `model.oxq2h` (including OXQ2H-TITAN) use the same dense export. The exporter leaves the pack in place so you can reuse it without making another copy. The directory contains `dense.safetensors`, `thin_manifest.json`, `params.json`, `tekken.json` and available tokenizer and generation metadata. Shared experts stay in the dense file. The destination needs no original shards.

Pass the exported directory and pack to `Engine::open_stq`. Opening reads the dense file to verify the bundle checksum and checks the original checkpoint fingerprint against the pack. The checksum detects corruption. Use a trusted source for both artifacts. This standalone session uses packed experts throughout, including prefill. Strict inference and the server's decode-only `:fast` mode still require the full checkpoint.

## Pack a survey

Run both commands against the same unchanged checkpoint. Choose unused output paths and leave `OXE_NEMO_PACK_CACHE` unset.

```sh
cargo run --release --locked -p nemoexp --bin nemo_xray -- model.gguf --output xray_profile.json
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- --format stq2 --xray-profile xray_profile.json model.gguf mixed.oxstq
```

The profile replaces the positional rate. Version 1 must match the checkpoint fingerprint and list each routed block and expert exactly once, including MTP block 40. The packer checks both the bucket and its numeric `bpw` before encoding. High uses 3.0, SafeUnknown uses 2.5 and ForeignSpecialist uses 2.0. All experts remain present. Use `--format stq1` for the same allocation with dense down projections. The survey guides lossy compression. Test quality on your own workload before switching packs.

## Sparse down projection with OXSTQ2

Pass `--format stq2` to the same packer at any of the rates above. The default remains `stq1`. An external profile can supply a rate per (block, expert) through `stq::convert_with_rates`. Include the MTP block in that mapping.

OXSTQ2 changes the six ASCII magic bytes to `OXSTQ2` and keeps version 1. The header digest covers this choice. The up matrix, record lengths, checksums and capacity table are unchanged. Each of 4,096 down columns stores six consecutive groups of 128 output weights. Each group holds one little-endian FP16 scale followed by 32, 40 or 48 code bytes. Step t of stream i reconstructs output coordinate 16t + i within the group.

Packing rotates each column by R = H D. Every expert uses the same signs, so the weighted sum of the rotated expert outputs equals the rotation of the weighted sum in exact arithmetic. Since H and D are symmetric and orthogonal, the inverse applies H then D. Quantization remains lossy and FP32 changes the rounding order.

The column packer alternates the sign of the FP16 scale by hidden channel. The initial trellis state limits the first step to even LUT indices, which have an asymmetric range. Using the same orientation for every column can give the reconstruction error a common component that accumulates under nonnegative squared ReLU. A negative scale mirrors the reconstruction levels during both search and decoding. This uses the existing scale field and leaves the rotation and kernel unchanged. Existing positive-scale packs remain readable. Repack to use the new orientation.

Workers scan the union of active channels for each routed expert across up to eight tokens. Only active columns are decoded, with FP32 fused accumulation for the participating rows. A cache miss still reads and verifies the entire expert. The final reduction follows route order and applies the inverse once per token. Both formats group the entire layer batch by expert. Each expert is fetched once and split into tiles of up to eight rows. Independent tiles run in parallel with one preallocated panel per compute worker. A ring write that overlaps a pending tile waits for that work to finish. Cancellation is checked between dispatches. The engine reserves roughly 30 KiB per batch token for rank-ordered results and up to 192 KiB per panel. Set `OXE_ASM_KERNELS=off` at build time to disable assembly.

Run the synthetic comparison with `cargo test --locked -p nemoexp --lib bench_sparse_layer -- --ignored --nocapture`. The Rayon pool uses up to 12 available CPUs. On Linux, prefix the command with `taskset -c 7` for a one-worker comparison on CPU 7. Both formats distribute grouped experts across workers at M4 and M8. The benchmark uses ten resident experts, a shared input with independent perturbations and a negative shift in up weights to target 80% zeros. It reports median batch latency over seven interleaved rounds after two warmups. SNR and RMSE cover both matrices against the source MXFP4 weights. Output cosine compares weighted layer outputs with FP32 MXFP4 evaluation. The ARM64 test `column_parity` checks 30,000 six-tile columns per rate across one to eight active rows.

## OXSTQ1 layout and shared accounting

The eight-byte prefix is ASCII OXSTQ1, a zero byte and version 1. The next 32 bytes identify the checkpoint. Each routed expert in block and ID order contributes one half-bit rate byte (4, 5 or 6) and a 32-byte BLAKE3 payload digest. A 32-byte BLAKE3 digest covers the preceding header. The loader derives counts, lengths and offsets from the checked model and rates. It checks total length at open and verifies both matrices before publishing a cache entry. Checksums detect corruption and provide no authentication.

Nano has 28 routed trunk blocks and one MTP block, each with 512 experts. Each expert contains a 4096 × 768 up projection and a 768 × 4096 down projection with squared ReLU between them. Both projections use the existing signed Walsh-Hadamard rotation on input coordinates. Each group of four rows stores consecutive 128-column tiles. A tile starts with four little-endian FP16 scales, followed by four 32-column code blocks. One scale per 128 weights adds 0.125 bpw.

Each block contains 16 streams, one for each row and column modulo four. The low two bits of eight successive symbols occupy two 16-byte vectors, earliest steps in the least significant bits. The 3-bit layout appends one high-bit vector. The 2.5-bit layout appends eight bytes with high bits for odd steps only, pairing streams i and i+8 in low and high nibbles. Every stream starts in state zero. The lookup index is twice the current symbol plus the previous symbol's low bit. Viterbi retains two minimum-error paths per stream and updates four streams together using SSE2 or NEON.

Linux little-endian ARM64 dot-product kernels return M × 4 signed integer sums per block. Rust applies FP16 weight and FP32 block-32 activation scales in order. The portable decoder uses the same LUT and order. The system uses a shared FIFO byte ring for trunk and MTP. Resizing invalidates the ring. Mixed capacity depends on the actual resident mix and wrap padding.

| Payload bpw | Bytes per expert including scales | Relative capacity | All 14,848 experts, GiB |
|---|---:|---:|---:|
| MXFP4 | 3,342,336 | 1.00× | 46.219 |
| 2 | 1,671,168 | 2.00× | 23.109 |
| 2.25 mixed mean | 1,867,776 | 1.79× | 25.828 |
| 2.5 uniform or mixed mean | 2,064,384 | 1.62× | 28.547 |
| 3 | 2,457,600 | 1.36× | 33.984 |

The STQ file adds 490,056 header bytes. The table excludes dense weights, KV, working memory and OS page cache. These are byte counts, not measured hit rates. Before sizing the arena, the loader reserves 4 MiB for fixed STQ state plus the worker panels and batch buffers described above.

## Routed decode and memory accounting

The original STQ path in `011069fe` returned early from the graph, ran routing, latent projection and the shared FFN in sequence, and dispatched every expert on the calling thread. Each of ten up projections independently rotated and quantized the same latent row. Ring hits required only an indexed lookup. The STQ path bypassed the hit and miss counters, so historical zero-miss readings cannot establish residency.

Single-token decode now shares the MXFP4 graph preparation and overlap schedule. It prepares the latent input once and uses the existing decode team or Rayon to split up and down output rows across experts. Workers only borrow immutable weight bytes. Before a miss can recycle any bytes, the current group finishes. The weighted sum still follows router rank. Multi-token groups retain the M1/M4/M8 projection path.

**Existing OXSTQ1 packs work without repacking.** MXFP4 down reads selected columns using the squared ReLU activity mask. OXSTQ1 rotates each 128-channel group before Q8 quantization. One nonzero input can contribute to every rotated coordinate. With independent 80% zeros, the probability of a completely empty group is only 0.8¹²⁸ (about 4 × 10⁻¹³). OXSTQ2 addresses this by rotating the output axis. A dense projection comparison alone cannot predict the routed result.

When the arena lock is available, session stats include `stq_arena_bytes`, `stq_capacity_estimate` (arena bytes divided by mean record size, capped by record count), `stq_resident` (indexed records), `stq_used_bytes` and `stq_written_bytes` (written prefix retained across resize). Wide verification reserves 96 MiB per session plus 64 MiB when the prefill batch is at most eight. KV, other sessions and live memory pressure can also reduce capacity. Resize still invalidates offsets and releases only the retired suffix on shrink. Admission now reserves future writes beyond the retained prefix, avoiding a second charge for pages already accounted for by Linux.

### Warm routed layer benchmark

```sh
RAYON_NUM_THREADS=12 cargo test --locked -p nemoexp --lib bench_routed_decode -- --ignored --nocapture
```

Run alone for the process-wide allocation assertion. One synthetic token uses ten distinct 768 → 4096 → 768 experts. Each format uses the same seeded input and source weights, biased to yield about 80% squared ReLU zeros. Timings include resident lookups, activation preparation, both projections, squared ReLU and weighted reduction in rank order. They exclude the router, shared FFN, other model layers, packing and storage I/O. The in-tree serial comparison uses the grouped path with a single token. The benchmark checks equal STQ output bits, warm misses, sparsity and allocations.

On Linux x86_64 (Intel i9-9880H, 8 physical cores, 12 Rayon workers), the median of 11 warm iterations after three warmups gave the following times in milliseconds. The original column uses the same synthetic workload added to a separate build of `011069fe`. The other columns use `363a83e4`. Speedup divides the original time by the parallel time.

| Payload | Original STQ | Grouped STQ | Parallel STQ | Speedup | Compact MXFP4 | STQ zeros | MXFP4 zeros |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.5 | 372.850 | 359.553 | 58.481 | 6.38× | 12.094 | 78.61% | 79.77% |
| 3 | 375.191 | 413.587 | 64.518 | 5.82× | 11.883 | 79.38% | 79.77% |

Both STQ weighted sums matched their original BLAKE3 hashes. The parallel path recorded zero warm misses and zero allocations in the process-wide probe. The portable Rust trellis decoder remained slower than compact MXFP4 on this host. These results measure the CPU scheduling change on one routed layer. Confirm full-model throughput, miss counts and capacity on Snapdragon X Elite with the original packs.

## Reproduce

```sh
cargo test --locked -p nemoexp --lib stq::tests::full_shape -- --ignored --nocapture
rustc --cfg nemo_stq_asm --edition=2021 --test -O --target aarch64-unknown-linux-musl -C linker=rust-lld crates/nemoexp/src/stq/kernel.rs -o /tmp/stq-test
qemu-aarch64 -cpu max /tmp/stq-test
llvm-objdump -d /tmp/stq-test | sed -n '/<oxe_stq_[148]_[456]>:/,/ret$/p'
```

The full_shape benchmark uses four synthetic MXFP4 experts per shape and eight input rows per expert. It measures rotated weight error, cosine, top-coordinate agreement and softmax KL from the reference expert output to the STQ output. These proxies cannot establish generation quality or model perplexity. Expert rows/s excludes packing, routing and storage. QEMU tests integer parity and cannot establish Snapdragon throughput.

## Native Apple M2 measurements

Apple MacBook Air M2, Asahi Linux ARM64, one performance core (CPU 7), Rust 1.100.1, native CPU code generation. **Snapdragon X Elite measurements are pending.** These are warm, single-core synthetic projection measurements. They do not predict generation speed, model quality or cache hit rates.

### Integer kernel schedule

Each call consumes 128 weights and produces four integer outputs per input. The new schedule extracts each low pair directly, alternates the previous and current state registers, inserts high bits with BIT and pairs output stores. This removes the serial shift chain and state copies. Both schedules are fully unrolled. LLVM 23.1.5 disassembly showed **zero stack accesses** from entry through RET in all nine assembly functions. The Rust caller uses scratch space separately.

Times are ns per tile, median of five runs of 55 sweeps over 24,576 tiles. Both binaries used the same optimized standalone Rust harness and differed only in the assembly source. Before uses the schedule from `38d684cc`. Instruction counts include RET.

| bpw | M | Instructions before → after | Before ns | After ns | Speedup |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 58 → 46 | 3.903 | 3.472 | 1.12× |
| 2 | 4 | 93 → 80 | 5.970 | 5.736 | 1.04× |
| 2 | 8 | 139 → 126 | 9.013 | 8.623 | 1.05× |
| 2.5 | 1 | 78 → 57 | 5.464 | 4.372 | 1.25× |
| 2.5 | 4 | 113 → 91 | 7.533 | 6.712 | 1.12× |
| 2.5 | 8 | 159 → 137 | 10.574 | 9.522 | 1.11× |
| 3 | 1 | 92 → 63 | 6.633 | 4.917 | 1.35× |
| 3 | 4 | 127 → 97 | 8.701 | 7.180 | 1.21× |
| 3 | 8 | 173 → 143 | 11.744 | 10.067 | 1.17× |

### Projection latency and relative throughput

The two input × output shapes each have 3,145,728 weights. The Nano loader in this revision uses 768 × 4096. Each measurement applies a dense projection followed by squared ReLU using the same seeded synthetic MXFP4 matrix and inputs. STQ uses a separately packed copy of that matrix. Both orientations use the compact MXFP4 `up_rows` path for comparison. This does not measure sparse down projection. Timing includes activation preparation (STQ rotation and Q8 quantization, or MXFP4 compact input construction), matmul, scaling and activation. It excludes weight conversion, routing and I/O.

All times are **µs per batch**, median of three runs. Each run alternates STQ and MXFP4 order, discards four warmups and takes the median of 31 pairs. Cargo test profile, opt-level 2. Old uses the original assembly and Rust projection loop. New includes the assembly schedule, batch specialization, inlined dispatch and four-lane NEON scaling. Rust uses the portable decoder and scalar scaling. Each ratio divides the named baseline time by new STQ time, so **below 1× means STQ was slower**. MXFP4 retained a clear lead at M8 for 2.5 and 3 bpw. Treat small differences around 1× as ties.

| Input × output | bpw | M | Rust µs | Old µs | New µs | MXFP4 µs | vs old | vs Rust | vs MXFP4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 × 3072 | 2 | 1 | 6243.3 | 210.9 | 123.6 | 168.5 | 1.71× | 50.52× | 1.36× |
| 1024 × 3072 | 2 | 4 | 9774.1 | 426.4 | 276.5 | 301.5 | 1.54× | 35.34× | 1.09× |
| 1024 × 3072 | 2 | 8 | 14037.2 | 725.0 | 488.6 | 494.0 | 1.48× | 28.73× | 1.01× |
| 1024 × 3072 | 2.5 | 1 | 6375.2 | 251.2 | 148.4 | 168.6 | 1.69× | 42.95× | 1.14× |
| 1024 × 3072 | 2.5 | 4 | 10883.7 | 464.3 | 302.2 | 302.0 | 1.54× | 36.01× | 1.00× |
| 1024 × 3072 | 2.5 | 8 | 15106.7 | 767.6 | 642.5 | 493.3 | 1.19× | 23.51× | 0.77× |
| 1024 × 3072 | 3 | 1 | 6364.2 | 278.0 | 161.0 | 168.3 | 1.73× | 39.54× | 1.05× |
| 1024 × 3072 | 3 | 4 | 11083.6 | 493.9 | 310.9 | 302.5 | 1.59× | 35.65× | 0.97× |
| 1024 × 3072 | 3 | 8 | 18063.7 | 798.3 | 641.6 | 492.6 | 1.24× | 28.15× | 0.77× |
| 3072 × 1024 | 2 | 1 | 6233.7 | 204.7 | 116.5 | 152.8 | 1.76× | 53.53× | 1.31× |
| 3072 × 1024 | 2 | 4 | 9726.9 | 384.9 | 236.9 | 271.7 | 1.62× | 41.06× | 1.15× |
| 3072 × 1024 | 2 | 8 | 15343.4 | 642.8 | 402.3 | 422.2 | 1.60× | 38.14× | 1.05× |
| 3072 × 1024 | 2.5 | 1 | 6380.1 | 245.1 | 141.1 | 152.8 | 1.74× | 45.21× | 1.08× |
| 3072 × 1024 | 2.5 | 4 | 10808.5 | 422.7 | 260.9 | 271.5 | 1.62× | 41.43× | 1.04× |
| 3072 × 1024 | 2.5 | 8 | 16809.3 | 684.5 | 565.3 | 422.0 | 1.21× | 29.74× | 0.75× |
| 3072 × 1024 | 3 | 1 | 6403.1 | 272.1 | 153.8 | 152.8 | 1.77× | 41.65× | 0.99× |
| 3072 × 1024 | 3 | 4 | 11051.9 | 451.8 | 272.5 | 271.5 | 1.66× | 40.55× | 1.00× |
| 3072 × 1024 | 3 | 8 | 15240.3 | 714.0 | 568.3 | 423.6 | 1.26× | 26.82× | 0.75× |

All 90,000 random integer tiles matched the oracle. The raw FP32 projection hashes before squared ReLU matched the portable path for all 18 cases (0 ULP). This checks decoder and accumulation parity for identical STQ bytes. STQ conversion from MXFP4 remains lossy.

To repeat on the M2, build before pinning the test process. Compare the final hash on each PROJ line across builds. The two timing fields on those lines are STQ and MXFP4 nanoseconds.

```sh
export RUSTFLAGS="-C target-cpu=native"
for features in '' portable-stq; do
  cargo test --locked -p nemoexp --lib --features "$features" --no-run
  taskset -c 7 cargo test --locked -p nemoexp --lib --features "$features" bench_projection -- --ignored --nocapture
done
rustc --cfg nemo_stq_asm --edition=2021 --test -O -C target-cpu=native crates/nemoexp/src/stq/kernel.rs -o "$TMPDIR/stq-test"
taskset -c 7 "$TMPDIR/stq-test" bench_tiles --ignored --nocapture
llvm-objdump -d "$TMPDIR/stq-test" | sed -n '/<oxe_stq_[148]_[456]>:/,/ret$/p'
```
