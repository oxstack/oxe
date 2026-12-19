# Experimental OXSTQ1 routed experts

Use this local format to fit more Nano routed experts in the same cache. It is lossy. Creating a pack does not activate it. Standard sessions keep their existing MXFP4 experts and dense policies.

## Use

From the workspace root, pass the original Nano GGUF or safetensors checkpoint directory and a new output path.

```sh
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- /models/nano /models/nano.stq 2.25
```

Choose `2`, `2.5` or `3` for uniform payload rates. Use `2.25` or `mixed-2.5` to assign 3-bit codes to the highest-energy quarter or half of experts and 2-bit codes to the rest. Energy is the sum of squared MXFP4 weights over both projections. This is a sensitivity proxy. Mixed conversion makes an extra checkpoint pass. Conversion holds one expert and its working buffers at a time, parallelizes row tiles and publishes the temporary file without overwriting a destination.

Open with `nemoexp::Engine::open_stq(checkpoint, pack, context, available_bytes)`. The base checkpoint supplies all other weights under the existing dense policy. The pack is tied to the same checkpoint identity as the Nano loader, including canonical paths and file metadata. Moving or touching checkpoint files may require repacking. A distinct plan fingerprint separates snapshots. The API is local only. It bypasses MXFP4 sidecars and rejects MXFP4 warmup hints and profiles.

## Layout and accounting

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

The STQ file adds 490,056 header bytes. The table excludes dense weights, KV, working memory and OS page cache. These are byte counts, not measured hit rates. The loader reserves 4 MiB for the STQ index, header and scratch before budgeting arena space.

## Reproduce

```sh
cargo test --locked -p nemoexp --lib stq::tests::full_shape -- --ignored --nocapture
rustc --edition=2021 --test -O --target aarch64-unknown-linux-musl -C linker=rust-lld crates/nemoexp/src/stq/kernel.rs -o /tmp/stq-test
qemu-aarch64 -cpu max /tmp/stq-test
llvm-objdump -d /tmp/stq-test | sed -n '/<oxe_stq_[148]_[456]>:/,/ret$/p'
```

The full_shape benchmark uses four synthetic MXFP4 experts per shape and eight input rows per expert. It measures rotated weight error, cosine, top-coordinate agreement and softmax KL from the reference expert output to the STQ output. These proxies cannot establish generation quality or model perplexity. Expert rows/s excludes packing, routing and storage. QEMU tests integer parity and cannot establish Snapdragon throughput.

## Native Apple M2 measurements

Apple MacBook Air M2, Asahi Linux ARM64, one performance core (CPU 7), Rust 1.100.1, native CPU code generation. **Snapdragon X measurements on Yoga are pending.** These are warm, single-core synthetic projection measurements. They do not predict generation speed, model quality or cache hit rates.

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
rustc --edition=2021 --test -O -C target-cpu=native crates/nemoexp/src/stq/kernel.rs -o "$TMPDIR/stq-test"
taskset -c 7 "$TMPDIR/stq-test" bench_tiles --ignored --nocapture
llvm-objdump -d "$TMPDIR/stq-test" | sed -n '/<oxe_stq_[148]_[456]>:/,/ret$/p'
```
