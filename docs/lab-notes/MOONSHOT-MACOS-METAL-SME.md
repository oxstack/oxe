# Native Apple matrix and Metal experiments

Apple M4 Pro (12c, 48 GiB, macOS aarch64). Preview based on `d04e144`.
The [previous measurements](V070-MACOS-APPLE-M4-PRO.md) cover isolated
kernels. The 246 GB/s Q6_K result measures a weight stream. A complete
request also runs the draft, verifier, attention, sampling and synchronization.

## End-to-end results

Release build with Rust 1.100.1 and Apple Clang 21 on macOS 27.2.1.
Timings are medians of five fresh server processes per mode for MiniCPM5
and Nanbeige and three for Qwen4. Modes were interleaved, with one request
per process. Each request generated 65 tokens.
The server reports whole-prompt prefill and decode separately. Wall time
is the Python client round trip, excluding launch and weight loading.
RSS is the largest process high-water mark in that group, including
file-backed pages. Qwen4 downloaded during the first two model tests. No other
benchmark or build ran during these timing groups. See the
[request, measurements and SHA-256 evidence](MOONSHOT-MACOS-METAL-SME.json).

| Target and draft | Input | Mode | Prefill tok/s | Decode tok/s | Wall s | Peak RSS GiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| MiniCPM5 Q4_K_M + DSpark | 323 | off | 393.06 | 127.84 | 1.338 | 10.10 |
| MiniCPM5 Q4_K_M + DSpark | 323 | auto | 421.37 | 127.56 | 1.302 | 10.09 |
| MiniCPM5 Q4_K_M + DSpark | 323 | on | 347.29 | 106.42 | 1.568 | 10.11 |
| Nanbeige Q6_K + DFlash2 Q4_K_M | 406 | off | 157.91 | 42.87 | 4.112 | 5.01 |
| Nanbeige Q6_K + DFlash2 Q4_K_M | 406 | auto | 156.88 | 43.06 | 4.108 | 5.01 |
| Nanbeige Q6_K + DFlash2 Q4_K_M | 406 | on | 150.31 | 41.89 | 4.266 | 5.02 |
| Qwen4 UD-Q4_K_S + DFlash2 BF16 | 376 | off | 244.24 | 80.70 | 2.354 | 19.40 |
| Qwen4 UD-Q4_K_S + DFlash2 BF16 | 376 | auto | 264.91 | 83.69 | 2.208 | 19.18 |

MiniCPM5 prefill improved **7.2%** with automatic SME dispatch. Its decode
path stayed on ARM64. The audit logged a 320×160×2048 FMOPA projection,
with three remaining tokens handled by CPU. Nanbeige lacks that router
and used the same CPU path under off and auto. Draft counts vary with
the adaptive verifier, so small decode differences between those modes
should be treated as run variation. The repeated Rust functions make this
a favorable speculative workload. These rates are specific to that prompt.

Forced Metal reduced throughput for MiniCPM5 and Nanbeige. The audit confirmed
successful dense, verify and decode submissions on both. MiniCPM5 also
submitted eight expert panels with a padded width of 124 rows. For each
model, all 15 timed outputs and all three audits had identical generated
IDs. Across modes the SHA-256 digests of the full logit streams matched
exactly, covering 65 × 130,560 MiniCPM5 and 65 × 166,144 Nanbeige values.
This gives zero observed ULP difference and 65/65 greedy top-1 matches
on each tested trajectory.

Qwen4 used its separate CPU engine for both settings. Treat the difference
between those runs as variability. Prewarming all 256 experts in each of
40 layers and building the 18.06 GiB R4 sidecar were outside the request
timer. The BF16 draft checkpoint ran with the engine's Q4_K quantization.
All six timings and both audits produced the same 65 token IDs. The two
audits matched bitwise across 65 × 248,320 logits.

In three additional auto runs each for MiniCPM5 and Nanbeige, direct loopback curl time less
server prompt and decode time had a median of 1.37 ms for each model.
This includes tokenization and response handling. The Python wall times
above also include client-side setup. After two seconds of settling, both
auto servers accumulated less than one observable CPU time tick over five
seconds at 0.01 s resolution. These were direct, nonstreaming completions.
SSE, proxying, chat rendering and long resident sessions were outside
the measurement.

## Kernel checks

All times below are measured on this host and include the input layout
work done by the tested call. CPU microkernel controls use one worker.

| Shape and repetitions | CPU | Accelerator | Check |
| --- | ---: | ---: | --- |
| F32 router 256×160×2048, 10 calls | 43.618 ms | FMOPA 2.306 ms | bitwise, padded strides |
| int8 32×128×4096, chunks of 256, 40 calls, separate mul/add | 3.123 ms | SMOPA 0.825 ms | bitwise |
| Same int8 shape with fused updates | 3.142 ms | SMOPA 0.654 ms | bitwise |
| Q4_K 128×1024×2048, one call | 2.052 ms | Metal 3.914 ms | bitwise |
| Q6_K 128×1024×2048, one call | 2.716 ms | Metal 2.032 ms | bitwise |
| Q8_0 128×1024×2048, one call | 1.652 ms | Metal 3.313 ms | bitwise |

The Metal rows compare a warm synchronous command against a single CPU
kernel. Beating one CPU worker on Q6_K did not translate to beating the
eight-worker server. The SMOPA probe uses prepacked operands. The separate
Ideogram `wide` test includes quantization and packing of synthetic
1024×2048 inputs and 1024×2048 weights. Median of three seven-run medians
in milliseconds. Every output matched SMMLA bit for bit.

| Workers | CPU | SME with nonblocking CPU fallback |
| ---: | ---: | ---: |
| 1 | 10.755 | 2.911 |
| 8 | 1.869 | 1.829 |
| 12 | 4.591 | 4.608 |

The clear gain is on one worker. The 12-worker result is effectively
flat. This measures one projection. Full image generation was untested.

## What runs

* `OXE_METAL=off` keeps the ARM64 CPU reference, including the existing
  SMMLA and dot-product assembly.
* `auto` is the macOS arm64 default. The dispatch checks both
  `hw.optional.arm.FEAT_SME` and `hw.optional.arm.FEAT_SME2`. The ACLE
  functions own streaming and ZA state and require 16 streaming f32 lanes.
  Unsupported devices and busy matrix hardware fall back to CPU. The
  streaming translation unit disables ordinary SVE because the prologue
  executes outside streaming mode.
* `on` also tries Metal. The Rust planner submits up to eight independent
  projections together. An Objective-C++ bridge caches seven specialized
  pipelines and uses shared, page-aligned views of the existing packed
  weights. Activations are staged. Output is copied only after successful
  completion. The CPU recomputes a failed group. A submission caps activation
  and output buffers at 64 MiB in total. No persistent GPU copy of the
  model, Python runtime or MLX dependency is needed.

A command buffer covers a parallel group such as Q/K/V, eight routed down
panels, or the first worker's multi-row head partition. Other workers
compute disjoint columns. The graph still returns to CPU at dependencies
including attention, routing, activation quantization, sampling and KV
commit. A whole transformer layer or speculative round can therefore issue
several command buffers. This is a partial implementation of the
[architecture audit](https://github.com/oxstack/oxe/blob/1fe9b94744d72d1baef26718db6526ff333f7815/docs/lab-notes/MTPLX-CROSS-SILICON-AUDIT.md) proposal. The Metal
path uses SIMD-group integer reductions, without reduced-precision matrix
operations. The separate Qwen4 engine and VAE do not dispatch these panels.

## Numerical contract

The F32 router uses sixteen independent FMA chains per dot. Four ZA tiles
accumulate a horizontal lane at a time, followed by the NEON reference's
pairwise reduction. Transposition and up to 64 weight rows of scratch are
included. The 160-channel MiniCPM5 router is one scheduling unit so other
workers can process shared projections. Tails use the original dot kernel.

The int8 kernel unzips existing 8-byte SMMLA groups into two four-byte
SMOPA operands. It computes four 16×16 tiles per iteration, preserving the
chunk scale order and the caller's fused or separate multiply/add choice.
It does not change which Ideogram projections use int8. The strict float
image reference stays intact. A nonblocking lease keeps competing workers
on SMMLA. With all workers using SME, an eight-worker Ideogram wide
projection regressed from 1.84 to 2.54 ms in an early trial.

Metal uses the original quantized activations. The Q4_K decode and routed
paths round after each scaled 32-code subblock and then subtract the bias.
Dense Q4_K applies bias before the block contribution. Contraction must
stay disabled for the separate updates. Q8_0 explicitly uses FMA. The
initial generic implementation differed on 833 of 1,024 Q4_K decode
outputs. After correcting the rounding order, all three types matched
bitwise for 1, 4, 16 and 128 rows at K=2048 and 1,024 output channels.
The paired four-row test also checks independent GEMV rounding. Routed
rows share decoded weights within a four-token tile. Longer lists read
the panel again per tile.

## Workload and reproduction

Run from a release checkout with the [macOS prerequisites](V070-MACOS-APPLE-M4-PRO.md),
including the pinned production ggml archive for Qwen4.

```sh
export OXF_GGML_PROD="$HOME/.cache/oxe/ggml-prod"
cargo build --release --locked -p server --features flash --bin oxe-server
cargo test --release -p kernels-sys --lib router_fmopa -- --ignored --nocapture
cargo test --release -p kernels-sys --lib metal_projections -- --ignored --nocapture
cargo test --release -p int8-gemm --lib smopa_panel -- --nocapture
for mode in off auto; do
  OXE_METAL=$mode cargo test --release -p image-dit --lib apple_wide -- --ignored --nocapture
done
```

Use these Hugging Face repositories and filenames. Model downloads remain
outside the checkout. The files were checked against the LFS SHA-256 values.

| Repository | GGUF |
| --- | --- |
| openbmb/MiniCPM5-15B-A2.5B-GGUF | MiniCPM5-15B-A2.5B-Q4_K_M.gguf |
| openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF | MiniCPM5-15B-A2.5B-DSpark.gguf |
| Nanbeige/Nanbeige4.3-3B-GGUF | Nanbeige4.3-3B-Q6_K.gguf |
| Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF | Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf |
| unsloth/Qwen4-35B-A3B-GGUF | UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-0000{1,2}-of-00002.gguf |
| gufo-org/Qwen4-35B-A3B-DFlash2-GGUF | Qwen4-35B-A3B-DFlash2-BF16.gguf |

```sh
OXE_BATCH_MAX_SEQS=1 OXE_METAL=auto target/release/oxe-server \
  --host 127.0.0.1 --port 18473 --ctx-size 1024 --no-idle-reprefill \
  --oxe-npu-prefill none --oxe-cpus 0-7 --spec-draft-n-max 7 \
  --model "$HOME/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" \
  --spec-type draft-dspark --draft-model "$HOME/models/MiniCPM5-15B-A2.5B-DSpark.gguf"
```

For the other pairs change the filenames and use `--spec-type draft-dflash2`.
Qwen4 takes shard one plus `--engine qwen4 --flash-threads 8 --flash-threads-batch 8`.
Use the `fresh` Rust completion in [wave5_spec.py](../../tools/lab/wave5_spec.py).
POST to `/completion` with temperature 0, n_predict 65, return_tokens and
ignore_eos true, cache_prompt false. Run one request per fresh process
to avoid reusing draft history. Keep the weight cache. Require strict
mode and cache_n=0. Use a separate `OXE_TRIPLE_AUDIT=1` process for full
logits. Hash generated token IDs as little-endian u32. These checks cover
this greedy trajectory. They do not certify other prompts, sampled decoding
or persisted KV bytes.

## Validation

Native macOS checks passed with `cargo fmt --check`,
`cargo clippy --workspace --all-targets -- -D warnings` and
`cargo test --workspace --locked` (1,581 passed, 111 ignored, zero failures).
The two `env_documented` tests passed. The hardware probes above ran
separately. With LLVM and a Linux GNU sysroot the cross-check passed
for `cargo check --locked --target aarch64-unknown-linux-gnu --bin oxe --bin oxe-server -p int8-gemm -p oxe-cli -p server`.
Linux runtime performance and linking remain untested.

## Lessons for Linux

1. Price command submission, packing and synchronization together. The
   first Nanbeige Metal audit that assigned entire dense projections to
   the GPU took 24.1 s for 406 prompt tokens. Split ownership lets CPU
   workers make progress during the same submission. For FastRPC, reserve
   independent panels in the existing command list and retain slot headroom.
2. Keep separate numerical tests for dense and routed arithmetic. Sharing
   integer dots is safe only if every path retains its own floating-point
   epilogue. Apply the same tests to Borealis subgroup panels.
3. Measure contention before increasing matrix worker counts. A CPU
   fallback can process work while a shared matrix unit is occupied.
   The Apple numbers do not establish a speedup on Snapdragon.
