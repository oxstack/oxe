# NemoChonk Nano foundation

This crate provides metadata checks and single-token math for the
[Nano 95B preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
Execution, tensor admission, cache policy and scheduling belong to the engine.

## Input contracts

- `Descriptor::from_params` accepts the original JSON bytes. The small test
  fixture retains the validated fields. The 72 stages form 40 trunk blocks.
  Block 40 is a separate attention/MoE draft block reused at depth three.
- `Descriptor::from_gguf` checks the combined export's metadata against that
  geometry, including every KV, dense and expert width. The converter encodes
  the mixer via the KV head count and folds wide residual logits into weights.
  Apply the sigmoid transforms in `gdp_ref` only to original logits. The
  descriptor does not verify individual tensor payloads.
- `gdp_ref::step` takes one head's normalized query and keys, values,
  decay multiplier and three update coefficients. The caller keeps a
  64 × 128 state per head and supplies scratch and output buffers. Capture
  both reads before the mixer write, then RMS-normalize each separately.
- MXFP4 rows use GGML order. Each 17-byte block contains an exponent and
  16 bytes pairing inputs j and j+16. Raw checkpoint code bytes need conversion
  to this layout before use. `gemv` keeps FP32 inputs. `gemv_i8` takes
  already quantized signed inputs and FP32 block multipliers. Its integer dot
  has its own scalar oracle. Quantizing FP32 inputs changes the computation.
- `PackedW2` owns at most one expert's down projection. The engine must
  budget both the source and the packed copy during admission. For finite
  weights, skipping zero activations preserves the dense FP32 AXPY order.
- E4M3FN rows use a separate UE8M0 scale array in row-major block order.
  Both signs of magnitude 127 encode NaN. UE8M0 exponent 255 encodes NaN,
  whereas GGML MXFP4 uses a finite half-scale for exponent 255.

## Microbenchmark

Run `cargo test --locked --release -p nemoexp --lib bench_expert -- --ignored --nocapture`.
Each number is the median of 41 single-thread timings after five warmups.
The synthetic 768 → 4096 → 768 projections are measured separately.
Packing, input quantization and activation generation are outside the timer.
GB/s counts logical packed weight bytes per second. For sparse down projections
it counts codes for active neurons plus scales for blocks containing any
active neuron. Cache-line traffic and end-to-end inference speed require
separate measurements.
