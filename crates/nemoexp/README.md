# NemoChonk Nano preview

This experimental CPU engine runs the text trunk and the native MTP layer.
It accepts the Mistral preview directory with four indexed consolidated
safetensors shards and Tekken, or the ggml-org 41-block MXFP4 GGUF.
The vision encoder and projector are unused.

```sh
oxe models add /models/NemoChonk-Nano-95B-A7B-Preview --id nano
oxe run nano "What is a delta rule?"
oxe serve --model /models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --listen 127.0.0.1:8087
```

Direct paths also work with `oxe run`. A direct launch uses the temporary
model alias `local`. The default context is 8192. Use `--ctx-size` on
oxe-server to change it. Pass `--spec-type none` for plain decode or
`--flash-hotset /path/to/nano-hotset.bin` to persist expert IDs for the
next launch. Give Nano its own hotset file.

## Storage and memory

The official shard headers describe BF16 text matrices, F32 router biases,
and U8 packed routed weights with separate exponent bytes. As in the
[upstream converter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/nemochonk.py),
BF16 tensors with training scales are used directly. The loader also
supports E4M3FN matrices with one UE8M0 scale per 32 input columns.
FP32 arithmetic is used for the head and recurrent state.

The checked dense plan includes embeddings and output weights. It totals
10,154,430,910 bytes for the Mistral headers and 10,251,125,308 bytes for
the GGUF headers. Admission subtracts these bytes, the context budget
(11,520 bytes per position for nine FP16 attention/indexer caches plus
512 bytes for bookkeeping), and 3 GiB of headroom from available memory.
Linux considers finite cgroup limits. Each expert slot uses 3,342,336 bytes.
The minimum of 80 slots covers eight disjoint top-ten routes. Cold reads
run on three workers using page-aligned direct preadv on Linux with a
buffered fallback. Only expert IDs are persisted.

## Verification

Use temperature zero and `"verify": true` to compare the committed rows
with plain decoding on the same engine. The server limits replay to 4096
prompt and 256 output tokens. `"exactness": true` requests just the digest.
Both protocols report receipts under `timings`.

The unit fixture retains the stage pattern and scales down tensor widths,
expert count, vocabulary and DSA top-k inside the test. It checks the two
weight encodings, cache eviction, multi-position verification, MTP and
rollback. Production descriptor checks stay fixed to the preview geometry.
The fixture cannot establish full-checkpoint numerical parity with
llama.cpp or live throughput.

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
