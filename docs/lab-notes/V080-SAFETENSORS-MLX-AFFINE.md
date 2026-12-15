# v0.8.0 foundation · mapped safetensors and MLX affine weights

This experimental CPU backend opens a local text checkpoint directly. It needs no Python, MLX runtime, download or repacking step. The examples assume a complete, immutable checkpoint directory.

```sh
oxe admission --model /path/to/checkpoint --json
oxe models add /path/to/checkpoint
oxe-server --model /path/to/checkpoint --port 8080
```

For a low-level greedy check, use `oxe gen --model /path/to/checkpoint --tokens 1,2,3 --n 8` with IDs appropriate to the model.

## Storage and admission

The reader takes an eight-byte little-endian unsigned header length, parses JSON from the read-only mapping and validates each shape against its dtype and half-open byte range relative to the end of the header. It accepts F32, F16, BF16, U32, I32, U8 and I8. It checks size arithmetic, natural alignment and full payload coverage before returning borrowed slices. The JSON tensor table is allocated. Tensor payloads stay mapped. Keep files unchanged until the engine exits.

A single checkpoint uses `model.safetensors`. For sharded weights, every tensor must agree with the shard basename in the `weight_map` of `model.safetensors.index.json`. The reader limits the index and combined shard headers to 16 MiB each and accepts at most 1024 shards. Catalog admission counts all mapped files and charges FP32 KV at eight bytes per layer, KV head and head dimension per token. The default context is the smallest of the training limit, 16384 positions and the 4 GiB KV budget. Explicit contexts also have a 131072-position ceiling.

The text path maps Llama, Mistral, Qwen2, Qwen3, Qwen3 MoE, Gemma 2 and Gemma 3 descriptors. It expects separate attention and feed-forward projections. It handles dense floating-point matrices, optional projection biases, per-head QK norm, individual or stacked switch experts and a tied output head when configured or absent. Unsupported shapes and quantization modes fail at load. The tokenizer translates HF BPE entries, merges, added tokens and special IDs into the existing tokenizer. Chat uses a supplied `chat_template.jinja` or a string template in `tokenizer_config.json`.

Byte-level checkpoints must specify a supported Llama 3, Qwen2 or Qwen3.5 split expression followed by byte mapping with prefix insertion and the ByteLevel regex disabled. An additional single-digit stage forces individual digits. Unsupported configurations fail during tokenizer loading. The backend also rejects `mlp_bias: true` and MLP projection `.bias` tensors. MLX quantization `.biases` remain supported.

## Arithmetic and strict decoding

For an output row of width K, the mapped weight has K/8 U32 words at four bits or K/4 words at eight bits. The lowest bits encode the first unsigned value. Each group of 32, 64 or 128 columns has one F16 or BF16 scale and additive bias. The matrix entry is `q * scale + bias`.

The scalar reference and strict NEON implementation use FP32 arithmetic, four accumulation lanes and the same pairwise final reduction. NEON expands four values at a time and reuses them across up to eight activation rows. The comparison kernel precomputes each activation group sum and evaluates `scale * dot(x, q) + bias * sum(x)`. This regrouping changes FP32 rounding. The activations are floating point, so integer dot instructions would require another representation or quantization step. Strict execution keeps the original activations.

Prefill processes up to 16 causal rows per batch. Greedy SAM verifies the anchor and up to 15 proposals together. It stops at the first target disagreement and rewinds KV before committing the accepted tokens to the automaton. Sampled requests use ordinary target sampling. Each engine owns its live KV and reusable prefix snapshots. Directory identities have a separate `safetensors:` namespace. Disk state and prefix serialization are disabled for this backend.

## Yoga microbenchmark

Snapdragon X Elite X1E80100, Linux aarch64, Rust 1.100.1, release profile, Oryon code generation. One low-priority thread, warm 1024 × 1024 packed matrix, group size 64, F16 parameters and sinusoidal FP32 activations. The table reports the median wall time of 11 calls in microseconds, including output allocation. The resident service stayed active. The final run followed the release suite. CPU placement and clock rates were uncontrolled.

| Bits | Input rows | Scalar | Strict NEON | Grouped NEON |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 4467.4 | 264.7 | 279.1 |
| 4 | 8 | 35754.0 | 567.4 | 853.8 |
| 8 | 1 | 4466.2 | 268.8 | 288.8 |
| 8 | 8 | 35760.4 | 570.9 | 861.2 |

Reproduce with `cargo run --release --locked -p oxe-safetensors --example affine`. Strict NEON was faster in all four cases. These measurements cover a cache-warm matrix only. They establish neither sustained model throughput nor a comparison with GGUF or Metal.

## Validation scope

The offline fixtures use two 64-wide layers with grouped-query attention, tied embeddings and deterministic packed weights. Cases cover single-file Llama 4-bit, sharded Qwen2 4-bit with QKV bias, sharded Qwen3 4-bit with QK normalization and sharded Llama 8-bit. The strict checks compare all eight prefill rows against individual steps, then compare greedy SAM and plain decoding with actual draft acceptance. They also exercise replay, cache ownership and invalid shard maps.

The tokenizer adapter covers a subset of Hugging Face pipelines. Arbitrary normalizers, Unigram vocabularies, multimodal inputs, custom architectures and GGUF-specific diagnostic commands are outside this path. The synthetic fixtures exercise scheduling and storage equivalence. Independent real-model logits, model-specific tokenizer equivalence and large-checkpoint memory profiles remain unverified. The native server supports OpenAI Chat. This checkout has no native Anthropic `/v1/messages` handler.

In additional local smoke tests, synthetic Mistral, Gemma 2, Gemma 3 and Qwen3 MoE directories each generated eight tokens via `oxe gen` with an untied F32 output head. The MoE case used three stacked switch experts with a dense F16 router. These were load and generation checks only. A separate loopback server returned HTTP 200 for cold and repeated strict OpenAI chat requests against synthetic Qwen2 and Mistral checkpoints with minimal templates. Both second requests reported `resume_src=ram`. The live service on port 8090 was left untouched.

## Results on Yoga

The Arch system toolchain provides Cargo and Rust 1.100.1 directly. Builds ran at nice level 19 with two jobs. The locked release suite for `oxe-safetensors`, `model`, `oxe-cli` and `server` finished with **820 passed, 0 failed and 59 ignored**. The five new focused tests took about 0.03 seconds combined on this host after compilation. Workspace formatting, all-target Clippy with warnings denied and the requested qwen4exp exclusion, both GGUF environment checks and the SDK tree scan passed.

Strict scalar and NEON outputs compared equal for 4 and 8 bits, F16 and BF16 parameters, group sizes 32, 64 and 128 and batches of 1, 3, 4, 8, 15 and 16. The separate grouped kernel stayed below 1e-5 absolute error on the scaled cosine inputs used by the test. That tolerance depends on activation magnitude. The strict prefill and individual-step logits compared equal throughout the eight-token fixtures. SAM matched all 24 plain greedy tokens in each case.
