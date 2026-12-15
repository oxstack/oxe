# V072 · GGUF transformer families

The new families share the quantized CPU engine, prompt prefill, strict greedy SAM verification and KV replay. Choose a text GGUF with a supported tokenizer, template and matrix layout. The CPU projection kernels cover Q3_K, Q4_K, Q5_K, Q6_K and Q8_0. Missing output heads reuse the token embedding matrix.

| GGUF architecture | Model family | Features |
| --- | --- | --- |
| `llama` | Llama 3.x, Mistral, compatible distills | GQA, interleaved RoPE, optional sliding window, linear, Llama 3 and YaRN scaling, frequency factors |
| `llama` with experts or `mixtral` | Mixtral | Routed top-K softmax, optional window |
| `qwen2` | Qwen 2.5, Coder and compatible distills | NeoX RoPE, optional Q/K/V biases before rotation |
| `qwen3` | Qwen 3 dense | NeoX RoPE and per-head Q/K normalization |
| `qwen3moe` | Qwen 3 sparse | Q/K normalization, top-K routing, configurable renormalization, optional shared expert and dense prefix |
| `gemma2` | Gemma 2 | Scaled embeddings, GeGLU, post-projection norms, attention and final caps, alternating windows |
| `gemma3` | Gemma 3 text | Scaled embeddings, GeGLU, post-projection norms, Q/K normalization, local/global RoPE bases and window pattern |
| `phi3` | Phi-3, 3.5 and compatible Phi-4 | Checked row views of fused QKV and gate/up, partial NeoX rotation, short/long factors |
| `qwen35`, `qwen35moe`, `minicpm5_moe`, `nanbeige` | Existing families | Retain their specialized descriptors and execution paths |

Standard Gemma GGUFs already contain the unit shift in the norm weights. The pinned llama.cpp converter applies it during export. oxe multiplies by the stored values directly.

## Verification on M4 Pro

The pure Rust fixture test ran in 0.59 s with Hexagon emulation enabled. Each file is under 200,000 bytes with two layers, width 32, two query heads, one KV head, FFN width 256, 64 tokens and Q8_0 projections. Sparse fixtures use two of three experts.

- All ten passed the final-row M=8 versus eight M=1 comparison with identical argmax and maximum absolute logit error below 1e-4. The test also compares restored KV continuation logits and every committed greedy SAM token against plain decoding.
- The Metal probe executed six projection groups per dense model and four per sparse model with the same final-row tolerance. It lowers the dispatch threshold to eight rows for the test. Production `OXE_METAL_PREFILL=1` can offload eligible packed Q4_K, Q6_K and Q8_0 groups at 128–4096 rows, with a 64 MiB staging limit for whole groups. Attention, residuals, normalization and routing stay on CPU. These families have no default resident Metal graph.
- At 32 rows the Hexagon emulator executed four or six calls on each of eight non-Gemma fixtures. All eight matched CPU argmax with worst maximum absolute error 0.021233 (rounded up). Gemma uses CPU fallback for this backend. Physical Hexagon throughput and full-size model performance remain unmeasured.

The flash-enabled server also passed loopback HTTP smoke tests. After registering the ten fixtures with `oxe models add`, `oxe doctor --json` reported healthy with 30 model variants. All ten served both JSON completions and SSE streams through `oxe serve`. The 193-token prompt was fully cached on replay in every family. Greedy responses were identical with Metal prefill enabled and disabled, with a limit of 16 output tokens. These fixtures use a minimal embedded template. Windowed and softcapped attention require F16 KV.

## Offline llama.cpp differential

The reference used [llama.cpp a4b2f3b](https://github.com/ggml-org/llama.cpp/tree/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) with flash attention disabled and context 512. At each teacher-forced position in `3 5 7 9 11 3 5 7`, compare all 64 logits from oxe CPU decode to llama.cpp Q8_0 CPU, Q8_0 Metal and FP32 CPU decode. The FP32 run expands the same quantized weights with llama.cpp and uses F32 K/V. It measures arithmetic differences against the same weights. Each backend matched **80/80** top-1 tokens. Values below are rounded maximum absolute differences and mean KL(reference ‖ oxe) in nats.

| Fixture | CPU max | CPU KL | Metal max | Metal KL | FP32 max | FP32 KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gemma2-tied | 0.015444 | 7.366e-06 | 0.014049 | 9.252e-06 | 0.014336 | 9.262e-06 |
| gemma3-tied | 0.017279 | 1.304e-05 | 0.022647 | 1.954e-05 | 0.022965 | 1.969e-05 |
| llama-dense | 0.015181 | 5.526e-06 | 0.016245 | 9.397e-06 | 0.016173 | 9.480e-06 |
| llama-moe | 0.013964 | 8.279e-06 | 0.013353 | 9.927e-06 | 0.013384 | 1.008e-05 |
| llama-tied | 0.021765 | 1.534e-05 | 0.019747 | 1.928e-05 | 0.019740 | 1.926e-05 |
| phi3-dense | 0.016808 | 6.586e-06 | 0.021220 | 1.648e-05 | 0.021132 | 1.631e-05 |
| qwen2-dense | 0.017880 | 8.008e-06 | 0.017788 | 1.136e-05 | 0.017810 | 1.129e-05 |
| qwen3-tied | 0.018191 | 9.019e-06 | 0.020742 | 9.974e-06 | 0.020698 | 9.975e-06 |
| qwen3moe-moe | 0.014429 | 8.884e-06 | 0.025201 | 2.041e-05 | 0.025160 | 2.034e-05 |
| llama-moe-swa | 0.014953 | 7.319e-06 | 0.015130 | 1.005e-05 | 0.015352 | 1.022e-05 |

The pinned llama.cpp Llama graph ignored `llama.attention.sliding_window`. Its unrestricted CPU run on `llama-moe-swa` matched 8/8 winners but reached 0.522936 maximum error. For that row the harness evicts keys older than the four-token window while preserving absolute positions. The full-history control uses the same weights. The two oxe runs agree through position four and diverge thereafter.

These checks cover the synthetic configurations above. They leave production checkpoint compatibility, long-context scaling, original unquantized model accuracy and market coverage unverified.

### Reproduce

Set `LLAMA_SRC` to the pinned source tree and `LLAMA_LIB` to its shared-library directory. Run from the oxe checkout on Apple Silicon.

```sh
set -eu
out=$(mktemp -d)
GGUF_FIXTURE_EXPORT="$out" cargo +1.100.1 test --locked -p model \
  --features npu-prefill --lib universal_transformer_families -- --nocapture
clang++ -std=c++17 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  tools/lab/gguf_reference.cpp -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -o "$out/ref"
cd "$out"
for backend in '' '--metal' '--fp32'
do
  ./ref $backend gemma2-tied gemma3-tied llama-dense llama-moe llama-tied \
    phi3-dense qwen2-dense qwen3-tied qwen3moe-moe
  ./ref $backend --window4 llama-moe-swa
done
```
