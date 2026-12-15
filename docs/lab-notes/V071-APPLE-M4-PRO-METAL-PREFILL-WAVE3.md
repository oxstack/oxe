# Apple M4 Pro resident Metal prefill, Wave 3A

**Experimental, off by default.** MiniCPM5 and Nanbeige now prefill eligible cold prompts in one Metal command buffer. Both improve on the [Wave 2](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE2.md) projection path. Neither reaches llama.cpp prompt throughput. Qwen4 still runs Wave 2. The speed and CPU agreement gates remain open.

## Live HTTP comparison

Apple M4 Pro, 8 performance and 4 efficiency cores, 48 GiB, macOS 27.2.1. Each cell gives **oxe strict / llama.cpp Metal**. PP and decode are server tok/s. Wall includes the HTTP round trip in milliseconds. Summary requests generate 64 tokens, edits 192. Warm edits repeat the cold input with caching enabled. oxe reuses the full prompt there. A dash omits warm PP because the engines process different remaining token counts.

| Model | Prompt | Input | PP | Decode | Wall ms |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | Summary | 2,129 | 615.3 / 898.3 | 77.8 / 91.6 | 4,287 / 3,064 |
| MiniCPM5 | Cold edit | 983 | 596.5 / 932.3 | 86.0 / 95.2 | 3,881 / 3,064 |
| MiniCPM5 | Warm edit | 983 | — | 225.5 / 96.1 | 853 / 2,002 |
| MiniCPM5 | Summary | 3,942 | 655.0 / 835.7 | 64.4 / 86.7 | 7,014 / 5,450 |
| Qwen4 | Summary | 5,548 | 205.8 / 562.5 | 58.4 / 41.9 | 28,054 / 11,383 |
| Qwen4 | Cold edit | 985 | 269.3 / 574.7 | 146.5 / 42.4 | 4,969 / 6,216 |
| Qwen4 | Warm edit | 985 | — | 159.9 / 42.9 | 1,203 / 4,508 |
| Nanbeige | Summary | 2,414 | 293.9 / 350.8 | 35.4 / 34.1 | 10,029 / 8,735 |
| Nanbeige | Cold edit | 1,066 | 305.9 / 371.0 | 56.8 / 36.0 | 6,864 / 8,181 |
| Nanbeige | Warm edit | 1,066 | — | 88.7 / 36.0 | 2,167 / 5,343 |

[Machine-readable results](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE3.json) include the request and response hashes, usage, timing fields, peak RSS and idle CPU for the timed runs. These are individual measurements. The first speculative series overlapped an example build on Nanbeige. Plain runs were correctness checks and overlapped other work. The table uses the repeat speculative series after builds and tests completed. Its 16 response hashes matched the first series. The JSON retains both series and a separate earlier projection control.

## Strict checks

All 16 strict speculative responses matched plain decoding on the same build by content SHA-256, finish reason and usage. Only **9/16** matched the [Wave 2 plain CPU hashes](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE2.json). All seven changed responses used resident prefill or reused its KV. Generated sequences can change speculative acceptance and decode speed. The measurements do not establish zero decode regression.

For each summary the independent audit compared 64 full-vocabulary distributions at identical prefixes, following the Metal-prefilled target's greedy tokens with CPU decode on both sides. KL is the mean of KL(CPU ‖ candidate) in nats. Qwen4's separate projection control matched all 64 rows by SHA-256.

| Resident prompt | Top-1 agreement | Mean KL | Mean cosine | Max absolute logit error |
|---|---:|---:|---:|---:|
| MiniCPM5 2,129 | 59/64 | 0.021730 | 0.989137 | 3.4874 |
| MiniCPM5 3,942 | 61/64 | 0.016986 | 0.992056 | 6.1293 |
| Nanbeige 2,414 | 62/64 | 0.002893 | 0.999559 | 2.4867 |

**Nanbeige integer diagnostic.** The CPU rounds the Q8_K product before integer conversion on complete four-row panels. Its scalar tail uses one biased FMA. Applying the scalar rule everywhere caused the first disagreement at layer 1. Applying the panel rule everywhere moved it to token 2,413 at layer 21, zero-based. Selecting the correct rule per row matched all 704 K/V head planes and the full prompt logit hash at 2,414 tokens. The shared-KV handoff then matched all 64 CPU-decode logit rows byte for byte, with zero KL. The standalone all-GPU verifier still fails bitwise trajectory parity despite 65/65 greedy agreement. Its audited integer prefill ran at 101.4 tok/s. The HTTP experiment uses the faster floating-point graph.

## Execution and limits

- The server skips optional intermediate checkpoints for eligible cold prompts that fit a single ubatch. It lends the target KV arena exclusively to Metal, waits once and publishes the cursor only on finite logits and a valid winner. Failure clears the arena and falls back to configured prefill. Disk state is disabled for both experimental targets. CPU speculation and acceptance logic are unchanged.
- Packed weights and KV use shared mappings. K and V go directly into Nanbeige's head-major KV8 planes or MiniCPM5's F16 K and padded transposed V. Logits and draft taps still copy to engine buffers. MiniCPM5 stages embeddings on CPU. Neither model has a completely copy-free handoff.
- The graphs use 64×64×32 SIMD-group GEMM panels, fused rotation and cache writes, and causal 8×32 online attention. MiniCPM5 routes 16 of 160 experts on GPU, buckets tokens, runs grouped gate/up and down projections and combines in rank order. Gate/up share a dispatch and SwiGLU runs separately. On 2,129 synthetic activations with real weights, sampled minimum cosine versus CPU was 0.99987 at layer 1 (Q6_K down) and 0.99989 at layer 3 (Q4_K down).
- The pinned production ggml build disables Metal. The Qwen4 graph uses CPU custom operations including stateful recurrence. A backend switch alone cannot execute these callbacks on Metal. An isolated eight-row WY recurrence agreed with sequential GPU output and state within 7.46e-9 at 5,548 rows. The 37-row sequential check matched CPU bitwise. These synthetic checks do not cover live Qwen4 state handoff. The online KV8 attention fixture stayed within 0.000202 of its double-precision reference.
- [MTPLX](https://github.com/youssofal/MTPLX/blob/e7d32597646a98a00f74c04d64ec6c46961f068a/README.md) and the [local audit](MTPLX-CROSS-SILICON-AUDIT.md) informed the resident command and expert grouping design. There was no compatible local model pack. The listed Qwen4 Bare Speed pack needs 35.7 GB on disk, more than available. No MTPLX speed comparison is claimed.

## Reproduce

1. Follow the [Wave 2 build and manifest](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE2.md#reproduction) for the release server with flash and pinned llama.cpp. Use the [original model and request definitions](V070-APPLE-M4-PRO-VS-LLAMACPP.json) including Qwen4 prewarming, 16,384 context and the additional MiniCPM5 14,000-character slice. Use one server at a time.
2. Set `OXE_METAL=auto OXE_METAL_RESIDENT=1 OXE_METAL_PREFILL=1` on both speculative and plain oxe processes. Use temperature zero and the strict alias. Run summary, prose, code, cold edit and warm edit, then the longer MiniCPM5 summary. Verify the resident log lines for 2,129, 983, 3,942, 2,414 and 1,066 rows. Disable the resident graph with `OXE_METAL_RESIDENT=0`. The projection-only control also omits prose and code.
3. Build `cargo build --locked --release -p oxe-metal --examples`. Save the space-separated rendered IDs from `/apply-template` with `return_tokens=true`. Run `OXE_METAL_RESIDENT=1 target/release/examples/metal_resident MODEL.gguf IDS` without projection offload. Append `--integer` for the Nanbeige parity check. Run `metal_moe MODEL.gguf LAYER 2129` for the MiniCPM5 probe. Compile and run [the Metal fixture](../../tools/lab/macos/metal_prefill.mm) from the repository root using its header command.
