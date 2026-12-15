# Apple M4 Pro Metal prefill, Wave 4A

The branch started at Wave 3A (`43896f8`) and moved to its merged base (`9889e21`), then rebased on `ee7bea7`. The [measurement file](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.json) separates live server timings, shader profiles and numerical comparisons. The profiling mode inserts submission boundaries and changes scheduling. Exclude those runs from throughput comparisons.

## Live HTTP comparison

Apple M4 Pro with 48 GiB, 8 performance and 4 efficiency cores, macOS 27.2.1. Each pair gives **oxe strict / llama.cpp Metal**. These are whole HTTP requests from the same prompt manifest. Throughput is in tokens per second. Wall time includes the HTTP round trip. Summaries generate 64 tokens, edits 192. A warm edit repeats the input with caching enabled. Its remaining prompt length differs by engine, so the table omits that rate.

The following run (`normal31`) preceded the rebase onto `ee7bea7`. The Qwen4 scalar FP32 gate experiment in that build was rejected on accuracy. The MiniCPM5 and Nanbeige logit digests matched the earlier independent audits. The initial 40-layer graph (`fast27`) matched 16/16 plain responses and repeated 16/16 on a second speculative run. Those checks cover each response SHA-256, finish reason, token usage and request hash.

| Model | Request | Input | Prefill | Decode | Wall ms |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | Summary | 2,129 | 977.0 / 894.9 | 69.3 / 87.5 | 3,105 / 3,106 |
| MiniCPM5 | Cold edit | 983 | 882.4 / 934.0 | 169.7 / 93.6 | 2,247 / 3,095 |
| MiniCPM5 | Warm edit | 983 | — | 258.1 / 92.3 | 745 / 2,084 |
| MiniCPM5 | Summary | 3,942 | 961.2 / 836.5 | 77.2 / 84.1 | 4,932 / 5,467 |
| Qwen4 | Summary | 5,548 | 600.8 / 561.8 | 42.7 / 42.0 | 10,738 / 11,383 |
| Qwen4 | Cold edit | 985 | 491.9 / 576.0 | 138.0 / 42.7 | 3,396 / 6,189 |
| Qwen4 | Warm edit | 985 | — | 159.2 / 43.4 | 1,209 / 4,454 |
| Nanbeige | Summary | 2,414 | 371.6 / 349.6 | 37.1 / 33.4 | 8,226 / 8,799 |
| Nanbeige | Cold edit | 1,066 | 370.4 / 371.1 | 55.8 / 35.0 | 6,320 / 8,331 |
| Nanbeige | Warm edit | 1,066 | — | 94.2 / 35.1 | 2,039 / 5,481 |

## Independent references

Use the same GGUF and rendered prompt IDs for all four paths. Follow the Metal continuation for 64 predictions, forcing each next input on all paths. Compute KL(reference ‖ candidate) with double-precision normalization over the entire vocabulary. Reject nonfinite logits before scoring. The FP32 reference reads original GGUF rows and keeps shadow KV in FP32. llama.cpp uses Metal. CPU and resident Metal use oxe's production decode after prefill.

| Prompt | FP32 to llama.cpp | FP32 to CPU | FP32 to Metal | llama.cpp to CPU | llama.cpp to Metal | CPU / Metal top-1 matches with FP32 |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 2,129 | 0.004112 | 0.020875 | 0.009228 | 0.020151 | 0.011826 | 60 / 62 |
| MiniCPM5 3,942 | 0.003683 | 0.032229 | 0.015713 | 0.033005 | 0.017831 | 58 / 59 |
| Nanbeige 2,414 | 0.000000868 | 0.001903 | 0.001041 | 0.001891 | 0.001058 | 63 / 63 |
| Qwen4 5,548 (GPU gate) | 0.003568 | 0.004223 | 0.006010 | 0.003702 | 0.006221 | 64 / 63 |
| Qwen4 5,548 (parallel gate) | 0.003568 | 0.004223 | 0.005530 | 0.003702 | 0.004105 | 64 / 63 |
| Qwen4 5,548 (FP32 scalar gates) | 0.003568 | 0.004223 | 0.006954 | 0.003702 | 0.005004 | 64 / 63 |

Metal was closer than CPU in all six MiniCPM5 and Nanbeige mean KL comparisons. The Qwen4 chain had higher KL against both references, despite matching llama.cpp on all 64 top-1 predictions. Its full logit digest matched the plain HTTP audit. The Qwen4 CPU comparison kept the server's original message boundaries. The FP32 comparator uses a private build of the pinned llama.cpp CPU graph with FP32 KV and FP32 products on dequantized matrix rows. Top-1 agreement alone cannot rank these distributions. Operand rounding, activation quantization and attention arithmetic also differ. Exact speculation requires separate plain and speculative runs on the same backend. A CPU comparison cannot substitute for that check.

## GPU time

The 2,129-token MiniCPM5 profile initially spent 1,566 ms in grouped expert projections, 951 ms in dense projections, 260 ms in attention and 106 ms in routing. With specialized unpacking and tiled staging, the corresponding times were 1,248, 687, 199 and 58 ms. The 3,942-token attention stage fell from 864 to 657 ms. Both prompts retained the prior full-logit digests through the staging change.

MiniCPM5 shares each group of four router weights across eight tokens, preserving FMA and lane reduction order. For prompts with at least 768 rows, Accelerate projects the attention gate in FP32 while Metal computes Q, K and V in each of the first 26 layers. That change altered both continuations. The table uses those new continuations, with the same 64-row logit digests as the HTTP audit. A Metal shared event after layer 25 lets the CPU project DSpark features while the GPU finishes the last two layers. If the command fails, the server discards the draft projection before retrying. Stage profiling disables the overlap. Waiting for the gate **after** attention allows the GPU to compute the softmax numerator and mass while the CPU is still projecting. The GPU applies the gate before dividing by the saved mass. This retains the full logit digest. Moving the shared FFN to CPU as well increased cold edit time to 3,455 ms and was dropped.

Nanbeige initially spent 6,846 ms in dense projections out of 7,755 ms of GPU work. Expanding Q6_K once per large projection into a shared 63 MiB scratch buffer brought projection time including expansion to 5,355 ms. Packing the completed Q8 KV into SIMD fragment order reduced attention from 677 to 589 ms. The host KV remains in the decoder's native format. A trial splitting FFN channels between CPU and GPU returned empty content on long requests. Those results are invalid. The split was removed and the original Nanbeige audit hash recovered.

The full Qwen4 prompt uses one submission across 30 recurrent layers and ten attention layers. Metal selects 512 complete pools per long-context query, breaking ties by position, then appends its partial causal tail. It writes Q8 KV for the decoder and retains FP16 operands for prefill attention. The GPU writes recurrent banks in place when the backing pages are aligned. An unaligned bank is copied back before decode. Embedding lookup and the final vocabulary head remain on CPU. Metal signals a CPU matrix multiply for the output gate of each recurrent layer. The PLE read starts with the embedding lookup and the GPU consumes those features at layer one. The query, key and value projections and the WY recurrence can run concurrently with the output gate.

The 5,548-row WY test measured a maximum absolute state or output error of 7.45e-9. The GPU selector agreed with the host for all 6,144 rows, including tied scores and partial pools.

## Disk reuse

The resident policy separates persisted state by version, architecture, KV layout, profiling and batch size. Qwen4 appends its layout and backend before shard metadata so hibernation can still verify the trailing file identity. Qwen4 disables disk state during profiling.

Each store ran in three fresh server processes with a long system message and 4,096-row ubatch. The first Metal request filled the cache. Its repeat restored the tokens shown below and produced the same 64-token response hash. Disabling the resident policy against the same directory produced zero hits in all four CPU controls.

| Model | Input | State restored | Prefix restored |
|---|---:|---:|---:|
| MiniCPM5 | 2,139 | 2,132 | 2,122 |
| Nanbeige | 2,403 | 2,394 | 2,384 |

An earlier MiniCPM5 run restored the right token count but changed the response. The cold path had omitted CPU message splits after the system anchor. Keeping the same splits on both paths fixed the mismatch and restored the query checkpoint. The cache version changed to exclude earlier snapshots.

## Reproduction

Use the [Wave 3A HTTP protocol](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE3.md#reproduce) and the same model files, request hashes and cache settings. Enable `OXE_METAL_RESIDENT_PROFILE=1` only for diagnostics. For the independent comparison, run the following from the repository root with an unused output directory and the pinned llama.cpp checkout and library directory.

```sh
OXE_METAL=auto OXE_METAL_RESIDENT=1 cargo run --release --locked -p oxe-metal \
  --features f32-reference --example metal_reference -- "$MODEL" "$IDS" "$OUT"
clang++ -std=c++17 -O2 tools/lab/macos/metal_reference.cpp \
  -I"$LLAMA/include" -I"$LLAMA/ggml/include" -L"$LIB" -Wl,-rpath,"$LIB" \
  -lllama -o "$OUT/compare"
"$OUT/compare" "$MODEL" "$OUT"
```

Keep raw logits, prompts and generated IDs local. The measurement file contains digests and aggregate comparisons.

For Qwen4 use a separate empty output directory. Generate the Metal continuation first, then replay it on CPU before running the two llama.cpp comparisons.

```sh
cargo build --release --locked -p server --features flash --example qwen_metal_reference
EXAMPLE=target/release/examples/qwen_metal_reference
OXE_PREWARM=1 OXE_METAL=auto OXE_METAL_RESIDENT=1 OXE_METAL_QWEN_PREFILL=1 \
  "$EXAMPLE" "$MODEL" "$IDS" "$OUT"
OXE_PREWARM=1 OXE_METAL_QWEN_PREFILL=0 OXE_METAL_PREFILL=0 \
  "$EXAMPLE" "$MODEL" "$IDS" "$OUT"
python3 tools/lab/macos/qwen_fp32.py "$LLAMA" "$SCRATCH"
"$SCRATCH/qwen_fp32" "$MODEL" "$OUT"
"$COMPARE" "$MODEL" "$OUT"
```
