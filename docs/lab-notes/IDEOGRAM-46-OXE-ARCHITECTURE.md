# Ideogram 4.6 dev on oxe

14 December 2026 · Architecture proposal against `4006d7d5212a7f4335f9ad47ce38f7f19e7f8704`. This document uses public source and modeled costs. No gated weights were loaded and no endpoint or benchmark is included.

**Build the strict CPU reference and memory planner first.** A 1024² generation with 128 text tokens costs about **1.025 PFLOP** of matrix work. Wide HMX linears are the largest opportunity. At an optimistic 45 TOPS, even those linears alone cost 19.52 seconds. At 4 TFLOP/s, attention costs another 33.54 seconds on a serial path. Measure both before optimizing command latency. For 16 GiB, target staged, prepacked four-bit weights and a full-precision VAE. Keep the 12 evaluations. Reusing text and reference K/V across them would change the image.

## 1 · What to implement

Use the [publisher's graph][graph], [pipeline][pipe], [constants][constants] and [inference preset][preset] at `8d4685de` as the oracle. [Diffusers Ideogram46Pipeline][diff] is public. [ComfyUI][comfy] independently shows packed reference handling. The public HF API lists [base][base], [Comfy][hfcomfy], [FP8][fp8] and [NF4][nf4] as gated. Base lists model_index.json, transformer/config.json, text_encoder/config.json, vae/config.json and scheduler/scheduler_config.json. Comfy lists separate BF16 and INT8 ConvRot models, text encoders and flux2-vae. The [publisher's table][repo] gives approximately 38/21/14 GB for complete BF16/FP8/NF4 packages. NF4's upstream runtime targets CUDA/ROCm.

These are public descriptions and aggregate metadata. Gated config contents, per-tensor quantization exceptions, hashes, conversion parity and actual local peak memory remain unverified. Require user-provided, licensed local files and a revisioned manifest. Validate architecture, tokenizer, weight layout and statistics before allocation. Never auto-accept terms or ship checkpoints. Review the [model license][license] before offering a service.

### Prompt and reference paths

* Use only the causal language stack of [Qwen3-VL-8B-Instruct][qwen]. Width 4096, 36 layers, 32 Q and 8 KV heads of 128, SwiGLU 12288, RMS epsilon 1e-6, theta 5,000,000, vocab 151936. No vision tower, vocabulary projection, final norm, caption rewrite or text generation. Tokenize `<|im_start|>user\n{prompt}<|im_end|>\n` without extra specials. Append `<|im_start|>assistant\n` only for generation. Reject over 2048 tokens including framing. Match the publisher's structured caption checks.
* Capture **post-block**, zero-based 0,3,6,9,12,15,18,21,24,27,30,33,35. “Pooling” means concatenate at every text position, with **tap fastest** in [T,4096,13], then flatten to 53248, RMSNorm (1e-6), project to 4608. Text positions repeat on all three rotary axes. Run compact text-only prefill after testing against the masked packed path. At T=2048 the f32 taps occupy 416 MiB. Allocating that width over all output and reference rows would waste gigabytes.
* Order each segment as left padding if batched, text, ordered reference grids, output grid. Indicators are −1/3/5/2 respectively. Add both learned binary indicator embeddings (output and reference, including their zero entries) to the applicable projected rows. Each real row sees **every** real row in its segment. Keep padding separate. Avoid a materialized L² mask.
* At width W and height H, N=WH/256 output rows, R=Σ WᵢHᵢ/1024 reference rows after snapping, L=T+R+N for one sample. Output sides divisible by 16. Reference sides floor to multiples of 32 after proportional downscaling to ≤4096² pixels, then bicubic resize. Upstream checks 256–8192 per side, ≤4096² pixels per image, aspect ≤6 and R≤20480. With implicit edit size, generate at snapped first-reference size, bicubic back to original before restoration. Apply tighter local admission limits below.

| Square side | /8 latent side | N | R per same-size input | L generation, T=128 | L with two inputs, T=128 |
|---:|---:|---:|---:|---:|---:|
|512|64|1024|256|1152|1664|
|1024|128|4096|1024|4224|6272|
|2048|256|16384|4096|16512|24704|

### Dense single stream

For D=4608 and F=12288, each of 34 blocks has bias-free D→3D QKV, 18 heads × 256, learned per-head-width Q and K RMS normalization before rotary, scaled dot-product attention (scale 1/16), D→D output and three bias-free FFN maps. Compute `W2(SiLU(W1(x)) * W3(x))`. Use four learned D-wide RMS norms and Q/K epsilon 1e-5 throughout the block.

Interleaved 3-axis mRoPE uses theta 5,000,000 and sections (24,20,20). Compute 128 f32 frequencies, starting with time throughout. Replace indices 1,4,…,58 with height and 2,5,…,59 with width. Duplicate the frequency vector for split-half rotation. Text uses (i,i,i). Reference j uses (b,b+y,b+x), b starts at T and advances by 1+max(grid height,grid width) per reference. Output uses (65536,65536+y,65536+x). Test large offsets before reducing precision.

Embed scalar model time ×10000 using D/2 sine and cosine frequencies from 1 to 1e−4 inclusive, then D→D, SiLU, D→D, D→512, SiLU. Each layer projects this once to 4D for attention scale/gate and MLP scale/gate. Each sequential branch updates
`x += tanh(gate) * RMS2(branch(RMS1(x) * (1+scale)))`.
Implement this exact variant of adaptive modulation. A generic AdaLN-Zero shift would be wrong. Final non-affine LayerNorm (1e-6) gets multiplicative 1+scale from another SiLU and 512→D, then D→128 velocity. Only output rows advance.

### FLUX.2 autoencoder and restoration

Follow [autoencoder.py][vae] and [latent_norm.py][stats]. One residual block uses two GroupNorm(32 groups, epsilon 1e−6) → SiLU → padded 3×3 convolutions, with 1×1 skip on width change. Both bottlenecks are residual → attention → residual. Attention adds a residual around GroupNorm, separate 1×1 Q,K,V, full single-head SDPA [B,1,HW/64,512] and 1×1 output. At 1024² this is 16384 positions, **512 MiB** for just one half-precision score matrix. Stream softmax tiles.

1. Encode each RGB reference in [−1,1] with 3×3 3→128, two residuals per level at 128,256,512,512, inserting right/bottom zero pad and stride-2 3×3 at unchanged width between levels. After bottleneck, GroupNorm, SiLU, 3×3 512→64 and 1×1 64→64, take the first 32 channels (mean). Tile the 128 shift and scale constants as [2,2,32], normalize (z−shift)/scale and pack **4×4×32→512** in patch-row, column, channel order.
2. Output tokens use **2×2×32→128**. Undo normalization in packed order with z×scale+shift, unpatch to NCHW. Use the published vectors exactly once. Decoder starts with 1×1 32→32 and 3×3 32→512, then bottleneck, three residuals per level at 512,512,256,128 with nearest ×2 and same-width 3×3 between levels. Finish GroupNorm, SiLU, 3×3 128→3. Clamp [−1,1], add one, multiply by 127.5 and round ties to even before u8. Existing klein half-up conversion differs.
3. [Snapback][snap] defaults on for matching first-reference dimensions. Mean absolute RGB difference in byte units, Gaussian σ=8, threshold ≥15. Optional grayscale inclusion mask >127 joins the changed core. Use L2 distance transform (mask size 5) outside it, smoothstep on clamp(1−distance/60). If the elliptical radius-60 outer ring has >50 pixels, offset generated Lab means to the reference using that ring, convert back. Blend with reference using the feather weight, clip and truncate. Pixels at zero weight copy exactly before lossy encoding. Test thin lettering, empty/full core, resize and color casts. API protection masks need a separate final composite.

### Time direction and cache proof

Use [publisher Euler][sched] with [12-step preset][params], one forward per step, no CFG. Start with f32 Gaussian noise [N,128]. For i=0…12 take f32 linspace uᵢ=i/12, evaluate in f64 and cast the result to f32.

```text
μ = 1.25 + 0.25 ln(WH / 512²)
tᵢ = clamp(1 − sigmoid(μ + 2.25 Φ⁻¹(uᵢ)), sigmoid(−9), sigmoid(7.5))
for i = 12 down to 1
    z = z + velocity(z, tᵢ) * (tᵢ₋₁ − tᵢ)
```

Model time rises from about 0.0001234 to 0.9994472. Diffusers uses decreasing σ=1−t, negates velocity for the scheduler and appends zero. Keep separate fixtures for that terminal interval. Freeze initial noise bytes for parity tests. A seed alone does not specify a cross-runtime Gaussian generator.

**Cache once per job** the prompt taps or their projection, normalized reference patches and projection, indicator sums, positions, rotary tables, segment bounds and 12 scalar modulation sets. Release taps after projection. Only the first pre-scale conditioning RMS is also invariant. In block zero, K(t)=Wk[RMS(h)⊙(1+s(t))] already varies with time, as does V. The softmax mixes changing output rows into every conditioning row, so deeper hidden states also change. **Zero reusable DiT K/V layers.** No single-stream prefix cache. At T=128 caching just the text projection saves 11×2×128×53248×4608 ≈0.691 TFLOP versus repeating it on real rows. A further exact candidate is to omit final-block conditioning queries, output projection and FFN while retaining all K,V. Check identical reduction order and output bits before enabling.

Strict means identical to the pinned arithmetic path for the declared checkpoint. Compare cached vs uncached at every step, including final RGB, at 0 ULP. Different dtypes, quantizations, fused rounding, tiled softmax and alternate RNGs need their own parity evidence. Default-enable verified exact wins on target silicon. Never silently substitute a quantized model for BF16. Keep caches request-local, isolated from chat KV, StateStore and PrefixStore.

## 2 · Capacity before speed

Calculated parameters from the graph, including biases and learned norms where present.

|Component|Parameters|Derivation|
|---|---:|---|
|DiT core P|8,663,334,912|34(4D²+3DF)|
|Block modulation and norms|322,135,040|34(513×4D+4D+512)|
|Remaining DiT|296,191,616|text norm/projection, patch projections, indicators, time MLP, adapter, final head|
|DiT total|9,281,661,568|matches HF base BF16 count|
|Qwen inference subset|7,568,401,408|151936×4096 + 36[4096(2×4096+2×1024+3×12288)+8192+256]|
|VAE encoder / decoder|34,425,856 / 49,620,259|convs with bias and affine norms, excluding running statistics|

**GiB of payload**, divide bytes by 2³⁰. These uniform planning estimates ignore alignment, tensor exceptions and runtime buffers. VAE stays unquantized, 0.157 GiB combined at 16 bits or 0.313 at f32.

|Format|Bytes per weight|DiT|Qwen subset|
|---|---:|---:|---:|
|BF16|2|17.288|14.097|
|FP8 raw|1|8.644|7.049|
|Q8_0|34/32|9.184|7.489|
|Q6_K|210/256|7.091|5.782|
|Q4_K|144/256|4.862|3.965|
|Illustrative Q4_K_M|80% Q4_K, 20% Q6_K by count|5.308|4.328|
|W4A8|packed signed nibbles + f16 scale/128|4.457|3.634|
|Illustrative NF4|4 bits + f32 absmax/64|4.862|3.965|

The public FP8 DiT-sized inventory gives (9280290816 E4M3 bytes + 1370752×2 + 2273920×4) / 2³⁰ = **8.654 GiB**. NF4 gives (4479727830 U8 + 322235008×2 + 139993888×4) / 2³⁰ = **5.294 GiB**. Packed storage elements are not parameter counts. Read the actual text inventory separately. Neither those encodings nor GGUF K-quants specify an HMX-ready activation layout. Budget converted files and transient mappings independently.

### A 1024² admission experiment

Proposed envelopes, **not measured fits**. Assume one image at a time, no resident LLM, cap T at 512 and R at 2048 initially. Use the smaller of host headroom and cgroup headroom, reserving other services and non-reclaimable shared allocations. Model limits never override admission.

|Physical RAM|Example process envelope|Text stage|DiT stage|VAE stage|
|---|---:|---|---|---|
|16 GiB|12 GiB|≤5 GiB quantized + 2 GiB scratch|≤6 GiB packed + 2 GiB tensors + 1 GiB windows + 1 GiB runtime = 10 GiB|≤4 GiB with striped conv|
|32 GiB|26 GiB|14.10 GiB BF16 + 2 GiB|17.29 GiB BF16 + 3 GiB tensors + 2 GiB windows + 1 GiB runtime = 23.29 GiB|≤6 GiB|

1. Preflight checked products for files, decoded pixels, shapes, strides, padding, token sums, all device allocations and output encoding. For edits encode references serially, retain only packed latents and original first RGB, then close encoder. Run text prefill, keep compact taps, release Qwen before mapping the DiT. Project conditioning and drop taps. Prepack offline and mmap read-only. Never allocate a full unpacked shadow.
2. Reuse one block arena for 12 sweeps. At L=4224 a 16-bit hidden slab is 37.125 MiB, QKV 111.375 MiB and one FFN expansion 99 MiB. Tile gate/up together and consume into down. Recompute the peak at actual L and dtype. Bound device windows separately by available CMA, VTCM and slot count. At stage boundaries wait for DMA and Vulkan fences, release imports, unmap, advise clean pages away and recheck charges before proceeding.
3. Retain only final f32 z (2 MiB at 1024²) plus edit assets. Release DiT, decode, restore and encode. A 1024²×256 f32 tensor is 1 GiB. Use halo stripes, globally ordered GroupNorm reductions and full bottleneck attention. Independent per-tile norms create seams. Include intermediate backing storage or recomputation in the plan.
4. Under `MemorySwapMax=0`, track memory.current/peak/events, RSS/VmHWM, file pages, dma-buf/CMA and GPU heap with shared imports counted once. Fail admission before allocation if any pool is tight. Test repeated swaps, cancellations and reclaim delays. Never rely on process RSS alone. A 16 GiB BF16 DiT exceeds physical RAM by itself. Base M2 supports at most 24 GB per [Apple][m2], so the 32 GiB row targets other systems.

## 3 · Work and rooflines

One generation, T=128, no references, compact projections, all L rows in every block, scalar modulation once per step, one MAC counts as two operations. Decimal TFLOP and GB. Exact **matrix and convolution counts for this execution plan** exclude elementwise operations, softmax, normalization, resampling, padding work, RNG, I/O and codecs.

```text
core linear = 24 L P
attention   = 48 × 34 D L²                  (QKᵀ and AV)
other DiT   = 2 T 53248 D + 2 R 512 D
            + 24 (2 N 128 D + 2 D² + 2 × 512 D + 34 × 512 × 4 D)
text        = 36 [2 T 4096 (2×4096 + 2×1024 + 3×12288) + 4×4096 T(T+1)/2]
VAE         = Σ 2 Hout Wout Cin Cout k² + 4 (WH/64)² 512
```

For VAE sum every convolution including skips, attention projections and quant/post-quant maps at its output resolution. Add one encoder per reference. Text assumes causal triangle work. The equations count real rows even if a backend executes padded tiles.

|Side|Core linear|Attention|Other DiT|Text|Decode|Total TFLOP|Extra encode per equal-sized reference|
|---|---:|---:|---:|---:|---:|---:|---:|
|512|239.524|9.980|0.101|1.783|2.516|253.903|1.119|
|1024|878.254|134.178|0.188|1.783|10.475|1024.877|4.888|

Two 1024² references raise linear work by 6272/4224 ≈1.485× and attention by its square ≈2.205× before encoding. This makes R a first-class queue cost.

**Traffic model.** Assume one Q8_0 read per core weight per sweep, 16-bit QKV and attention output each written and read once across the device boundary, one read of all other DiT parameters at 16 bits (precompute time tables), Q8_0-equivalent text payload and 16-bit decoder. This counts specified transfers exactly, not actual DRAM transactions.

```text
core weights  = 12 P × 34/32 = 110,457,520,128 bytes (BF16 207,920,037,888)
handoff       = 12 × 34 × 16 L D
payload total = core weights + handoff + 2(9281661568−P)
              + 7568401408 × 34/32 + 2 × 49620259
```

|Side|Handoff bytes|Total modeled bytes|At 135 GB/s|At 100 GB/s|
|---|---:|---:|---:|---:|
|512|34,653,339,648|154,488,180,102|1.144 s|1.545 s|
|1024|127,062,245,376|246,897,085,830|1.829 s|2.469 s|

Count extra K/V rereads, FFN spills, VAE activations, staging copies, packing and disk faults from traces. For example materializing one extra f16 FFN tensor for write and read adds 4×12×34×L×F bytes. A full BF16 core sweep over all steps adds 97.46 GB versus Q8_0. Shared memory does not guarantee zero-copy.

### Seconds per image under explicit hypothetical rates

[Elite][elite] and [Plus][plus] advertise up to 45 NPU TOPS and 135 GB/s. Treat 45 as a best-case integer MAC-equivalent ceiling, never a BF16 rate. The following GPU and M2 rates are **sensitivity inputs**, not vendor specifications or measured throughput. Set A to effective TOPS for all linears including text and modulation, G to effective TFLOP/s for attention and VAE. Use `max(bytes/BW, (core+other+text)/A + (attention+decode)/G)` for a serialized compute scenario with ideally hidden traffic. Perfect inter-engine overlap would replace the core and attention sum by their maximum, keeping dependencies and bookends in mind. Neither model predicts wall time.

|Linux target and scenario|A / G|512² seconds|1024² seconds|
|---|---:|---:|---:|
|X Elite 12c, v73 + Adreno X1-85|45 / 4|8.49|55.72|
|X Plus 8c, v73 + lower GPU scenario|45 / 2|11.61|91.89|
|X Elite, FP16 tile rate extrapolation|10.9477 / 4|25.17|116.57|
|X Plus, FP16 tile rate extrapolation|10.9477 / 2|28.30|152.73|
|M2 4P+4E, ARM64 + Honeykrisp|2 / 2|126.95|512.44|

The Plus/Elite difference here is **entirely assumed GPU throughput**. At identical A,G they tie. For M2 measure P-only, mixed cores and GPU-only as well as split execution. Probe Mesa Honeykrisp on [Asahi Linux][asahi] for Vulkan 1.4, subgroup size, FP16 storage/arithmetic and timestamps at runtime. Check [conformance][vk] for the actual device. No established dependency on a driver named Borealis. Avoid assuming I8MM, BF16 or a particular subgroup on Apple CPUs/GPUs.

Weight-only Q8_0 intensity is 2L/(34/32), about 2168 and 7951 ops/byte versus 333 ops/byte at 45/135. D,F and these L values align to 32. Real prompts have tails, and rereading weights per 128-row strip drops intensity to 241 before activation traffic. Schedule weight-stationary panels over wide M, measure VTCM reuse and count DRAM bytes. High arithmetic intensity alone cannot establish full occupancy or compute saturation.

### Schedule the silicon

* Start with [open LLVM][llvm] and ordinary FastRPC. [Wave 21][echo] measured 0.573 µs median empty echo. [Wave 23][live] lost throughput on both live workloads. Keep the doorbell opt-in. The [Rust HMX JIT][jit] achieved 10.9477 TFLOP/s on **128×512×2048 FP16** on Plus, matching C for that test. Benchmark real M,K,N before adopting it. Keep SDK material out of tree, T0 free of HVX while workers own the units, mappings ≤`oxn::MAX_SLOTS - 1` with batch reserve and a separate CMA budget.
* For each block, Oryon prepares modulation, panel conversion and descriptors. HMX produces QKV. Normalize and rotate into the consumer layout. As soon as all K,V for a head group exist, Vulkan can stream non-causal attention for that group while HMX finishes others. Use online max/sum with f32 accumulation and segment bounds. O requires the full head reduction. Pipeline completed query stripes through O, residual, gated FFN and next QKV only after dependencies resolve. Double-buffer with explicit ownership, cache maintenance and fences. Benchmark against one-device paths including copies. Fall back to bounded staging if external memory import fails.
* VAE follows the final latent on the same request. Overlap only independent work such as output encoding of a completed sample, subject to memory admission. CPU fallback uses static worker partitions, blocked 256–4096-row panels plus tails, runtime-dispatched SMMLA for signed int8 and BFMMLA for supported BF16. Keep Q8_0 block scales, Q4_K subscales and minimum correction, FP8 E4M3 scales and NF4 codebook/absmax distinct. Convert panels once per reuse window. W4A8 needs its own activation calibration and accumulator bounds.
* Add split-half mRoPE, fused RMS/scale and residual/gate, SwiGLU, head-256 and VAE head-512 bidirectional FlashAttention, direct 1×1 and striped implicit im2col 3×3. Evaluate Winograd only with numerical checks. Arithmetic changes stay outside strict until bitwise validated. Measure per-stage throughput and fences at cold and sustained clocks.

## 4 · Agent-facing contract

Proposed local subset of OpenAI [generation][gen] and [edit][edit] at `http://127.0.0.1:8090/v1`. Clients must explicitly select this base URL and use an Images-capable SDK or HTTP tool. This does not redirect a hosted Codex image tool. Keep existing authentication, loopback default and request deadlines.

|Route|Contract|
|---|---|
|POST /v1/images/generations|application/json, required string model and nonempty UTF-8 prompt, options below|
|POST /v1/images/edits|Same fields plus 1–4 ordered references, optional mask and boolean snapback (default true)|
|GET /v1/models and /v1/models/{id}|List and retrieve configured IDs and enabled aliases without loading them. Keep object, id, created, owned_by. Add local capabilities for generation, edits, sizes, precision, steps and mode. Reject chat on image IDs and vice versa.|
|GET /v1/images/results/{id}|Optional URL mode only. Serve encoded bytes with correct MIME, private no-store, same authorization and a 5-minute expiry. Use supervisor-owned random IDs and a bounded spool surviving child unload.|

* Defaults are n=1 (1–4 sequential), size=auto (1024x1024 generation, first-reference geometry for edits), quality=auto, response_format=b64_json, output_format=png, background=auto. Accept WxH satisfying the grid and admitted area initially ≤1024². Support quality high as full configured path, reject unsupported low/medium, accept opaque, reject transparent. Support png/webp/jpeg only when codecs are installed. No silent quality downgrades. URL output is a local compatibility extension for clients expecting the older response format.
* Local extensions are seed (unsigned 64-bit, choose and report if absent, sample j uses seed+j with checked overflow), steps (12 only until a matching preset ships) and snapback. Model alias alone selects approximation. Reject conflicting options, duplicate fields, unknown options and streaming. Pin RNG version in the manifest.
* Multipart accepts one `image` or repeated `image[]` files and optional `mask`, with scalar fields as text. JSON accepts `images:[{"image_url":"data:image/png;base64,…"}]` and optional `mask:{"image_url":"data:image/png;base64,…"}`. Also allow local `image` as raw base64 string or ordered string array. Reject mixed forms, remote URLs, file IDs, local paths and animated inputs. Verify decoded PNG/JPEG/WebP dimensions and format before raster allocation.
* Require same-size RGBA PNG mask as reference zero and same final output size. Alpha 0 is editable, 255 protected. Use inverted alpha as Snapback inclusion, then blend edited RGB with original using mask alpha after restoration, even if Snapback is off. Preserve opaque pixels exactly for PNG. This is output compositing, with no trained inpainting channel. Reject explicit Snapback with mismatched output size, disable implicit restoration in that case and report applied status.
* Suggested initial caps are 32 MiB wire body, 20 MiB total decoded file bytes, 4 MiB mask, 16 MiB pixel storage per RGB input, 64 MiB encoded result aggregate plus base64 expansion, one running job and two queued per device. Enforce token and pixel budgets before child launch, then verify again in child. Stream bounded parts to private temporary storage, preserve order even when model comes last, expire on cancel/error. Bound queue bytes globally. Avoid logging prompts and payloads.
* Return 200 with e.g. `{"created":1797206400,"data":[{"b64_json":"…"}],"oxe":{"seed":7,"steps":12,"mode":"strict"}}` or substitute `{"url":"http://127.0.0.1:8090/v1/images/results/…"}` per item. Stream base64 from completed spool files after all samples succeed. Errors use `{"error":{"message":"…","type":"invalid_request_error","param":"size","code":"unsupported_size"}}`. Use 400 validation, 401 auth, 404 unknown ID, 413 limits, 415 media, 429 queue full, 503 insufficient resources/backend unavailable, 504 deadline. Include Retry-After for transient overload.

Example after implementation, assuming loopback access is configured.

```sh
base=http://127.0.0.1:8090/v1
curl -fsS "$base/images/generations" -H 'Content-Type: application/json' \
  -d '{"model":"ideogram-46","prompt":"A printed card reading OXE","size":"512x512","seed":7}' \
  | jq -r '.data[0].b64_json' | base64 --decode >card.png
curl -fsS "$base/images/edits" -F model=ideogram-46 -F 'image[]=@card.png' \
  -F 'image[]=@palette.png' -F 'prompt=Use the second palette. Keep the letters.' \
  -F snapback=true | jq -r '.data[0].b64_json' | base64 --decode >edit.png
```

### Supervisor and modes

Proposed models.toml addition, with aliases enabled only after evaluation.

```toml
[models.ideogram-46]
kind = "image"
model = "/srv/oxe/ideogram-46/manifest.json"
fast_mode = true
turbo_mode = true
```

Extend `crates/oxe-cli/src/models_cmd.rs` parse/write and typed validation (missing kind stays chat). Keep precision, component paths, hashes, tokenizer, latent statistics, limits and sampler in the manifest. Register routes and model lookup in **both** `serve_cmd.rs` and `crates/server/src/service.rs`. Preserve Content-Type including multipart boundary from `http.rs` into new `crates/server/src/images.rs`. Share bounded parsing and admission code between front end and child. Avoid sending multipart through the chat JSON parser. Keep child authentication and byte limits on the proxy hop.

Reuse `crates/supervisor/src/{admission,memory,queue,lifecycle,spawn}.rs`. Acquire exclusive device lease, stop new admissions to the previous child, drain active requests including SSE, gracefully unload idle LLM and wait for confirmed memory release. Use SIGTERM with clean shutdown grace for FastRPC owners. On timeout quarantine the slot and return 503. Spawn one image child for all its aliases, cancel at safe block boundaries, drain fences, release buffers and close sessions before acknowledging unload. Reload chat lazily on demand. Use blocking events and one-shot deadlines with no spinning resident helpers. Target idle CPU indistinguishable from zero over a 10-minute interval. Record CPU time and sampling resolution before claiming 0.000%.

|Selection|Policy to evaluate|
|---|---|
|Bare ID or :strict|12 CFG-free evaluations, unquantized VAE, exact invariant cache only, declared weight precision|
|:fast|Try first-block residual change as a gate to reuse the remaining stack residual on isolated middle steps. Force full first two and last two steps. Refresh after each skip.|
|:turbo|Compare [TeaCache][tea] accumulated modulation drift and [TaylorSeer][taylor] residual prediction using actual nonuniform time deltas. Cap consecutive skips, refresh on large change or nonfinite values. Evaluate separately for edits.|

Use job-local residuals only. Benchmark each method independently before combining. At six full calls the ideal DiT speedup is 2×, at five it is 2.4× before probes and fixed costs. With fraction f of wall time in DiT, ceiling is 1/(1−f+f×calls/12). Treat 1.8–2.5× as a research target. Require matched seeds, prompt adherence, OCR, masks, identity, background change outside edits, multi-turn drift and blinded preference checks against strict. Publish latency distributions and failure cases. Distilled schedules require separate compatible checkpoint IDs and reference traces.

## 5 · Build sequence

1. **Phase 1 — graph contract and fixtures.** Use existing `crates/image-dit` and `crates/image-vae` for the proposed `crates/dit` and `crates/vae` roles. Avoid duplicate loaders. First PR adds `image-dit/src/ideogram46.rs` with checked shapes, parameter counts, segment positions, compact packing and memory estimator, `image-flow/src/ideogram46.rs` with fixed schedule and Euler fixtures, plus a model-free dry-run command. Test T=128 lengths above, odd T tails, tap order, two differently sized references, overflow, excessive R, 13 endpoints and a tiny deterministic block demonstrating invalid K/V reuse. No gated tensors or new server defaults.
2. **Phase 2 — strict vertical slice.** Extend `crates/qwen3-te` beyond klein's 9/18/27 taps. Reuse `crates/tokenizer`, `crates/gguf`, dense primitives and layout checks from `crates/model` and `crates/qwen4exp` where compatible. Keep Qwen3.5 hybrid state out of the dense encoder. Add manifest-driven safetensors mapping, f32 DiT oracle, image-flow sampler, image-vae encoder, decoder rounding option and Snapback. Compare authorized local dumps at embedding, first/last block, every z, decoded RGB and restored output. Exercise CPU generation and two-reference edits via oxi.
3. **Phase 3 — local service and admission.** Add images.rs, proxy, registry, lifecycle and codecs above. Test SDK JSON, multipart order, masks, cancellations, stale URL expiry, chat→image→chat and concurrent queue limits. Demonstrate 1024² on 16/32 GiB with zero swap and repeated clean release before claiming support.
4. **Phase 4 — qualify fast paths.** Extend `crates/int8-gemm`, `crates/kernels-sys`, `crates/image-npu` window planner, `crates/oxn` and `crates/gpu`. Compare CPU, HMX-only linears, Vulkan attention/conv and split execution on all three targets. Record revision, quant recipe, dimensions, prompt length, R, cold/warm p50/p95, per-stage bytes/time, energy, sustained clocks and quality. Gate aliases independently. Recheck chat prefill/decode, HTTP/SSE/proxy/tokenizer overhead (target <1–3 ms added), memory peaks and idle CPU. Keep estimates out of release charts.

[graph]: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/modeling_ideogram4_6.py
[pipe]: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/pipeline_ideogram4_6.py
[constants]: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/constants.py
[preset]: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/docs/inference.md
[diff]: https://github.com/huggingface/diffusers/blob/53daeb594cfd53bc3ed709a1ef1ae8c8ac0d506d/src/diffusers/pipelines/ideogram4_6/pipeline_ideogram4_6.py
[comfy]: https://github.com/Comfy-Org/ComfyUI/blob/893424f101fb7ad328aa286b6ac5a57630a5fd5b/comfy/ldm/ideogram4/model.py
[base]: https://huggingface.co/api/models/ideogram-ai/Ideogram-4.6-dev
[hfcomfy]: https://huggingface.co/api/models/ideogram-ai/Ideogram-4.6-dev-Comfy
[fp8]: https://huggingface.co/api/models/ideogram-ai/Ideogram-4.6-dev-fp8
[nf4]: https://huggingface.co/api/models/ideogram-ai/Ideogram-4.6-dev-nf4
[repo]: https://github.com/ideogram-oss/ideogram4.6/tree/8d4685de27e2ba222dee8c757842c923f4cbb67d
[license]: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL
[qwen]: https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json
[vae]: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/autoencoder.py
[stats]: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/latent_norm.py
[snap]: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/snapback.py
[sched]: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/scheduler.py
[params]: https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/sampler_configs.py
[elite]: https://www.qualcomm.com/laptops/products/snapdragon-x-elite
[plus]: https://www.qualcomm.com/laptops/products/snapdragon-x-plus
[m2]: https://www.apple.com/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities/
[asahi]: https://asahilinux.org/docs/platform/feature-support/m2/
[vk]: https://www.khronos.org/conformance/adopters/conformant-products
[llvm]: ZERO-SDK-OPEN-LLVM-HEXAGON.md
[echo]: WAVE21-EXACT-Q4K-HMX-AND-DOORBELL.md
[live]: WAVE23-DOORBELL-LIVE-AND-HEXAGON-ASM.md
[jit]: MAGIC1-LIVE-RUST-HEXAGON-HMX-JIT.md
[gen]: https://developers.openai.com/api/reference/resources/images/methods/generate
[edit]: https://developers.openai.com/api/reference/resources/images/methods/edit
[tea]: https://github.com/ali-vilab/TeaCache
[taylor]: https://taylorseer.github.io/TaylorSeer/
