# Yoga R3 verification · 2026-12-18

[Raw requests, timings, tokens and inspection output](V091-YOGA-R3-VERIFY.json) · Yoga Slim 7x, Snapdragon X Elite 12 cores, 32 GiB, Linux aarch64, Hexagon v73. Local release builds used Oryon-1, 16 codegen units, LTO disabled and debug info off, following [the earlier Yoga experiment](https://github.com/oxstack/oxe/blob/fc59759ead8717b0744715d7a08c7de10fc71cb6/docs/lab-notes/V091-YOGA-HMX-FLUX-72.md). Both server features `flash,flash-npu-device` were enabled. Each test scope enforced zero swap and recorded a peak of 0 B.

## #325 · Nanbeige4.3-3B Q6_K

**5/5 identical** on `b83cb583`. The sixth request with `verify=true` returned `exactness_verified=true` against cold plain decoding. All six runs matched the [archived fixture](https://github.com/oxstack/oxe/blob/b730116ff071e99d95d0d2e518b6aadbef0aa543/docs/lab-notes/V091-YOGA-PR314-32G-CHECK.json) on input hash and all 128 output IDs. Each used a new server, empty state and prefix directories, 746 uncached tokens, 8192 context, DFlash2 Q4_K_M, strict greedy decoding, reasoning off and idle reprefill off.

The position, token and top-1 FP32 digest across position 768 was `f80efa98ff217c0bd3dd78f644fbab98c7860404a7118191532d318cdfbc0c06`. This check covers the winning logits only. Compilation overlapped correctness runs, which are excluded from speed comparisons.

### Default speed against main `419d22ed`

Three pairs in main/PR, PR/main, main/PR order after builds finished. Each fresh server ran prose, code and cold edit with neither exactness flag set. Median server rates in tokens/s for 51, 48 and 746 input tokens respectively, each with 128 generated tokens.

Workload | Main prefill | PR prefill | Change | Main decode | PR decode | Change
---|---:|---:|---:|---:|---:|---:
Prose | 115.92 | 117.36 | +1.24% | 18.70 | 18.79 | +0.47%
Code | 150.25 | 141.89 | -5.57% | 19.13 | 21.64 | +13.11%
Cold edit | 142.70 | 137.45 | -3.68% | 32.37 | 30.78 | -4.91%

All 18 default outputs matched the archived token IDs. **Zero-regression gate failed.** Cold-edit decode fell 4.91%, with main ranging from 25.03 to 35.79 tokens/s. Code and cold-edit prefill also fell. Three pairs cannot establish the cause or rule out run-to-run noise.

## #326 · Local Klein inspection

**PASS** on `7cc69676`. Both forms of `oxe image inspect /var/lib/local-ai-models/images/flux2-klein` exited 0 with empty stderr. The CLI and parsed `--json` reported `RunnableNow`, the actual ready state. Inventory verification passed for Klein4B, Qwen3_4B and Flux2 VAE without a BatchNorm counter error.

## #327 · FLUX.2 Klein 4B Q8_0

**PASS** on `fc59759e`. One `klein:turbo` pair took **23.764 s cold and 21.374 s warm** from loopback POST to parsed JSON. Both requests used “A letterpress card reading OXE”, 512×512, four steps and seed 7. Cold was the first request after startup with the OS file cache intact. The repeat reused encoder and VAE state and repacked the transformer. Both runs used 72 HMX and 8 CPU DiT linears.

Both 787,072-byte PNGs had SHA-256 `5bee8b03cb4dd93dd07240219a7c94647cbde10606909ace92eaf5ec72f10068`. This single pair checks repeatability in turbo mode.
