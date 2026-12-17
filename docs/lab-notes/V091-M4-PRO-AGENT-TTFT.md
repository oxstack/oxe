# Qwen4 agent turns on M4 Pro

On a 48 GiB M4 Pro, oxe delivered the first nonempty text **18.1% sooner at 8K and 21.2% sooner at 16K** on cold prompts. llama.cpp responded sooner on both appends. Including explicit slot restore, oxe led four of the eight turns. This is one paired run per size, with no estimate of variance.

The 8,275-token tool edit fit one resident Metal pass. The 16,456-token edit exceeded the 16,384-row limit and started with a 4,096-row chain. Neither engine reused KV on either edit. Both recovered KV after process restart. Oxe logged 32 disk blocks and a head snapshot in 74 ms at 8K, then 64 disk blocks and a tail snapshot in 117 ms at 16K. Those reads are inside oxe TTFT. For llama.cpp, add the explicit slot restore of 60.747 or 95.001 ms to request TTFT. Slot saves after the edit took 44.175 or 138.038 ms separately.

## Measurements

[Raw rows, token IDs, hashes and exactness receipts](V091-M4-PRO-AGENT-TTFT.json) cover the [oxe preview](https://github.com/oxstack/oxe/commit/b702c0db180bca2c2805cb37649ca59372e1a5ac) and [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf). Times start after server readiness. Wall time ends at stream completion and excludes separate slot operations. Peak RSS is the process lifetime high-water mark from macOS wait4, shared by the first three turns. Restart has its own process. RSS excludes some unified memory costs.

Size | Turn | Server | Input | Cached | Output | TTFT ms | Restore + TTFT ms | Wall ms | Eval tok/s | Decode tok/s | Peak RSS MiB | IDs equal | Text equal
---|---|---|---|---|---|---|---|---|---|---|---|---|---
8192 | cold | oxe | 8192 | 0 | 10 | 12779.017 | 12779.017 | 13358.545 | 641.11 | 17.26 | 17013.4 | True | True
8192 | cold | llama | 8192 | 0 | 10 | 15607.474 | 15607.474 | 15822.853 | 524.93 | 41.82 | 22443.2 | True | True
8192 | append | oxe | 8246 | 8192 | 10 | 630.77 | 630.77 | 899.819 | 88.42 | 37.18 | 17013.4 | True | True
8192 | append | llama | 8246 | 8188 | 10 | 260.475 | 260.475 | 468.235 | 223.99 | 43.37 | 22443.2 | True | True
8192 | edit | oxe | 8275 | 0 | 13 | 12889.031 | 12889.031 | 13262.054 | 642.58 | 34.87 | 17013.4 | False | False
8192 | edit | llama | 8275 | 0 | 20 | 16220.055 | 16220.055 | 16653.839 | 510.21 | 43.82 | 22443.2 | False | False
8192 | restart | oxe | 8299 | 8275 | 64 | 409.026 | 409.026 | 1392.168 | 58.89 | 65.1 | 15586.3 | False | False
8192 | restart | llama | 8299 | 8271 | 64 | 279.486 | 340.233 | 1785.727 | 100.69 | 41.83 | 22602.9 | False | False
16384 | cold | oxe | 16373 | 0 | 10 | 25927.983 | 25927.983 | 26441.569 | 631.56 | 19.48 | 21776.1 | True | True
16384 | cold | llama | 16373 | 0 | 10 | 32920.379 | 32920.379 | 33138.741 | 497.39 | 41.29 | 22547.0 | True | True
16384 | append | oxe | 16427 | 16373 | 5 | 563.812 | 563.812 | 684.63 | 99.79 | 41.41 | 21776.1 | False | False
16384 | append | llama | 16427 | 16369 | 13 | 262.977 | 262.977 | 539.836 | 222.68 | 43.4 | 22547.0 | False | False
16384 | edit | oxe | 16456 | 0 | 8 | 40640.922 | 40640.922 | 41619.666 | 405.0 | 8.17 | 21776.1 | True | True
16384 | edit | llama | 16456 | 0 | 8 | 33139.622 | 33139.622 | 33311.053 | 496.6 | 40.92 | 22547.0 | True | True
16384 | restart | oxe | 16480 | 16456 | 64 | 301.064 | 301.064 | 2838.404 | 80.24 | 25.22 | 19116.7 | False | False
16384 | restart | llama | 16480 | 16452 | 48 | 251.547 | 346.548 | 1391.145 | 112.39 | 41.26 | 22619.0 | False | False

## Strict replay

The two engines returned identical IDs and text on four of eight turns. They differed on the 8K edit and restart and the 16K append and restart. Different completion lengths affect wall time.

Oxe drafted tokens on every measured turn. In separate fresh processes, repeating the entire schedule with `"speculative": false` per request reproduced **8/8 prompt hashes, cache counts, generated IDs, text hashes and exactness receipts** with zero drafts. All eight processes across these two oxe runs admitted 256/256 experts per layer. Each digest covers output position, token ID and the FP32 winning score. It does not establish equality of all logits. The JSON records the replay digest and comparison flags separately from the timed responses.

An additional diagnostic with the MTP head removed at startup (`--spec-type none`) matched 8K text and IDs, but the append receipt differed. Its 16K process admitted only 158/256 experts per layer and the append output differed. The subsequent fully resident restart did not reuse that partial-residency state. These runs used different engine configurations and are excluded from the matched replay.

## Reproduction

Use both Qwen4-35B-A3B UD-Q4_K_S GGUF shards and the existing oxe R4 expert sidecar. Build the pinned production ggml libraries with OpenMP_ROOT unset, then build oxe using Rust 1.100.1 and `cargo build --locked --release -p server --features flash --bin oxe-server`. Build llama-server in Release mode with native CPU and Metal. Run the [agent harness](../../tools/bench_agent_ttft.py) with `--model` pointing at shard one, both server paths, `--exactness` and a new output stem. The JSON replaces private filesystem roots with placeholders.

The harness uses one server at a time, a fresh cache per engine and size, 20,480 context positions, greedy sampling and up to 64 output tokens. It freezes assistant history and feeds identical token arrays to both servers. Prompt calibration happens on oxe before cold inference. No long-chain or head-audit override was set. The 40-layer Metal chain ran on both cold inputs. An unrelated Q3 download ran in the background and the first oxe process overlapped the end of a test build. Filesystem cache and clocks were uncontrolled.

## Separate release and dense-projection checks

These three-pass medians use the [v0.9.0 workload](V090-APPLE-M4-PRO-FINAL.md), independent of the agent transcript. Rates are tok/s, with whole-prompt prefill for the first two columns and sustained decode for the remaining five. [Per-run measurements and output fingerprints](V091-M4-PRO-METAL-QUALIFICATION.json) include both plain references. Each pair in a run gives the reference key for the observed output and its measured rate. Identical records share a key.

| Quant | Build | 4,096 | 16,320 | Prose | Code | Cold edit | Warm edit | Seeded |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| UD-Q4_K_S | v0.9.0 | 623.79 | 444.14 | 68.86 | 72.90 | 117.82 | 146.39 | 79.93 |
| UD-Q4_K_S | #322 | 625.32 | 665.43 | 68.30 | 72.51 | 117.10 | 145.90 | 79.03 |
| UD-Q4_K_S | #313 on #322 | 629.63 | 665.41 | 68.52 | 72.89 | 117.12 | 146.22 | 79.85 |
| Q3_K_XXS | v0.9.0 | 657.94 | 265.28 | 62.98 | 73.40 | 121.35 | 146.87 | 66.32 |
| Q3_K_XXS | #322 | 661.07 | 649.82 | 61.59 | 73.34 | 116.50 | 145.83 | 67.07 |
| Q3_K_XXS | #313 on #322 | 660.74 | 650.03 | 62.62 | 73.33 | 122.79 | 147.44 | 67.84 |

Both candidates matched their respective plain processes on **21/21 requests per quant**, including 18 greedy and three seeded samples. Checks cover input and generated IDs, text, stop type, token count and truncation. The two candidate builds also matched each other. The 16,320-token outputs differed from v0.9.0 on both quants under the changed prompt schedule. Sampling one seed cannot establish distributional equivalence.

The release performance gate remains open. Several short medians fell below v0.9.0, including the Q3 cold edit on #322 (−4.0%). These prompts are below the extended chain threshold, and three runs cannot identify a cause. Q4 measurements partly overlapped the Q3 download. The Q3 runs followed checksum verification.

Run [live.py](../../tools/lab/m4-night/live.py)'s prompt preparation with thinking disabled and retain the first 16,288 and last 32 IDs for the long case. Use a fresh server and XDG cache per pass, loopback, default 16,384 context, six seconds after preparation, strict nonstreaming completions in table order and output limits of 64, 64, 128, 160, 192, 192 and 48. Only warm edit repeats a cached session. The long case returned 64 tokens and flagged the context boundary. Only seeded prose uses temperature 0.6 and seed 42. Compare each candidate to its own separate `--spec-type none` process. Use little-endian uint32 ID hashes and UTF-8 JSON string hashes for text.

The control is [v0.9.0](https://github.com/oxstack/oxe/commit/b1cfb3e8), base is #322, and trial is [#313](https://github.com/oxstack/oxe/commit/85273f7aefd5690b2c609afd3e6e0e10bcd15cce) locally replayed onto the measured #322 commit with `OXE_METAL_QWEN_PREFILL=1`. The integration kept banded routing, guarded the shared Q8 pair and retained both cache identifiers. All processes admitted 256/256 experts per layer. Q3 paired the [GSQ-RCO first shard](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf) with the same local IQ4_NL second shard as UD-Q4_K_S.

Neither GGUF uses the new dense formats throughout the 40 target layers. The Q3 checkpoint's non-expert Q4_K tensors are in block 40, the MTP head. The live runs cover mixed-model compatibility. The #313 synthetic step and window tests exercised Q3_K, Q4_K and Q4_0 at widths 1–25 against direct double-precision dots and checked step replay against singleton rows. No compatible MLX weights were available for a timing comparison.

### Opt-out control

Three more UD-Q4_K_S passes per setting on the same #322 binary skipped the two prefill workloads. All 30 short outputs matched plain decoding. With the default versus `OXE_METAL_QWEN_LONG=0`, the medians were 61.44 vs 62.28 for prose, 72.84 vs 73.17 for code, 119.10 vs 118.77 for cold edit, 147.44 vs 147.04 for warm edit and 79.92 vs 79.18 for seeded prose. Compare only within this series because it starts with prose.

One full opt-out pass began the 16,320-token prefill with a 4,096-row chain and measured 463.67 tok/s. Its output matched the v0.9.0 control on all seven workloads.
