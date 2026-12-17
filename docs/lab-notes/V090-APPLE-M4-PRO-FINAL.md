# v0.9.0 release benchmark on Apple M4 Pro

17 December 2026 · 48 GiB unified memory · macOS 27.3 (26C62) · [source at 5ca5967b](https://github.com/oxstack/oxe/commit/5ca5967bd63b03dc52715db1190c5e411130f2c3) · [per-request timings and hashes](V090-APPLE-M4-PRO-FINAL.json)

Default Qwen4 UD-Q4_K_S reached **68.39 tok/s on prose** and **117.09 tok/s on cold edits**. Switching off Metal decode gave 49.99 and 69.83 tok/s respectively. CPU steps had a small lead on warm edits and in the 16K workload. Both arms used automatic prefill.

## Three-run medians

Rates are tok/s. The first two columns measure whole-prompt prefill. The remaining five measure sustained decode. RSS is process memory in GiB. Idle RSS here uses the default server with no timed eviction.

| Model and decode path | 4,096 | 16,320 | Prose | Code | Cold edit | Warm edit | Sampled | Peak RSS | Idle RSS | Idle CPU | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UD-Q4_K_S Metal | 589.08 | 398.99 | 68.39 | 72.20 | 117.09 | 143.52 | 75.14 | 14.95 | 13.49 | 0.00% | 21/21 |
| UD-Q4_K_S CPU steps | 567.59 | 406.11 | 49.99 | 70.02 | 69.83 | 144.96 | 69.83 | 19.51 | 19.51 | 0.00% | 21/21 |
| Q3_K_XXS Metal | 659.89 | 249.44 | 62.11 | 72.46 | 114.62 | 145.17 | 67.03 | 15.14 | 13.96 | 0.00% | 21/21 |
| MiniCPM5-15B-A2.5B Q4_K_M | 267.41 | — | 110.29 | 114.50 | 107.07 | 232.91 | — | 17.02 | 10.00 | 0.00% | 15/15 |
| Nanbeige4.3-3B Q6_K | 125.36 | — | 41.14 | 40.41 | 59.34 | 92.80 | — | 6.98 | 5.70 | 0.00% | 15/15 |

All Qwen runs used Qwen4-35B-A3B with 256/256 experts per layer. The default servers logged 40-layer Metal prefill and Metal steps. The CPU control set only `OXE_METAL_QWEN_STEP=0` and logged no Metal steps. The 16K rate includes the initial 4,096-row Metal pass and the remaining prompt processing. Host work includes embedding gathers and native depth-three MTP drafting.

Q3 follows [Wave 16A](V090-WAVE16A-METAL-Q3K-Q2K.md). The [GSQ-RCO first shard](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/38e9fe264223145a2c0b52e77d569da0a1161e9f/Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf) matched the preset SHA-256 and 14,460,526,880-byte length. Both quantizations used the local UD-Q4_K_S IQ4_NL n-gram shard. These results do not cover the published BF16 table. MiniCPM5 and Nanbeige automatically discovered DSpark and DFlash2 respectively. Their peaks include building fresh packed weight caches.

## Strict verification and context

Each row compares three fresh servers against one separate `--spec-type none` process using the same backend, input IDs and request order. Exact requires identical generated token IDs, text, stop type, token count and truncation flag. Each Qwen arm matched 18 greedy and three seeded samples. The smaller models matched all 15 greedy requests each. The Q4 Metal and CPU plain outputs differed on five prompts. These comparisons test speculation within a backend. A single seed cannot establish distributional equivalence.

The [server default](../../crates/server/src/main.rs) is 16,384 positions. A prompt of that length [fails the context check](../../crates/server/src/generate.rs). The 16K workload used **16,320 input + 64 output** to leave generation room without overriding context. Every run processed the full prompt and returned all 64 tokens. The server marked the response `truncated=true` at the context boundary with stop type `limit`. This differs from earlier 16,384-input tests at enlarged context.

## Q4 idle release and replay

The default idle-release timer is off. In a separate three-process check of #291, `--oxe-idle-release-secs 4` armed eviction. Median RSS immediately after a 4,096-token prompt and 64 generated tokens was **14.28 GiB**. Eight seconds later it was **3.69 GiB**. Each server logged release of its expert arena. Repeating the uncached request after release matched the plain control on all three runs. The post-replay CPU window in these diagnostic runs overlapped another release and measured 6.29% median. The table reports steady idle CPU from the default workload schedule.

## Default multi-stream chat

`GET /health` reported `multi_stream=true` and `fair_quantum_ms=250`. Three fresh Q4 servers each ran a solar-eclipse explanation and a merge-sort request serially, then concurrently in distinct sessions. All six overlapping requests yielded five times each and matched the serial assistant message bytes after canonical JSON encoding, finish reason and 128-token count. Median time for both concurrent replies was **3,797 ms**. The chat check compares response messages. The completion tests above compare token IDs directly.

Two serial calls took **4,071 ms** median with defaults and **4,041 ms** with `OXE_FAIR_QUANTUM_MS=0` (FIFO), a **0.73% increase**. The ranges overlapped at 3,984–4,086 ms and 4,013–4,062 ms respectively. Serial decode rates were 62.42 and 84.05 tok/s by default versus 62.85 and 83.70 with FIFO. Three runs do not establish a zero single-stream penalty.

## Reproduction

Build the pinned libraries with `tools/ci/build_ggml_prod.sh` and `OpenMP_ROOT` unset. Use Rust 1.99.0 and `cargo build --release --locked -p server --bin oxe-server --features flash`. Start each process with only model, loopback host and port 19963, plus the explicitly identified controls. Use fresh XDG cache directories and the same on-disk Qwen expert sidecars after preparation. Filesystem cache, clocks and background load were uncontrolled. The Q3 download overlapped earlier runs.

Use [live.py](../../tools/lab/m4-night/live.py) to render the v0.5.18 source with thinking disabled after health and props, then wait six seconds. For the longer prompt take the first 16,288 and last 32 IDs. Follow table order with 64 outputs per prefill, 128 prose, 160 code, 192 per edit and 48 sampled prose. Use nonstreaming `/completion` at temperature zero except sampled prose at 0.6 with seed 42. Only the warm edit enables prompt caching and repeats the cold edit session. It reused all 985 Qwen, 983 MiniCPM5 or 1,066 Nanbeige tokens. Chat tests used nonstreaming `/v1/chat/completions`, temperature zero, thinking off and prompt caching off.

Read RSS via macOS `ps` after two seconds of settling and CPU via the change in process CPU time over the next three seconds at centisecond resolution. A reading of 0.00% means no observed increment. Peak RSS comes from `wait4` after SIGTERM and clean exit. Process RSS does not measure total unified memory use. Token hashes use little-endian uint32 IDs. Text and message hashes use UTF-8 JSON with sorted keys, compact separators and unescaped Unicode.
