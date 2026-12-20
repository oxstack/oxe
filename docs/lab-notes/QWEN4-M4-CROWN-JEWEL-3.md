# Qwen4 strict Metal steps on M4 Pro

All three experiments remain **off by default**. All five runs matched 392 greedy and 96 seeded-sampled token IDs on 13 identical requests. The combined run reached 67.08 vs 65.98 tok/s on code, but warm 16K append TTFT increased from 26.04 to 27.66 s and warm edit fell from 158.65 to 155.96 tok/s. The repeat pass hit every PLE row, yet the ordinary cache already has room for this workload. The measurements do not establish a consistent speedup. Runs were sequential and each decode case ran once, so thermal drift, OS caching and adaptive draft widths can influence comparisons.

## Hardware and inputs

Apple M4 Pro, 12 CPU cores, 48 GiB unified memory, arm64 macOS 27.3 (26C62), rustc 1.99.0. Base commit `286dcf78a70ce9694d582d2ee81cc35cfd3caf94`. Local Qwen4-35B-A3B UD-Q4_K_S, two GGUF shards, existing R4 sidecar, all 256 experts per layer resident. No model download. Shard SHA-256 in order

```text
abc32169ddeeec56f2a246a9372d2456ffe03073b5ef0fd901a9f38fe77f3080
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
```

## Exactness on the physical GPU

The ignored server library test `native_metal_progressive_head_bits` ran in five fresh processes, one per configuration. It hashed little-endian FP32 bits of 44 finite rows of 248,320 logits each. These include one 154-token prefill, seven singleton continuations, four full eight-row verification references and four post-commit continuations. All five digests matched

```text
f63714e4dc6f93d6b23156599da1846adb2dfadb2ff3a3d80580de3600d1221f
```

Within each process the test also compared every evaluated argmax row bit for bit against the exhaustive reference, checked winners and required skipped rows to reject deferred reads. With early stop enabled the four cases skipped 6, 6, 0 and 2 of 8 rows respectively (first rejection, second rejection, full acceptance, interleaved tree). The cache-only pass started empty and saved 2,768 rows. The combined pass loaded 2,768 rows and recorded 3,664 hits with zero misses. The separate `native_metal_window_rejection_replays_full_logits` test passed with all three switches on across widths 1–25, including rewind and noncontiguous tree commits. These checks use the same backend and prompt schedule throughout.

## Single-build HTTP matrix

The binary SHA-256 was `d3cafd7ab33779c82fb219bc0e2944556ec9b38a0ceeeabd4d8bb5fa7c10faf7`. One release binary served all five configurations in table order. After the timing build, the snapshot writer switched to the equivalent fixed-array slice iterator for pinned Clippy and gained a save call at accelerator teardown because server shutdown bypasses destructors. Neither change runs during timed requests. A separate test-profile server restart exercised the final SIGTERM path with a 154-token prompt (IDs 42 through 195) and two greedy outputs. The first process reported 2,464 prompt misses. Its replacement loaded 2,480 rows and reported 2,464 prompt hits with zero misses. Both returned IDs 196 and 1517.

Each process used Metal auto, host PLE, `OXE_METAL_QWEN_LONG=1` for resident continuations, a 24,576-token context, 2,048 ubatch, eight threads for decode and prefill, built-in MTP (requested draft 5, engine reported depth 4), and a fresh cache directory. Each append reused a 4,096-token prefix and processed exactly 8,192 or 16,384 **additional** tokens. The 4K columns give medians over the four base requests with no prefix reuse. Long requests generated one token each. Decode rows report single 96-token runs, with 8 prose, 21 code and 1,159 edit prompt tokens. Warm edit reuses the entire prompt. Sampling uses the prose prompt at temperature 0.7, top-k 40 and seed 314159. RSS comes from Darwin `wait4` and excludes any memory the OS does not charge to that process.

### Prefill throughput, wall TTFT in ms and peak RSS

| Setting | 4K tok/s | 4K TTFT | +8K cold | +16K cold | +8K warm | +16K warm | RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off | 665.87 | 6152.98 | 12872.98 | 26119.31 | 12790.52 | 26038.45 | 17.24 |
| Async L0 | 668.41 | 6129.75 | 12946.75 | 26213.55 | 12870.81 | 26792.88 | 16.86 |
| Cache | 653.62 | 6268.60 | 12930.48 | 27343.92 | 13347.48 | 28105.66 | 16.92 |
| Head | 635.15 | 6450.90 | 12849.72 | 28399.07 | 13415.25 | 27903.73 | 16.98 |
| All | 657.67 | 6230.82 | 12814.87 | 27798.11 | 13207.99 | 27663.62 | 17.74 |

### Wall TTFT in ms / server decode tok/s

| Setting | Prose | Code | Cold edit | Warm edit | Sampled |
|---|---:|---:|---:|---:|---:|
| Off | 197.23 / 54.09 | 170.41 / 65.98 | 1878.85 / 54.12 | 2.44 / 158.65 | 81.46 / 57.92 |
| Async L0 | 133.88 / 60.35 | 162.67 / 66.76 | 1875.36 / 54.91 | 2.52 / 158.77 | 64.56 / 58.67 |
| Cache | 145.84 / 57.79 | 161.59 / 66.02 | 2028.54 / 54.69 | 2.02 / 152.99 | 64.55 / 58.97 |
| Head | 126.99 / 59.28 | 167.01 / 66.68 | 1984.65 / 54.44 | 2.53 / 155.88 | 62.10 / 58.34 |
| All | 203.76 / 55.77 | 160.40 / 67.08 | 1985.06 / 54.74 | 2.53 / 155.96 | 75.18 / 58.74 |

### PLE hits / misses (hit rate) and skipped / submitted greedy verify rows

| Setting | First pass | Repeat pass | Skipped rows |
|---|---:|---:|---:|
| Off | — | — | — |
| Async L0 | — | — | — |
| Cache | 255,000 / 269,288 (48.64%) | 524,288 / 0 (100.00%) | — |
| Head | — | — | 61 / 522 (11.69%) |
| All | 255,000 / 269,288 (48.64%) | 524,288 / 0 (100.00%) | 63 / 523 (12.05%) |

Among eligible widths alone, head-only skipped 61/368 rows (16.58%) and combined skipped 63/372 (16.94%). The sampled path skipped zero. The combined token-list SHA-256 (compact JSON array of the 13 token arrays in request order) was `d951207c818322db3eafed8e5a051acdaed2b46e3e5c0aa9b5de1a2c77b5f218` for every configuration.

The PLE columns use differences of cumulative counters reported after each long prefill. A dash indicates that diagnostics were disabled. The skipped-row denominator includes strict greedy argmax calls below width four, which cannot skip. The per-request [JSON receipts](QWEN4-M4-CROWN-JEWEL-3.json) include request and output ID hashes. Counter deltas for short requests span the previous decode and the current prefill because PLE reports at the start of decode.

## Reproduction

Set MODEL to the first local shard. Use an empty results directory. The harness reads a pinned Rust source file from local Git history and sends raw token IDs to the loopback server. It records wall time through the first nonempty stream chunk or final event, server timings, cache counter deltas, request hashes, committed IDs and process peak RSS. The second pass repeats the same appends in new sessions. Cold and warm refer to the first and second workload pass within one prewarmed server. The macOS filesystem cache was left intact.

```sh
cargo build --locked --release -p server --features flash --bin oxe-server
python3 tools/lab/macos/qwen_cj3.py "$MODEL" target/cj3-results
# Repeat with the harness's five environment combinations for the bit test.
OXE_MODEL_QWEN4="$MODEL" OXE_METAL=auto OXE_PREWARM=1 \
  cargo test --locked -p server --features flash --lib native_metal_progressive_head_bits -- --ignored --nocapture
```

The all-off configuration keeps the existing 64 MiB host Clock budget. The persistent setting replaces it with a 256 MiB budget (218.9 MiB allocated for 2,763,306 rows including index and eviction metadata). The existing prefill chain already uses a shared event to overlap host gather with layer zero. The async switch changes the resident step encoder only. The head switch only changes strict greedy argmax verification at widths of at least four. Full logits, sampled top-k, profiling and head audit retain the exhaustive head. A skipped row reduces computation, but the two waves can each read the same packed weights.
