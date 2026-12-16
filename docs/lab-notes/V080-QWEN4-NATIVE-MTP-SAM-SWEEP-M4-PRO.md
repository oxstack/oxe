# Qwen4 built-in MTP and widened SAM on Apple M4 Pro

**v0.8.0 preview · 16 December 2026 · [cfcef05](https://github.com/oxstack/oxe/commit/cfcef05bf7899aaec4708e7749239259e8d64bf0) · PR #228**

Keep DFlash2 available on Apple Silicon. Native avoids the companion download and led on two of five greedy decode medians and means. Its median advantage was 14.6% on prose and 9.0% on code. It trailed by 5.9% after prefill, 10.2% on Cold Edit and 12.3% on Warm Edit. Native also measured 36.3% lower whole-prompt prefill throughput and about 1 GiB higher median peak RSS. Three passes on one Mac give limited support for a universal default.

## 16K comparison

Plain AR ran once. N uses Native MTP with depth cap 3 and widened SAM. D uses DFlash2 with depth cap 7 and SAM. Rates are tokens per second. The first row measures prompt processing. Other rates measure decode. Medians and arithmetic means use unrounded values.

| Measurement | Plain | N1 | N2 | N3 | N median | N mean | D1 | D2 | D3 | D median | D mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prefill (5,548 tokens) | 629.55 | 399.92 | 407.39 | 395.02 | 399.92 | 400.78 | 627.91 | 629.40 | 625.87 | 627.91 | 627.73 |
| Decode after prefill | 28.93 | 55.98 | 57.78 | 51.55 | 55.98 | 55.11 | 59.49 | 60.61 | 46.64 | 59.49 | 55.58 |
| Prose | 31.80 | 66.17 | 67.14 | 51.95 | 66.17 | 61.75 | 61.64 | 57.74 | 54.13 | 57.74 | 57.84 |
| Code | 32.57 | 71.95 | 76.03 | 51.15 | 71.95 | 66.38 | 66.01 | 54.08 | 69.88 | 66.01 | 63.32 |
| Cold Edit | 27.48 | 126.09 | 129.78 | 127.14 | 127.14 | 127.67 | 141.53 | 140.82 | 143.43 | 141.53 | 141.93 |
| Warm Edit | 33.77 | 137.21 | 154.06 | 154.17 | 154.06 | 148.48 | 174.03 | 177.63 | 175.60 | 175.60 | 175.75 |
| Sampled prose | 33.54 | 110.35 | 113.79 | 114.56 | 113.79 | 112.90 | 113.46 | 124.66 | 98.99 | 113.46 | 112.37 |
| Peak RSS (GiB) | 20.10 | 22.08 | 22.47 | 22.06 | 22.08 | 22.20 | 21.05 | 20.21 | 21.25 | 21.05 | 20.84 |

All **30/30 strict comparisons** matched local Plain AR (15 per method). All five requests finished by length with 64, 128, 160, 192 and 192 output tokens. All seven sampled runs produced the same 48-token content hash, `c97091ef1a57ff5650088838a3161b7ec9b23f9909e48480823f08528cd899b6`. This differs from Yoga. One seed cannot establish distributional equality. Output parity cannot establish full-logit accuracy.

Automatic Metal selection was enabled throughout. Plain AR and DFlash2 logged 40-layer Metal chains for 5,548 and 985 rows in each tier. Native logged no such chains. These measurements compare the paths selected by the server. They do not establish that Native ran the same resident graph or that all Native work ran on CPU. No timed process interval showed an increase in system swapouts. All passes are included, including N3's lower prose and code rates and D3's lower decode after prefill.

## Cold-start replay

The [original M4 Pro experiment](V080-NATIVE-MTP-M4-PRO.md) reported five mismatches in 28 comparisons. On this build **28/28 matched**. All seven speculative configurations reproduced Plain AR on prose, code and both edits. Both 154-token edits reused zero tokens. The last changed a digit from 0 to 1 despite its historical label `warm_edit`. Plain AR and DFlash2 recorded a 40-layer Metal chain on both edits. Native recorded none.

For a direct test of the race, three additional fresh 16K servers received the digit-change edit as their **first** request. Dispatch began 7.046 ms after health for Plain AR, 3.418 ms for Native 3 + SAM and 3.952 ms for DFlash2 + SAM. All preceded the background completion log. Both speculative results matched Plain AR. The three 48-token sequences hashed to `d8d909a10f24a48451f242747c6cccdf20514a7eb22e3ee604035fb72e920c1a`. Plain AR and DFlash2 again logged the 154-row Metal chain.

To reproduce the original schedule, use context 1,024 and send the [prior receipt](V080-NATIVE-MTP-M4-PRO.json) `preliminary.prompts` in file order to `/completion` with its top-level `request` options. Start immediately after the first successful `/health` response (3.8–7.2 ms in this run). Use separate servers for Plain AR, native depths 1–3 each with SAM off and on, and DFlash2 with SAM. Set SAM off for this Plain AR. Hash generated token IDs as little-endian u32. For the direct test use only the last prompt. Cold refers to process startup with the system file cache left intact. The v9 guard can finish loading experts inside the request before dispatch. Absence of the background completion line does not establish partial residency during computation.

## Reproduction and measurement

Use Apple M4 Pro, 48 GiB, macOS 27.2.1 arm64. Build with cached production ggml archives and `cargo build --locked --release -p server --features flash`. The M1 linker slot pointed to the same cached archives on this M4. The [JSON receipt](V080-QWEN4-NATIVE-MTP-SAM-SWEEP-M4-PRO.json) records the binary hash, file hashes, cold replays and all 105 tier rows plus seven samples. Model, driver and input hashes match the [Yoga sweep](V080-QWEN4-NATIVE-MTP-SAM-SWEEP-X-ELITE.md). Use Qwen4-35B-A3B UD-Q4_K_S with both GGUF shards and the R4 expert cache in the target directory. Native uses the built-in `blk.40` head without a separate drafter. Only DFlash2 supplies the external BF16 companion.

```bash
git show b4e16c00:crates/server/src/workspace_sam.rs > wave5.rs
export OMP_NUM_THREADS=8 KMP_BLOCKTIME=0 OXE_BATCH_MAX_SEQS=1
export OXE_METAL=auto OXE_PREWARM=1 OXE_DSPARK_SAM=1
export XDG_CACHE_HOME="$(mktemp -d)"
args=(--spec-type none)
# args=(--spec-type mtp --draft 3)
# args=(--spec-type draft-dflash2 --draft-model "$DRAFT" --draft 7)
target/release/oxe-server --host 127.0.0.1 --port 19871 \
  --alias lab --fast-alias lab:fast --turbo-alias lab:turbo \
  --engine qwen4 --model "$MODEL" --ctx-size 16384 --ubatch-size 2048 \
  --flash-threads 8 --flash-threads-batch 8 --no-idle-reprefill "${args[@]}"
```

Set MODEL to the first shard. Use a fresh server and cache directory for each pass in order P, N1, D1, D2, N2, N3, D3. Wait for health and the prewarm log reporting 40/40 layers and 256/256 experts. Run `python3 tools/lab/macos/tiers.py qwen wave5.rs RUN.json` with a new output per pass. Strict runs first, then fast and turbo. Only Warm Edit reuses all 985 prompt tokens. Compare strict request and UTF-8 content SHA-256, finish reason and full usage against local Plain AR. Relaxed tiers are excluded from strict comparisons.

After each tier series, repeat the strict prose body with temperature 0.6, seed 42, max_tokens 48, sorted compact JSON and session header `X-Oxe-Session: strict-smoke`. Stop with SIGTERM and collect Darwin `wait4` peak RSS for the entire process. The `vm_stat` snapshots are machine-wide page counts (16 KiB pages). They do not measure per-process GPU allocations.
