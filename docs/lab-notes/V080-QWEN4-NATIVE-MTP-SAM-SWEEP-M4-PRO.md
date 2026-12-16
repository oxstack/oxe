# Qwen4 built-in MTP and widened SAM on Apple M4 Pro

> This development sweep isolates the Metal prefill change. Its prompt sizes differ from the release sweep. [See the v0.8.0 release measurements](V080-BENCH-M4-PRO.md).

**v0.8.0 preview · 16 December 2026 · [Metal capture build](https://github.com/oxstack/oxe/commit/2c16e033c430dd7656fbe71a9cb655d444b3931e) · [earlier sweep](https://github.com/oxstack/oxe/blob/b7482879b4befe8bdd0f712aabaf62a7deae3905/docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-SWEEP-M4-PRO.json)**

Native MTP now runs the 40-layer Metal chain. Median whole-prompt prefill rose **52.3%**, from 399.92 to 609.16 tok/s. DFlash2 reached 630.44 tok/s on this run, leaving a 3.4% gap. Median peak RSS was effectively tied. Native led on prose, code and one sampled workload without a separate draft model. DFlash2 retained the lead on decode after prefill and both edits.

## 16K medians before and after

Rates are tokens per second except peak RSS. The first row measures the complete prompt. The other speed rows measure decode. Both sweeps used the same files and workload on this 48 GiB Mac.

| Measurement | Native before | Native now | DFlash2 before | DFlash2 now |
|---|---:|---:|---:|---:|
| Prefill (5,548 tokens) | 399.92 | 609.16 | 627.91 | 630.44 |
| Decode after prefill | 55.98 | 56.84 | 59.49 | 60.78 |
| Prose | 66.17 | 67.16 | 57.74 | 45.68 |
| Code | 71.95 | 70.07 | 66.01 | 64.52 |
| Cold Edit | 127.14 | 140.17 | 141.53 | 141.64 |
| Warm Edit | 154.06 | 160.88 | 175.60 | 175.28 |
| Sampled prose | 113.79 | 105.64 | 113.46 | 102.50 |
| Peak RSS (GiB) | 22.08 | 21.01 | 21.05 | 21.03 |

## All passes on the Metal capture build

Plain AR ran once. N uses built-in MTP with depth cap 3 and widened SAM. D uses DFlash2 with depth cap 7 and SAM. Medians and means use unrounded observations.

| Measurement | Plain | N1 | N2 | N3 | N median | N mean | D1 | D2 | D3 | D median | D mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Prefill (5,548 tokens) | 634.06 | 609.16 | 611.55 | 607.80 | 609.16 | 609.50 | 630.44 | 630.07 | 631.35 | 630.44 | 630.62 |
| Decode after prefill | 28.67 | 56.60 | 57.37 | 56.84 | 56.84 | 56.94 | 57.94 | 61.04 | 60.78 | 60.78 | 59.92 |
| Prose | 31.37 | 66.73 | 67.16 | 67.18 | 67.16 | 67.03 | 52.35 | 45.68 | 45.40 | 45.68 | 47.81 |
| Code | 32.01 | 71.98 | 64.85 | 70.07 | 70.07 | 68.97 | 64.52 | 66.42 | 62.62 | 64.52 | 64.52 |
| Cold Edit | 31.89 | 94.48 | 144.08 | 140.17 | 140.17 | 126.24 | 133.72 | 148.14 | 141.64 | 141.64 | 141.16 |
| Warm Edit | 33.52 | 160.88 | 166.30 | 151.10 | 160.88 | 159.43 | 175.28 | 175.92 | 162.47 | 175.28 | 171.23 |
| Sampled prose | 34.04 | 111.05 | 105.64 | 104.08 | 105.64 | 106.92 | 111.08 | 102.50 | 92.84 | 102.50 | 102.14 |
| Peak RSS (GiB) | 20.20 | 20.73 | 21.22 | 21.01 | 21.01 | 20.99 | 21.03 | 21.06 | 20.56 | 21.03 | 20.88 |

**30/30 strict comparisons matched** Plain AR on request hash, output hash, usage and finish reason. All servers logged the 5,548 and 985 row chains in each tier. No measured server interval showed an increase in system swapouts. All seven sampled outputs shared the earlier 48-token content hash `c97091ef1a57ff5650088838a3161b7ec9b23f9909e48480823f08528cd899b6`. One seed cannot establish distributional equivalence. DFlash2 prose varied substantially between sweeps, so the relative lead on this run should not be generalized.

## Edit timing and verification

Native Cold Edit median prompt time fell from 2,724 to 2,279 ms and wall time from 4,235 to 3,650 ms. DFlash2 took 2,093 and 3,505 ms respectively on this build. Native's median Cold Edit decode rate trailed by 1.0%. Its mean trailed by 10.6% including the 94.48 tok/s first pass. Three passes do not isolate the cause of that variation.

Warm Edit reused all 985 prompt tokens. Native median wall time fell from 1,249 to 1,199 ms versus 1,098 ms for DFlash2. Median native draft and acceptance counts fell from 203 and 193 to 190 and 180. DFlash2 accepted 181 of 181 in each pass. Both paths can verify linear copies with the same target argmax graph. Extra proposals and native catch-up work remain even with prompt reuse. The timings do not isolate their individual costs. On the long prompt, median checkpoint time was 232 ms for Native and 6 ms for DFlash2. Checkpointing can flush deferred draft KV.

## Why the paths differed

The Metal guard required mode 0. Native calls `decode_h` or `decode_h_quiet` in mode 2. Each prompt token needs its parent's four residual streams for the deferred `blk.40` KV and index update. The last residual seeds the next draft. Saving only that row would leave earlier draft KV incomplete.

The fresh 128–6,144 row path now copies the chain's completed residuals into the graph's contiguous FP32 output after checking tensor identity and shape. The head still selects the last row. Mode 1 verification stays outside the chain. Native Metal has a distinct cache tag so older native state cannot alias the new path. Native greedy verification also respects the remaining output budget on Apple, avoiding work on a SAM suffix that would be discarded.

At 16K, two Q8_0 tensors of 512 elements per position cost 17 MiB together. The compact index adds about 1 MiB. The GGUF spans for `blk.40` total 566.37 MiB including 528 MiB for its three expert tensors. The old 593 MiB comment describes skipping the head at 64K. It cannot predict the RSS difference between two complete servers with different drafters. Mapped bytes need not all be resident.

A 5,548-row FP32 capture at 8,192 floats per row occupies 173.375 MiB. The server now writes fresh prompt rows directly into the deferred catch-up allocation, with one extra seed row, instead of keeping a second prompt-sized verification vector. It also applies the existing cold mapping release after native prefill. The Metal change allocates no additional GPU buffer. Peak RSS includes the graph, caches, and CPU scratch. These runs cannot attribute its entire change to one allocation.

For a separate retention check, a fresh native server ran ten uncached 985-token Cold Edit requests with eight output tokens each. All ten logged the Metal chain and matched one another. After each response, `vmmap -summary` showed 115 IOAccelerator graphics regions and 422.9 MiB of virtual space. Resident graphics memory rose from 387.1 to 390.8 MiB on request two and stayed there through request ten. No continuing growth was observed over this interval. This finite check cannot exclude every leak.

## Strict checks and cold start

The live `native_metal_prompt_matches_plain_and_quiet_replay` test compared finite full-vocabulary prefill logits bit for bit against Plain AR on IDs 42 through 195. All matched. Native quiet replay reproduced every parent row and the final seed bit for bit. All three calls logged a 154-row chain. Run with `OXE_MODEL_QWEN4="$MODEL" OXE_METAL=auto OXE_PREWARM=1 cargo test -p server --features flash native_metal_prompt_matches_plain_and_quiet_replay -- --ignored --nocapture`. This checks one same-backend numerical case. The HTTP comparisons below check generated outputs.

**28/28 cold comparisons matched** at context 1,024. All eight servers ran the 40-layer chain on both 154-token edits. Both edits used zero cached tokens. The historical `warm_edit` label here denotes a digit change. The first request followed health by 2.526–47.750 ms and always preceded the prewarm completion log. The package tests overlapped the early cold replay, so these startup timings serve only to describe request order.

Three fresh 16K servers also received the digit change as their first request, 6.703 ms after health for Plain AR, 6.993 ms for Native and 7.053 ms for DFlash2. All three ran the Metal chain. None had logged background completion at dispatch. **3/3** produced the same 48-token hash, `d8d909a10f24a48451f242747c6cccdf20514a7eb22e3ee604035fb72e920c1a`. The resident guard can finish loading experts inside the request.

To reproduce the original schedule, use context 1,024 and send the [prior receipt](V080-NATIVE-MTP-M4-PRO.json) `preliminary.prompts` in file order to `/completion` with its top-level `request` options. Start immediately after the first successful `/health` response. Use separate servers for Plain AR, native depths 1–3 each with SAM off and on, and DFlash2 with SAM. Set SAM off for this Plain AR. Hash generated token IDs as little-endian u32. For the direct test use only the last prompt. Cold refers to process startup with the system file cache left intact.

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
