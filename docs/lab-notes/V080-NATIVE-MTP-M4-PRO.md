# Native MTP on Apple M4 Pro

> The preliminary cold-start mismatch below predates the prewarm fix. The release candidate passed all three cold-start Metal replays. [See the v0.8.0 release measurements](V080-BENCH-M4-PRO.md).

On 16 December 2026, the built-in Qwen4 head at depth cap 3 produced 63.02 tok/s on prose and 78.85 tok/s on code, with no companion model. Plain decoding reached 31.34 and 32.46 tok/s. DFlash2 plus SAM reached 114.37 tok/s on the cold edit and 147.07 tok/s on the warm edit. These short runs do not establish a preferred default.

## Controlled CPU comparison

All 28 speculative completions matched plain decoding byte for byte by SHA-256 of the 48 generated token IDs, serialized as little-endian u32. The hashes also matched on a separate CPU run. A fresh release build of this branch reproduced all 20 stock-server hashes across plain AR, native depths 1–3 and DFlash2 plus SAM. Timing columns show one request per workload. Prefill is the complete 154-token cold edit. The next four columns show decode tok/s. Acceptance divides total accepted drafts by total proposed drafts over all four requests. Peak RSS is the server process high-water mark in GiB from Darwin `wait4`.

| Configuration | Prefill tok/s | Prose | Code | Cold edit | Warm edit | Acceptance | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain AR | 258.60 | 31.34 | 32.46 | 34.30 | 33.53 | — | 19.52 |
| Native 1 | 247.75 | 58.39 | 73.41 | 90.16 | 109.33 | 74.8% | 20.09 |
| Native 2 | 198.35 | 54.34 | 40.51 | 91.75 | 117.28 | 77.8% | 19.88 |
| Native 3 | 247.74 | 63.02 | 78.85 | 94.58 | 120.74 | 78.4% | 20.06 |
| Native 1 + SAM¹ | 247.27 | 55.77 | 73.43 | 102.26 | 139.61 | 87.5% | 20.08 |
| Native 2 + SAM¹ | 247.57 | 60.84 | 73.63 | 104.37 | 156.89 | 83.6% | 19.91 |
| Native 3 + SAM¹ | 245.58 | 60.99 | 72.43 | 81.11 | 78.71 | 87.0% | 19.91 |
| DFlash2 + SAM | 246.23 | 48.68 | 69.66 | 114.37 | 147.07 | 65.8% | 20.18 |

¹ The stock Qwen4 native path offers n-gram lookup alongside `blk.40`. It only exposes SAM on the DFlash2 path. For the three native + SAM rows a temporary benchmark module rebuilt the repository's `SuffixAutomaton` from committed lookup tokens at each proposal. It called `try_draft` with the anchor, minimum match 5, minimum continuation 4 and the existing lookup depth cap. On a miss it retained the existing lookup. The regular cost model chose between history and neural proposals and the target verified them. The three runs observed 12, 10 and 15 SAM proposal hits respectively. These counts include proposals the planner could decline. The rebuild and logging time are included. This experiment does not add a server flag.

## Method and scope

- Apple M4 Pro, 48 GiB, macOS 27.2.1 arm64. The two Qwen4-35B-A3B UD-Q4_K_S GGUF shards used the local R4 expert cache. All 256 experts per layer were resident before each timed series. The DFlash2 BF16 GGUF loaded with the server's Q4_K draft quantization, tree mode, SAM and depth cap 7.
- The server used the existing [Qwen4 graph at b4ffafe](https://github.com/oxstack/oxe/blob/b4ffafe99fb5c69ca2384e2c097b907a0f18ba71/crates/server/src/qwen4_engine.rs). The graph is separate from the generalized model library tested with synthetic checkpoints. The native + SAM binary used the temporary proposal substitution above. Both builds used release mode with the flash feature and locally cached production ggml archives. The M4 build used the same archives for the linker’s M1 slot. No M1 test was performed.
- Each configuration started a fresh server with `--engine qwen4 --ctx-size 1024 --flash-threads 8 --flash-threads-batch 8 --no-idle-reprefill --echo off` and `OXE_METAL_QWEN_PREFILL=0`. The model directory held only target shards and R4 files. Plain used `--spec-type none`. Native used `--draft` 1, 2 or 3. Only DFlash2 supplied `--draft-model`. `OXE_DSPARK_SAM` was 1 for SAM rows and 0 otherwise. Native depth is an adaptive cap. The server reported a 16,384-token `blk.40` draft vocabulary.
- After expert prewarming, `/completion` received prose (14 tokens), code (20), cold edit (154), then a follow-up edit (169 including 154 reused). All used strict mode and temperature zero. Warm throughput covers the 15 new prompt tokens separately in the [JSON receipt](V080-NATIVE-MTP-M4-PRO.json). The receipt includes the prompts, server timings, token hashes, acceptance counters, binary hashes and peak RSS. Decode uses `predicted_per_second`. Cold refers to prompt reuse, with weights already warm.

## Library coverage

For GGUF, `Header::nextn` separates the backbone from advertised or appended heads. Load the first head with `MtpWeights::load`, set `EngineOptions::verify_lanes` to at least depth + 1, then use `MtpDriver::step` or `step_with_sam`. The latter takes a caller-maintained automaton of committed history. The library chains one head at depths 1 through 4. The server and admission tool retain their own limits. DeepSeek and GLM metadata discovery does not cover execution of compressed MLA or grouped routing. The synthetic execution tests cover Qwen3.5-style dense and MoE blocks.

For supported HF targets, `mlx::Model::mtp_head` validates the optional head on demand. `mlx::mtp::MlxMtpDriver::new(&model, capacity, true)` enables SAM. Call `prefill` for the initial anchor and `step` for accepted tokens plus the next anchor. This greedy library API uses the existing target decoder and separate draft KV. The server's MLX path has no new automatic selection in this change.

## Preliminary parity failure

An earlier run allowed automatic Metal prefill and began requests before expert prewarming finished. The last edit changed a digit inside the prompt and reused zero tokens. Five configurations differed from plain on that request, including native depth 3 and DFlash2 plus SAM. The JSON preserves all preliminary results. The cause is unresolved. The controlled comparison fixed CPU prefill and changed the follow-up to reuse the complete prompt. Its parity result applies only to that schedule. It cannot establish Metal parity or justify enabling a new default.

Replaying the original four prompts with automatic prefill **after** expert prewarming produced 28/28 matches. Plain AR and DFlash2 logged Metal chain execution for both 154-token edits. The native configurations did not log those submissions. The repeat checks output stability across those runs. It does not isolate the cause of the earlier failures or compare full-vocabulary logits.
