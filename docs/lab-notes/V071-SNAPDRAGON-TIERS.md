# Snapdragon X Elite tier benchmarks for the v0.7.1 preview

[Source including PR #187](https://github.com/oxstack/oxe/commit/8bee144b97447c8af0900da1c1bc2a1198dcc8f1) · [HTTP timings, counts and SHA-256 hashes](V071-SNAPDRAGON-TIERS.json)

All 30 greedy strict responses matched their same-build plain controls. We compared request, UTF-8 content and full assistant message SHA-256, finish reason and token usage. This checks these HTTP responses only. It does not establish logit equality or sampled decoding parity. Fast and turbo can change text and can be slower. All modes use strict prefill.

**Release gate failed.** Qwen4 plain warm reached 29.8 of 30 tok/s, strict cold 102.6 of 124 and strict warm 87.5 of 139. The corrected inputs recover much of the reported loss. The remaining gap is unresolved.

## Three-pass medians in tokens per second

Prefill covers the entire uncached summary prompt. Summary reports decode for that same request. All other rows report decode. Counts are input / cached / output tokens. Each warm edit repeats the preceding cold edit in the same session.

| Model | Workload | Counts | Strict | Fast | Turbo | Plain |
|---|---|---|---:|---:|---:|---:|
| MiniCPM5 | Cold edit | 983 / 0 / 192 | 68.1 | 64.4 | 213.0 | 48.2 |
| MiniCPM5 | Warm edit | 983 / 983 / 192 | 197.0 | 113.9 | 111.0 | 50.2 |
| MiniCPM5 | Prefill | 2129 / 0 / 64 | 757.7 | 761.3 | 626.1 | 668.3 |
| MiniCPM5 | Summary | 2129 / 0 / 64 | 43.9 | 49.5 | 67.2 | 37.0 |
| MiniCPM5 | Prose | 32 / 0 / 128 | 63.1 | 58.3 | 70.2 | 60.6 |
| MiniCPM5 | Code | 44 / 0 / 160 | 64.6 | 65.2 | 78.3 | 60.0 |
| Qwen4 | Cold edit | 985 / 0 / 192 | 102.6 | 107.8 | 120.8 | 30.4 |
| Qwen4 | Warm edit | 985 / 985 / 192 | 87.5 | 111.0 | 111.9 | 29.8 |
| Qwen4 | Prefill | 5548 / 0 / 64 | 318.4 | 311.0 | 328.7 | 316.4 |
| Qwen4 | Summary | 5548 / 0 / 64 | 67.5 | 65.0 | 73.5 | 29.2 |
| Qwen4 | Prose | 44 / 0 / 128 | 82.1 | 79.7 | 78.2 | 30.8 |
| Qwen4 | Code | 53 / 0 / 160 | 56.0 | 79.0 | 155.6 | 30.1 |

Qwen4 fast and turbo beat strict on both edit medians and code. Both trailed strict on prose. The warm strict passes measured 118.1, 87.5 and 81.1 tok/s with all 204 reported draft tokens accepted each time. Qwen4 fast matched plain text on 15/15 requests and turbo on 14/15. The difference was a prose response.

MiniCPM5 fast warm edits measured 102.8, 210.3 and 113.9 tok/s with 170/239, 186/186 and 169/239 accepted drafts. Strict accepted 185/185 each time. Both slower fast passes had lower acceptance. This model used the same Q4_K_M and DSpark files throughout. Across the five tasks fast matched plain text on 6/15 requests and turbo on 9/15.

## Reproduction

- Snapdragon X Elite 12c (X1E80100, 32 GiB, Linux aarch64, cma=2G). The release build used the locked server dependencies with `flash,flash-npu-device`, the installed Open-LLVM Hexagon v73 skeleton and `--oxe-npu-prefill device`. The resident service was stopped during measurement.
- MiniCPM5-15B-A2.5B Q4_K_M with DSpark used a 4,096 microbatch. Qwen4-35B-A3B UD-Q4_K_S with DFlash2 BF16 used 2,048. Both Qwen4 starts prewarmed all 40 layers with 256/256 experts.
- Use a 16,384-token context, no idle reprefill, draft depth 7, `OXN_ATTENDED=1`, `OXE_NPU_STRICT=1`, `OXE_BATCH_MAX_SEQS=1` and Qwen4 `OXE_PREWARM=1`. Run three passes with `--spec-type none` first. Restart with the draft and rotate strict, fast, turbo one place per pass.
- Replay the [original prompts](V070-X-ELITE-SHOWCASE.json) with the v0.5.18 character slices using [the tier request builder](../../tools/lab/macos/tiers.py). Send serial nonstreaming chat at temperature zero with thinking disabled. Use the base alias `lab` for plain and strict. Within each tier send summary, prose, Rust LRU, cold edit and warm edit in order. Only the last request enables cache reuse. Hash sorted compact JSON with literal Unicode.
- Median client wall time minus reported prompt and decode time was 1.08 ms over 120 requests. This includes queueing and local HTTP handling.

## Process memory

Each server ran with MemorySwapMax=0. We sampled VmHWM and VmSwap every 100 ms. Peaks cover the entire server run and exclude external driver allocations. Each speculative process served all three tiers.

| Process | Peak RSS (GiB) | Swap (B) |
|---|---:|---:|
| mini-plain | 10.15 | 0 |
| mini-spec | 11.14 | 0 |
| qwen-plain | 20.85 | 0 |
| qwen-spec | 22.05 | 0 |

## Isolating the reported regression

An earlier local runner took the first shard matching `*/*00001*.gguf` and separately populated its report from the v0.7.0 file list. With both models installed, the first match was OBLITERATED Q4_K_M. Its 16.88 GiB expert cache and 13 hot slots per layer match the earlier logs. UD-Q4_K_S uses 18.06 GiB. The community sidecar has Q4_K down projections in all 40 layers, while UD uses Q5_K. [32c12a6](https://github.com/oxstack/oxe/commit/32c12a6) accepted the community BF16 PLE weights, allowing the wildcard mistake to produce plausible results. The selector lived outside the engine repository.

These single observations use fresh servers with only the two edits, 985 input tokens for Qwen4 and 983 for MiniCPM5, then 192 output tokens. The warm request reused the entire prompt. All ten strict responses matched plain. See `quick_controls` in the JSON for the input files, timings and hashes.

| Build and target | Plain cold | Plain warm | Strict cold | Strict warm |
|---|---:|---:|---:|---:|
| Installed v0.7.0 · UD-Q4_K_S | 28.8 | 30.4 | 51.4 | 117.4 |
| 8bee144 · UD-Q4_K_S | 30.1 | 30.8 | 97.0 | 107.5 |
| 8bee144 · OBLITERATED Q4_K_M | 18.8 | 19.6 | 30.5 | 33.2 |
| Installed v0.7.0 · MiniCPM5 | 51.0 | 51.2 | 66.4 | 188.0 |
| 8bee144 · MiniCPM5 | 50.0 | 50.5 | 62.4 | 207.9 |

The community model reproduced the reported 19.5 plain and 32.8 strict warm rates within 0.4 tok/s on the same executable. All three Qwen4 warm controls reported 204/204 draft tokens accepted. All used device prefill, full expert residency and SAM with DFlash2 in speculative mode. Automatic QSA paging activates only above 65,536 tokens. The initial partial-residency startup was excluded before timing.

The [v0.7.0 reference](V070-X-ELITE-SHOWCASE.md) used single observations after a clean boot. This run used AC power on a live desktop with the performance power profile and schedutil governors. The quick controls and the full workload have different prompt histories. Neither comparison identifies a same-model engine commit responsible for the reported collapse.

## Three-pass edit-only controls

After the full run we reversed binary order, running 8bee144 first. We started a fresh speculative server for each model and build and used the same three rotations with only the cold and warm edit pair. The shorter schedule changes prompt history and total runtime. Each strict response matched the corresponding same-build quick plain control. The JSON records all passes under `edit_only_controls` with `main` for 8bee144 and `release` for installed v0.7.0.

| Model and build | Cold strict | Cold fast | Cold turbo | Warm strict | Warm fast | Warm turbo |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4 · 8bee144 | 121.8 | 113.0 | 125.1 | 108.5 | 108.9 | 125.6 |
| Qwen4 · v0.7.0 | 89.9 | 126.8 | 109.7 | 94.4 | 112.1 | 137.5 |
| MiniCPM5 · 8bee144 | 154.8 | 152.8 | 205.4 | 121.7 | 163.9 | 160.0 |
| MiniCPM5 · v0.7.0 | 91.5 | 175.1 | 111.6 | 195.5 | 192.3 | 153.6 |

The edit-only Qwen4 medians improved over the installed control but still missed both strict floors. MiniCPM5 strict warm edits were slower here despite the opposite result in the quick comparison. These runs do not establish a shared cause.

## Running the checks

Build the release server with the features above. Stop the resident service gracefully and run the following from the repository root with a new output directory, then restore the service. The model root should have one subdirectory per GGUF set.

```sh
python3 -IB -m unittest discover -s tools/lab/snapdragon
systemd-run --user --wait --collect --same-dir -p MemorySwapMax=0 -p SendSIGKILL=no \
  python3 -B tools/lab/snapdragon/bench.py "$MODELS" "$SOURCE" "$RESULTS" --dsp "$DSP"
```

The runner verifies exact filenames and byte lengths against the release manifest, checks server arguments, waits for complete Qwen4 prewarm and compares strict responses to plain. It reports failures below 30 plain warm, 124 strict cold or 139 strict warm tok/s after writing the measurements. Use `--model qwen --quick` for an edit-only check and `--server` to choose another executable.
