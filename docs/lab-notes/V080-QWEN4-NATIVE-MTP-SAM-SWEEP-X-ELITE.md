# Qwen4 built-in MTP and SAM on Yoga

> This development sweep predates the switch to built-in MTP and widened SAM by default. [See the v0.8.0 release measurements](V080-BENCH-X-ELITE.md).

**v0.8.0 development preview · 16 December 2026 · Snapdragon X Elite**

Native depth three led DFlash2 on all five arithmetic mean decode rates and four of five medians. The median gap after prefill was −0.09 tok/s. Code was essentially tied at +0.07 tok/s. The 5,548-token prefill itself was 1.5% slower on the median. Keep automatic companion selection unchanged until the advantage is repeatable.

## Strict measurements

Rates are tokens per second. Each pass used a fresh server with a 16,384-token context. Plain AR ran once. D1–D3 use DFlash2 plus SAM at depth seven. N1–N3 use the same built-in blk.40 plus SAM configuration with neural depth capped at three. The first comparison ran native first, the second ran DFlash2 first, and the third ran native first. All runs retained zero bytes of peak cgroup swap.

| Measurement | Plain | D1 | D2 | D3 | D median | N1 | N2 | N3 | N median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5,548-token prefill | 219.48 | 204.33 | 240.77 | 213.94 | 213.94 | 210.80 | 183.82 | 229.15 | 210.80 |
| Decode after prefill | 26.49 | 35.58 | 16.73 | 37.59 | 35.58 | 35.49 | 35.59 | 34.98 | 35.49 |
| Prose | 30.33 | 35.37 | 34.28 | 32.00 | 34.28 | 42.99 | 37.78 | 43.06 | 42.99 |
| Code | 27.90 | 38.66 | 49.65 | 46.35 | 46.35 | 46.42 | 43.95 | 47.53 | 46.42 |
| Cold Edit | 29.24 | 90.95 | 69.38 | 69.04 | 69.38 | 96.00 | 83.38 | 54.67 | 83.38 |
| Warm Edit | 30.43 | 106.62 | 131.11 | 69.68 | 106.62 | 120.15 | 117.56 | 92.24 | 117.56 |
| Sampled prose | 28.43 | 40.12 | 44.33 | 39.88 | 40.12 | 44.46 | 44.30 | 37.04 | 44.30 |
| Peak RSS, GiB | 22.27 | 23.36 | 23.56 | 23.51 | 23.51 | 23.46 | 23.44 | 23.44 | 23.44 |
| Cgroup peak, GiB | 22.66 | 23.62 | 23.91 | 23.30 | 23.62 | 23.72 | 23.76 | 23.75 | 23.75 |

All 15 selected native comparisons and all 15 DFlash2 comparisons matched the local Plain AR request and response SHA-256, finish reason and token usage. The additional three native trials also matched all 15. The five output lengths were 64, 128, 160, 192 and 192 tokens. The hashes cover response content. They cannot establish a zero-ULP bound on full-vocabulary logits.

At temperature 0.6 the selected native median was 44.30 tok/s versus 28.43 for Plain AR (1.56×). All runs returned the same 48-token content hash, `0945e044af0007527df13a7e476892f37c32b13c08a8d323b24e35e9138f2892`. This single-seed smoke complements the passing Leviathan target-distribution and rejected-suffix rewind tests. It cannot establish distributional equality by itself.

The DFlash2 after-prefill run at 16.73 tok/s drafted 146 tokens for 50 acceptances compared with 89 for 48 on its first pass. Retaining it pulls down the DFlash2 mean. Warm Edit ranged from 69.68 to 131.11 for DFlash2 and 92.24 to 120.15 for native. Three passes give limited evidence for choosing a universal default. Peak RSS is process VmHWM. Cgroup peak includes charged file cache.

## What changed on Warm Edit

The previous [native depth-three result](V080-QWEN4-NATIVE-MTP-SAM-X-ELITE.md) accepted 173 of 175 proposals on Warm Edit. The bottleneck was how much that high acceptance bought per target pass. Native SAM offered at most seven tokens and its cost planner could shorten the match further. DFlash2 supports 15 proposals in the base tree and 24 in a qualifying linear burst, subject to its policy and available slots. The old native path already deferred blk.40 across pure SAM hits. It did not run the neural layer after every burst. The old 256-token flush threshold also exceeds this 192-token output for an initially empty queue.

The selected implementation keeps n-grams and scoped workspace copies at seven. Live SAM needs four available successors. It offers up to four proposals after a four-token match, seven after five to seven tokens, and 15 after longer matches. At a smoothed acceptance rate of 0.80 or higher, long matches can use 24. These longer linear copies bypass the short-copy cost estimate. Context, graph and expert limits still apply. Sampled proposals stop at 15 because the branch walk has a 16-bit lane mask including the anchor.

Only target-verified positions enter the pending queue. The engine still catches up before neural use and when required for state operations. The decode flush threshold now matches the 1,024-token catch-up chunk. At 8,192 floats per residual that is 32 MiB of logical hidden states at threshold, plus the crossing burst and allocator capacity. The threshold is a memory backstop. These timings do not isolate its effect. The existing planner can choose one to three neural steps from observed cost and acceptance and stop earlier on low confidence. A longer copy can skip those steps entirely.

## Additional trials

The first two columns below are arithmetic means over all three passes. The remaining columns are single full runs, each with depth three. Trial B used an output budget, gated four-token matches on acceptance, and changed the root cost test. Trial C retained the output budget, restored chain confidence floors, used a short-match cooldown and doubled the draft vocabulary to 32,768. Trial D used the original 16,384-token draft vocabulary, kept the output budget and unlocked 24 proposals at 0.55. The selected code returns to trial A, the first native configuration, at revision `45de3bda`. Its executable hash was identical across both builds and shared by Plain AR and all six comparison passes.

| Measurement | DFlash2 mean | Native mean | B | C | D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5,548-token prefill | 219.68 | 207.93 | 231.19 | 225.54 | 230.70 |
| Decode after prefill | 29.97 | 35.35 | 32.07 | 32.71 | 35.79 |
| Prose | 33.89 | 41.28 | 39.89 | 45.62 | 44.17 |
| Code | 44.89 | 45.97 | 46.85 | 47.48 | 43.76 |
| Cold Edit | 76.46 | 78.02 | 83.49 | 86.68 | 67.24 |
| Warm Edit | 102.47 | 109.98 | 127.51 | 120.45 | 119.97 |
| Sampled prose | 41.44 | 41.94 | 44.29 | 51.01 | 45.61 |
| Peak RSS, GiB | 23.47 | 23.44 | 23.44 | 23.47 | 23.45 |
| Cgroup peak, GiB | 23.61 | 23.74 | 23.68 | 23.75 | 23.71 |

## Reproduction

The [JSON receipt](V080-QWEN4-NATIVE-MTP-SAM-SWEEP-X-ELITE.json) has the source revision and binary SHA-256 for each run, model and driver hashes, service settings, all 15 measurements per process, and sampled results. The target is Qwen4-35B-A3B UD-Q4_K_S with two original GGUF shards and the R4 sidecar. Native uses the target’s own head and needs no companion drafter. DFlash2 uses the BF16 companion. All files match the [earlier Yoga comparison](V080-QWEN4-NATIVE-MTP-SAM-X-ELITE.md).

Use Snapdragon X Elite X1E-80-100, 12 Oryon cores, 32 GiB RAM, 2 GiB CMA, Linux aarch64, CPU prefill and decode. The host has swap enabled. Each test service had zero swap allowance. Leave the system page cache and other services in place.

Build the corresponding revision in a separate checkout. Set MODEL to the first shard and DRAFT to the BF16 file. Run each configuration in the recorded order with a new directory and unit name. Select one argument array per run.

```bash
cargo build --release --features flash -p server
run=$(mktemp -d)
git show b4e16c00:crates/server/src/workspace_sam.rs > "$run/wave5.rs"
unit=oxe-sweep-${run##*.}
args=(--spec-type mtp --draft 3)
# args=(--spec-type none)
# args=(--spec-type draft-dflash2 --draft-model "$DRAFT" --draft 7)
systemd-run --user --unit="$unit" -p MemoryMax=26G -p MemorySwapMax=0 \
  -p SendSIGKILL=no -p TimeoutStopSec=infinity \
  --setenv=XDG_CACHE_HOME="$run/cache" --setenv=OXE_BATCH_MAX_SEQS=1 \
  --setenv=OXE_DSPARK_SAM=1 --setenv=OXE_PREWARM=1 \
  "$PWD/target/release/oxe-server" --host 127.0.0.1 --port 19871 \
  --alias lab --fast-alias lab:fast --turbo-alias lab:turbo \
  --engine qwen4 --model "$MODEL" --ctx-size 16384 --ubatch-size 2048 \
  --no-idle-reprefill "${args[@]}"
# Wait for /health and the 40/40 layers, quota=256/256 prewarm log.
python3 tools/lab/macos/tiers.py qwen "$run/wave5.rs" "$run/tiers.json"
```

The driver sends strict, fast and turbo in order. Its report compares against Apple output and can exit nonzero after writing the rows. Check for 15 complete rows. Compare the five strict request hashes, UTF-8 content hashes, token usage and finish reasons with this Yoga Plain AR run. Only Warm Edit reuses the prompt, with 985 of 985 tokens cached. Fast and turbo rows are outside the exactness check.

For the smoke test use the driver's strict prose request with temperature 0.6, seed 42, max_tokens 48 and session header X-Oxe-Session set to strict-smoke. Use sorted compact JSON and a nonstreaming request. Record /proc/PID/status and the service cgroup memory.peak and memory.swap.peak before stopping the unit with `systemctl --user stop "$unit"`. Wait for shutdown before starting the next service.
