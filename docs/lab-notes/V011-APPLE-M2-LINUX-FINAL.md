# Apple M2 Linux · v0.11 Frontier 3

**Preview on Apple M2, 16 GiB, Linux aarch64.** [Measured code](https://github.com/oxstack/oxe/commit/a60694263026d5eaec571054892549a5965d0421) based on [main after #780](https://github.com/oxstack/oxe/commit/3216b5358b51b7c817a48900a5d45114db4cf5eb). The [receipt](V011-APPLE-M2-LINUX-FINAL.json) includes raw timings, hashes, token IDs, memory counters, power sample counts and means, and pilot results. The [Round 10 report](https://github.com/oxstack/oxe/blob/3216b5358b51b7c817a48900a5d45114db4cf5eb/docs/lab-notes/V011-APPLE-M2-LINUX-FINAL.md) and [original data](https://github.com/oxstack/oxe/blob/3216b5358b51b7c817a48900a5d45114db4cf5eb/docs/lab-notes/V011-APPLE-M2-LINUX-FINAL.json) remain pinned.

**Nanbeige 4K reached 52.032 / 51.901 / 52.256 wall tok/s** with automatic thermal protection. MiniCPM5 measured **107.846 / 109.305 / 109.055**. The first run ordered 7/8 decode rows, the repeat 5/8 and the combined data 6/8. Strict greedy responses matched plain in 68/68 comparisons. All 164 timed 4K, chat and inventory requests in the first matrix completed without major faults. The separate archived Nanbeige decode series incurred 2 before conditioning and 0 on the conditioned repeat. Swap stayed at 0 B.

## Comparison with #779 and the requested marks

Every triplet is strict / fast / turbo in tok/s. Ordered means strict ≤ fast ≤ turbo on decode. Use the unrounded values in the receipt for comparisons. The 4K values include all thermal pauses. The requested 108+, 25+ and 39.5+ goals use 108, 25 and 39.5 as cutoffs. The table separates these goals from the #779 observations. 27/30 rates exceeded #779 and 20/30 exceeded the supplied marks.

| Model and workload | #779 | Mark | Frontier 3 | Above mark | Ordered |
|---|---:|---:|---:|---:|:---:|
| MiniCPM5 4K wall | 106.372 / 108.718 / 108.871 | 108.00 / 108.00 / 108.00 | 107.846 / 109.305 / 109.055 | 2/3 | — |
| MiniCPM5 prose | 23.730 / 27.833 / 30.470 | 24.60 / 27.19 / 31.92 | 27.053 / 28.231 / 30.460 | 2/3 | Yes |
| MiniCPM5 code | 33.299 / 31.713 / 40.814 | 39.37 / 41.44 / 43.27 | 36.601 / 39.697 / 43.747 | 1/3 | Yes |
| MiniCPM5 cold edit | 35.888 / 35.191 / 42.102 | 44.57 / 43.80 / 48.15 | 46.783 / 49.330 / 52.676 | 3/3 | Yes |
| MiniCPM5 warm edit | 81.584 / 84.842 / 94.369 | 81.80 / 84.07 / 94.37 | 84.876 / 89.031 / 97.888 | 3/3 | Yes |
| Nanbeige 4K wall | 47.099 / 47.604 / 47.632 | 49.29 / 49.04 / 49.37 | 52.032 / 51.901 / 52.256 | 3/3 | — |
| Nanbeige prose | 9.477 / 9.555 / 9.593 | 10.72 / 10.81 / 11.11 | 9.704 / 9.749 / 9.824 | 0/3 | Yes |
| Nanbeige code | 24.706 / 25.143 / 25.149 | 25.00 / 25.00 / 25.00 | 24.648 / 26.183 / 26.368 | 2/3 | Yes |
| Nanbeige cold edit | 21.540 / 21.544 / 23.511 | 25.72 / 24.99 / 26.14 | 25.242 / 26.987 / 28.277 | 2/3 | Yes |
| Nanbeige warm edit | 39.173 / 39.177 / 39.457 | 39.50 / 39.50 / 39.50 | 45.146 / 38.222 / 45.513 | 2/3 | No |

The current Rust cold edit uses a fresh prompt. The earlier [Nanbeige edit](V011-WAVE5-M2-LINUX-EXTREME-TURBO-MEGA-1.md) used a 1,024-position context, a 32-token limit and a different prompt. Its rates serve as targets. The separate Python edit in the archived completion series also differs from the current chat task. Warm edits reuse the prompt and workspace.

## Decode repeatability

The first matrix had two slow fast warm edits on Nanbeige. Those requests took 815 and 839 ms with 25 of 25 draft tokens accepted, zero major faults, no storage reads and no thermal pause. The other four took about 598 ms. The cause of the extra time is unresolved. We repeated all eight chat workloads on the same binary. Both series keep every measured request. Each column uses the median of consecutive pooled pairs, with three pairs per run and six for the combined estimate. MiniCPM5 cleared all twelve decode marks on the repeat. On the combined estimates, Nanbeige turbo trailed fast by 0.011 tok/s on code and fast trailed strict by 0.652 tok/s on cold edit. The table above uses the first run, matching #779's sample count.

| Workload | First | Repeat | Combined | Combined ordered |
|---|---:|---:|---:|:---:|
| MiniCPM5 prose | 27.053 / 28.231 / 30.460 | 26.982 / 28.347 / 33.052 | 27.018 / 28.340 / 32.409 | Yes |
| MiniCPM5 code | 36.601 / 39.697 / 43.747 | 39.954 / 41.715 / 43.691 | 39.693 / 40.706 / 43.709 | Yes |
| MiniCPM5 cold | 46.783 / 49.330 / 52.676 | 46.892 / 49.356 / 52.697 | 46.865 / 49.343 / 52.684 | Yes |
| MiniCPM5 warm | 84.876 / 89.031 / 97.888 | 85.054 / 89.092 / 97.983 | 84.992 / 89.077 / 97.935 | Yes |
| Nanbeige prose | 9.704 / 9.749 / 9.824 | 9.723 / 9.740 / 9.629 | 9.713 / 9.745 / 9.787 | Yes |
| Nanbeige code | 24.648 / 26.183 / 26.368 | 24.670 / 26.851 / 26.845 | 24.663 / 26.849 / 26.838 | No |
| Nanbeige cold | 25.242 / 26.987 / 28.277 | 28.322 / 28.323 / 28.287 | 28.305 / 27.654 / 28.282 | No |
| Nanbeige warm | 45.146 / 38.222 / 45.513 | 31.481 / 45.159 / 45.534 | 41.163 / 45.157 / 45.524 | Yes |

## Full prompt, cooling and power

Each cell reports the median of three uncached 4,096-token prompts. Wall is the prompt rate returned by the server. HTTP divides 4,096 by the whole request duration including the two generated tokens. Compute removes recorded pacing waits. Pauses are totals over the three requests. Peak is the maximum sampled thermal zone reading. P and E show mean cluster frequencies per request, then the median across requests. System joules estimate average system power times HTTP duration using quarter-second samples. They include other system activity and exclude prelaunch cooling.

| Model | Mode | Wall | HTTP | Compute | Wait s | Pauses | Peak °C | P / E GHz | System J |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | strict | 107.846 | 107.709 | 114.945 | 2.317 | 3 | 85.0 | 3.28 / 2.41 | 733 |
| MiniCPM5 | fast | 109.305 | 109.193 | 116.776 | 2.065 | 3 | 84.9 | 3.28 / 2.41 | 725 |
| MiniCPM5 | turbo | 109.055 | 108.951 | 116.045 | 2.115 | 3 | 85.0 | 3.26 / 2.41 | 724 |
| Nanbeige | strict | 52.032 | 51.892 | 55.586 | 5.034 | 3 | 94.7 | 2.92 / 2.42 | 1661 |
| Nanbeige | fast | 51.901 | 51.796 | 55.398 | 4.982 | 3 | 94.7 | 2.92 / 2.42 | 1667 |
| Nanbeige | turbo | 52.256 | 52.134 | 55.804 | 5.034 | 3 | 94.6 | 2.92 / 2.42 | 1654 |

## Memory and exactness

Every row includes every measured alias request. Controls run plain in a separate server. Preparation counts all primes and labelled conditioning responses, including those for plain. Faults are process major-fault counter deltas for whole HTTP requests. Model loading and idle time fall outside those intervals. Read MiB is the sum of timed server storage-read deltas across all files. Residency is the minimum fraction of the complete repacked file present in the file cache immediately before or after a timed alias request, sampled with `fincore`. These samples cannot guarantee uninterrupted residency between boundaries. Peak RSS includes the server's prior high-water mark.

| Series | Timed | Strict matches | Timed faults | Plain faults | Prep faults | Min resident | Read MiB | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mini-short | 72 | 24 | 0 | 0 | 36 | 100.0000% | 0.00 | 9.57 |
| mini-4k | 9 | 3 | 0 | 0 | 0 | 100.0000% | 0.00 | 9.56 |
| mini-inventory | 1 | 1 | 0 | 0 | 0 | 100.0000% | 0.00 | 9.49 |
| nano-short | 72 | 24 | 0 | 0 | 8 | 100.0000% | 0.00 | 4.92 |
| nano-4k | 9 | 3 | 0 | 0 | 0 | 100.0000% | 0.00 | 6.15 |
| nano-inventory | 1 | 1 | 0 | 0 | 0 | 100.0000% | 0.00 | 5.87 |
| nano-archive | 36 | 12 | 2 | 0 | 0 | 100.0000% | 0.25 | 5.00 |
| repeat-mini-short | 72 | 24 | 0 | 0 | 92 | 100.0000% | 0.00 | 9.54 |
| repeat-nano-short | 72 | 24 | 0 | 0 | 0 | 100.0000% | 0.00 | 4.92 |
| repeat-nano-archive | 36 | 12 | 0 | 0 | 0 | 100.0000% | 0.00 | 5.00 |

The first archived Nanbeige decode run used only a prime before measurement. Its first strict prose and cold edit each incurred one major fault with 128 KiB of reads. The sampled weight-file boundaries still showed full residency. The repeated archived series conditioned each alias and recorded no major faults. The results do not establish zero faults at process startup.

The #779 MiniCPM5 archived prefill aliases recorded 14,004 major faults. This build recorded 0 in that series. Across all series there were 0 plain-control faults and 136 preparation faults. The system had no configured swap. Once-per-second sampling recorded 10,221 observations and a minimum available memory of 6.98 GiB. Swap-in, swap-out and OOM kill counters stayed unchanged. For qualification, the test setup temporarily moved 1,294.6 MiB of inactive compiler and test artifacts from memory-backed storage to disk and restored them afterward. This improved memory headroom. Results depend on other resident workloads.

Each strict chat response was compared by SHA-256 of its UTF-8 content against the corresponding plain response. Archived requests additionally compare every returned token ID. The first 68 checks cover 48 chat decode responses, six archived 4K prompts, two inventory prompts and twelve archived Nanbeige decode responses. The repeat added 48 chat and 12 archived checks, all matching. Inventory required the answer “compass”. Relaxed modes retain their quality trade-offs. The exactness count covers strict greedy generation only.

## Nanbeige profiling and rejected variants

The same archived prompt ran once per diagnostic build. The worker columns sum seconds across all eight threads. Attention is part of work. Phase timers include a small instrumentation cost. The main control used the server sweep alone. The intermediate builds also used a file-cache sweep in the harness. These single observations show where the time went.

| Build | Wall | Compute | Wait s | Worker work s | Barrier s | Attention s | System J |
|---|---:|---:|---:|---:|---:|---:|---:|
| Instrumented main | 48.04 | 49.96 | 3.27 | 636.60 | 10.07 | 245.56 | 1732 |
| Scale reuse and fused softmax | 52.57 | 54.69 | 3.02 | 580.81 | 9.29 | 203.56 | 1641 |
| Plus weighted work claims | 52.75 | 55.72 | 4.13 | 574.62 | 3.36 | 203.91 | 1654 |

Nanbeige exceeded 50 wall tok/s on all nine timed prompts, with one pacing pause on each. Compute throughput rose from the 49.75–50.31 tok/s range in #779 to 55.40–55.80 tok/s across the mode medians. The faster computation absorbed the roughly five-second wait. The single-run system energy estimates cannot isolate the effect of the scheduler.

For short decode, phase timers on the instrumented base covered one sequence of prime, prose, code, cold edit and warm edit per alias. Across the three aliases, Nanbeige spent 20.98 worker-seconds on dense gate and up projections, 10.66 on dense down projection and 4.18 waiting. MiniCPM5 spent 18.23 worker-seconds in the expert gate and up phase and 6.99 waiting. These are aggregate times for the instrumented verification phases. The receipt gives the phase breakdown.

The dense Q6_K tile prepares sign-extended scale pairs once per decoded weight block for batches of at least 256 rows. The leaf loads these pairs across the activation octets. This adds at most 8 KiB to the worker's shared dense Q6_K scratch. The dot products and FP32 fold retain their original order. The contiguous PV path fuses score scaling with maximum search, keeps the existing exponent and ordered sum, and converts normalized probabilities directly to FP16.

For tiled CPU projections on a recognized mixed team, a shared counter allocates unique row ranges. P workers claim 64, 32 or 16 rows and E workers claim 32, 16 or 8 as the queue drains. Slow workers can still finish last. The measured aggregate wait fell, with a smaller gain in elapsed time. Eight-worker speculative verification lost throughput on short code, so decode keeps four P workers.

The 512 KiB slab belongs to the more-than-16-lane verifier. The 4K prompt uses the dense tile driver. A synthetic Q6_K run at K = 10,752, 768 output rows and 32 lanes measured 117.7 → 124.7 GMAC/s on a P worker and 40.3 → 41.9 on an E worker when each 16-lane group completed all rows before the next group. Simulating 256 KiB slabs gave 108.5 and 37.6. Results varied at narrower widths. The M2 route uses this loop order for 17–32 lanes and 64–768 rows at that K. No new large stack buffer is needed. The separate experimental dense assembler belongs to the excluded qwen4exp backend.

Short DFlash2 requests can now verify a four-row workspace probe, an eight-row neural block and up to twelve rows for a live suffix. The strict neural probe keeps its six-row limit until the first copy. Full prompt hits keep the workspace replay path. The 16K and 32K Q2_K draft vocabulary trials lost code throughput. Neither setting ships. A three-proposal first probe cut code rates to 19–21 tok/s. More aggressive reductions after early misses lost prose or cold edit throughput.

## MiniCPM5

The server checks available memory and cgroup headroom after the draft loads. For MiniCPM5 file mappings with at most 4,608 context positions and microbatches up to 1,024, the sweep reserves the full estimated context plus 640 MiB for prompt scratch and other growth. The sweep skips the file if the whole mapping does not fit. Anonymous and locked allocations retain their previous limits. No page is pinned. The pilot without a prior target-cache sweep recorded 330 faults on its first conditioning prompt, then zero on both timed prompts while some cold pages were still absent. The final run also preloaded the reclaimable file cache as described below.

In short DSpark pilots, disabling the 14-expert replay reduced fast warm throughput from 89.1 to 84.9 tok/s. Extending fully accepted relaxed blocks to five proposals hurt fast code and cold edits. A fresh fast path with 16 experts and relaxed witness pruning also trailed strict on those tasks. The merged witness implementation stays unchanged. The first short qualification on this branch reached 40.77 tok/s on fast code and 43.34 on turbo cold edit. Testing 13 and 15 experts on fresh fast requests showed no consistent advantage across workloads. The 14-expert router remains in place. A productive fast block with at least three accepted proposals and no rejections now uses at most three proposals on the next step, fitting the anchor and continuation into four rows. A miss returns control to the cost curve. Turbo stays on the measured cost curve. Both modes can explore a full block after a neural step. After a copy the probe is limited to five proposals.

## Reproduction

Use Rust 1.100.1 with `RUSTFLAGS="-C target-cpu=apple-m1"`, release LTO off, 16 release codegen units and debug info off. Build `cargo build --release --locked -p server --bin oxe-server`. The system has 16 GiB of memory and no swap. The CPU engine uses file-backed weights, one sequence, `OXE_FORBID_FALLBACK=1`, `OXE_THERMAL_PACE=auto` and `OXE_FORGE_DISPATCH=off`. No thermal thresholds changed. Prompts start after cooling to at most 55 °C for 4K and 68.5 °C for other requests. These waits precede HTTP timing.

Use MiniCPM5-15B-A2.5B Q4_K_M with its DSpark companion, or Nanbeige4.3-3B Q6_K with DFlash2. Place the MiniCPM5 companion beside the target so automatic selection can find it. Short requests use explicitly selected seven-token drafters. Long MiniCPM5 runs check automatic SAM-15. Plain runs pass `--spec-type none`. The engine chooses the pools, microbatch, replay, router and proposal pricing. Context is 4,352 positions. No per-alias overrides are used.

Before each model's series, release idle build artifacts and the unused model's file-cache pages. Read the existing verified repacked weight file sequentially into the reclaimable file cache twice for MiniCPM5 or once for Nanbeige, then read the server executable. This is a warm-file benchmark. The harness then streams the active draft when applicable and each mapped weight cache once per server. The server's own warmup remains enabled. The receipt records `server_warm_bytes` for every run.

Set `model` to `mini` or `nano`. Supply the two local GGUF paths as `target` and `draft`. Run each model's commands in this order from the repository root.

```bash
bench=(python3 -I tools/lab/m2/isolated_modes.py "$model" "$target" "$draft" --auto-pools --residency --sensors)
arms=(plain strict fast turbo fast turbo strict turbo strict fast)
sam=()
"${bench[@]}" --short --condition --resident --arms plain strict fast turbo turbo fast strict fast turbo strict strict turbo fast turbo strict fast fast strict turbo
if [[ "$model" == nano ]]; then
  "${bench[@]}" --archive --short --resident --arms "${arms[@]}"
else
  sam=(--sam)
fi
"${bench[@]}" --long --archive --condition --resident "${sam[@]}" --arms "${arms[@]}"
"${bench[@]}" --long --condition "${sam[@]}" --arms plain strict
```

To reproduce the second run, execute Nanbeige short, Nanbeige archived short with `--condition` added, and MiniCPM5 short, in that order. Repeat the cache preparation on switching models. Each alias gets its own workspace session. The current chat fixtures ask about ice, generate a Rust function and rename a Rust function twice. Short rates pool tokens and milliseconds across successive pairs of observations for each alias and use the median of the three pooled rates. The [archived completion inputs](V091-APPLE-M2-LINUX-FINAL.json) use IDs 1,024 through 5,119 inclusive for prefill and request two output tokens. Archived Nanbeige 32-token completion medians were 9.781 / 9.991 / 9.472 on prose, 18.946 / 19.094 / 21.143 on code, 9.084 / 9.233 / 9.266 on cold edit and 44.881 / 44.946 / 45.364 on warm edit.

## Verification

Rust formatting, workspace Clippy with warnings denied and qwen4exp excluded, CLI environment scrubbing, environment documentation, server startup, thermal, scheduler and model tests passed. The generated single-layer model compared all finite logits on four, six and eight workers. The guarded CPU checks covered the masked softmax, Q6_K tiles and lane panels, Q4_K and MiniCPM5 on CPUs 0 and 4. The harness checked the speculative and scalar fallback counters and the shadow fallback count after requests. These checks cover instrumented paths. Shadow probes were disabled.

GCC 16.1.1 and Clang 23.1.5 produced identical Linux instruction bytes for `oxe_wave11_prefill.S`, SHA-256 `49c078381a00cd3152fdc09d56d69aca9a2447d9e3788d7f603f07eb5fd4d837`. Clang also assembled Darwin arm64 Mach-O, byte-identical to the base object. The tracked-tree scanner reported zero findings.
