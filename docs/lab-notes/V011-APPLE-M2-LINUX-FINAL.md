# Apple M2 Linux · v0.11 Round 10

**Preview on Apple M2, 16 GiB, Linux aarch64.** The final build exceeded **9/30** supplied thresholds and preserved **48/48** greedy chat response hashes. **6/8** current decode workloads were monotonic at the automatic settings. A separate tuning run reached **8/8** with explicit MiniCPM5 depth pricing. The two results use distinct binaries and settings.

MiniCPM5 exceeded all three archived 4K thresholds. Nanbeige stayed below its three prefill targets after thermal waits. All nine measured Nanbeige 4K alias requests were free of major faults. The nine MiniCPM5 alias requests recorded 14,004 major faults, including 13,779 during the first strict request. Fast trailed strict on MiniCPM5 code and cold edit. Swap was **0 B**. See the [raw runs, counters and medians](V011-APPLE-M2-LINUX-FINAL.json).

## All requested comparisons

Each cell shows the supplied historical threshold → measured tok/s on the final build. Compare unrounded rates. Ordered means strict ≤ fast ≤ turbo on decode. A strict improvement requires a measured rate above the supplied threshold. The results apply to the fixtures and hardware listed here.

| Model and workload | Strict | Fast | Turbo | Ordered |
|---|---:|---:|---:|:---:|
| MiniCPM5 4K wall | 94.43 → 106.372 | 92.42 → 108.718 | 95.36 → 108.871 | — |
| MiniCPM5 prose | 24.60 → 23.730 | 27.19 → 27.833 | 31.92 → 30.470 | Yes |
| MiniCPM5 code | 39.37 → 33.299 | 41.44 → 31.713 | 43.27 → 40.814 | No |
| MiniCPM5 cold edit | 44.57 → 35.888 | 43.80 → 35.191 | 48.15 → 42.102 | No |
| MiniCPM5 warm edit | 81.80 → 81.584 | 84.07 → 84.842 | 94.37 → 94.369 | Yes |
| Nanbeige 4K wall | 49.29 → 47.099 | 49.04 → 47.604 | 49.37 → 47.632 | — |
| Nanbeige prose | 10.72 → 9.477 | 10.81 → 9.555 | 11.11 → 9.593 | Yes |
| Nanbeige code | 24.48 → 24.706 | 24.68 → 25.143 | 24.66 → 25.149 | Yes |
| Nanbeige cold edit | 25.72 → 21.540 | 24.99 → 21.544 | 26.14 → 23.511 | Yes |
| Nanbeige warm edit | 39.29 → 39.173 | 39.25 → 39.177 | 39.32 → 39.457 | Yes |

MiniCPM5-15B-A2.5B used Q4_K_M with SAM-15 for long prompts and DSpark-7 for chat. Nanbeige4.3-3B used Q6_K with DFlash2-7. MiniCPM5 turbo warm edit rounds to 94.37 at two decimals but falls just below the supplied 94.37 threshold.

### Nanbeige cold-edit fixtures

| Input | Historical comparison, strict / fast / turbo | Final strict / fast / turbo | Fresh tokens | Output limit |
|---|---:|---:|---:|---:|
| Archived Python rename | 9.25 / 12.30 / 11.77 | 8.922 / 8.958 / 9.113 | 123 | 32 |
| Current Rust rename | 25.72 / 24.99 / 26.14 | 21.540 / 21.544 / 23.511 | 69 | 96 |

The archived Python result is an additional comparison outside the 30 targets. Its full-reuse rates were 38.904 / 38.905 / 39.224 tok/s. The Rust comparison is across different versions of the prompt. The historical 73-token edit is described in the method below.

## 4K prefill

Each alias has three full, uncached 4,096-token requests with 4,352 positions available. Rates and prompt waits are medians. Pause counts, team changes and major faults are totals over the three requests. Temperature and RSS are maxima. The reported team width was eight in every run.

| Model | Alias | Wall tok/s | Compute tok/s | Median prompt wait (s) | Pauses | Team changes | Major faults | Peak °C | Peak RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | strict | 106.37 | 115.92 | 3.171 | 3 | 0 | 13,780 | 85.108 | 8.460 |
| MiniCPM5 | fast | 108.72 | 115.67 | 2.265 | 3 | 0 | 223 | 85.140 | 8.460 |
| MiniCPM5 | turbo | 108.87 | 115.60 | 2.165 | 3 | 0 | 1 | 85.128 | 8.460 |
| Nanbeige | strict | 47.10 | 49.75 | 4.529 | 3 | 0 | 0 | 90.731 | 6.043 |
| Nanbeige | fast | 47.60 | 50.31 | 4.630 | 3 | 0 | 0 | 90.820 | 6.043 |
| Nanbeige | turbo | 47.63 | 50.31 | 4.582 | 3 | 0 | 0 | 90.870 | 6.043 |

| Model | Mode | Wall tok/s, in order | Compute tok/s | Prompt waits (s) | Major faults |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | strict | 106.83 / 106.37 / 104.41 | 114.49 / 115.92 / 116.20 | 2.566 / 3.171 / 3.979 | 13779 / 1 / 0 |
| MiniCPM5 | fast | 111.06 / 108.51 / 108.72 | 117.81 / 115.44 / 115.67 | 2.114 / 2.265 / 2.265 | 223 / 0 / 0 |
| MiniCPM5 | turbo | 109.92 / 108.65 / 108.87 | 116.70 / 115.60 / 115.19 | 2.165 / 2.266 / 2.063 | 1 / 0 / 0 |
| Nanbeige | strict | 47.07 / 47.64 / 47.10 | 49.65 / 50.23 / 49.75 | 4.529 / 4.430 / 4.633 | 0 / 0 / 0 |
| Nanbeige | fast | 47.08 / 47.77 / 47.60 | 49.73 / 50.43 / 50.31 | 4.630 / 4.531 / 4.632 | 0 / 0 / 0 |
| Nanbeige | turbo | 47.63 / 47.81 / 47.08 | 50.31 / 50.80 / 49.63 | 4.582 / 5.038 / 4.479 | 0 / 0 / 0 |

### Inventory check

Independent plain and strict chat requests returned the requested compass on each model. Each strict line is a single observation. The prompt includes the model-specific chat template.

| Model | Input | Output | Wall tok/s | Compute tok/s | Prompt wait (s) | Major faults |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 4,082 | 2 | 98.92 | 112.65 | 5.032 | 5,424 |
| Nanbeige | 4,106 | 2 | 44.54 | 49.85 | 9.817 | 20 |

## Strict parity and memory

| Model | Fixture | Responses matched | Archived output IDs matched |
|---|---|---:|---:|
| MiniCPM5 | Current chat | 24/24 | — |
| MiniCPM5 | Archived 4K | 3/3 | 6/6 |
| MiniCPM5 | Inventory | 1/1 | — |
| Nanbeige | Current chat | 24/24 | — |
| Nanbeige | Archived decode | 12/12 | 384/384 |
| Nanbeige | Archived 4K | 3/3 | 6/6 |
| Nanbeige | Inventory | 1/1 | — |

The 68/68 measured strict responses above exclude primes and conditioning. Their separate match counts appear in the JSON. Fast and turbo can produce different answers. For example, both relaxed MiniCPM5 aliases changed the second token of the archived 4K completion. No relaxed result is counted toward strict parity.

| Model | Workload | Timed requests | Major faults | Fault-free | Max RSS GiB | Peak °C |
|---|---|---:|---:|---:|---:|---:|
| MiniCPM5 | 4K | 10 | 34,378 | 5 | 8.460 | 85.266 |
| MiniCPM5 | Chat decode | 76 | 34,010 | 32 | 8.754 | 78.557 |
| MiniCPM5 | Inventory | 2 | 44,694 | 0 | 8.598 | 84.823 |
| Nanbeige | 4K | 10 | 0 | 10 | 6.043 | 90.870 |
| Nanbeige | Chat decode | 76 | 0 | 76 | 4.923 | 82.702 |
| Nanbeige | Archived decode | 40 | 3 | 38 | 5.000 | 84.312 |
| Nanbeige | Inventory | 2 | 20 | 1 | 5.680 | 90.132 |

The fault table includes the independent plain controls. Primes and conditioning are excluded. Each process high-water RSS includes any earlier warmup in that process.

The one-second monitor collected 9,910 snapshots between 2026-12-25T07:33:43Z and 2026-12-25T10:18:59Z. All showed 0 KiB total swap and 0 KiB cached swap. The minimum available memory was 6.11 GiB. Every response also includes before and after snapshots. The early diagnostic screens predate continuous sampling.

| Counter | Start | Finish | Change |
|---|---:|---:|---:|
| Swap in, pages | 2,431,773 | 2,431,773 | 0 |
| Swap out, pages | 3,302,843 | 3,302,843 | 0 |
| OOM kills | 10 | 10 | 0 |

Server process swap was **0 B** at every recorded request boundary. Historical counters were already nonzero. The fallback guard remained on across 1,376 recorded responses including controls, primes and warmups. There were zero instrumented fallback failures. The guard covers instrumented transitions. Shadow probes were off. Kernel tests below check specific native dispatch paths independently.

## Decode tuning

All columns are strict / fast / turbo tok/s. Each short case ran six times per alias. Within each mode, pool the output counts and prediction times of consecutive pairs and take the median of the three resulting rates. Ordering uses those unrounded medians, with no tolerance band. Every row retains the original run order, including requests with paging stalls.

| Build and settings | Model | Prose | Code | Cold edit | Warm edit | Ordered |
|---|---|---:|---:|---:|---:|:---:|
| First | MiniCPM5 | 26.124 / 26.610 / 28.295 | 40.778 / 38.047 / 41.691 | 29.175 / 37.706 / 40.621 | 80.856 / 85.518 / 94.247 | 3/4 |
| First | Nanbeige | 9.317 / 9.473 / 9.515 | 24.722 / 24.714 / 24.996 | 15.215 / 20.963 / 24.212 | 39.210 / 39.212 / 39.462 | 3/4 |
| Tuning | MiniCPM5 | 25.858 / 25.045 / 30.641 | 40.288 / 44.407 / 39.057 | 35.846 / 35.610 / 44.727 | 81.600 / 85.518 / 72.091 | 0/4 |
| Tuning | Nanbeige | 9.496 / 9.503 / 9.515 | 24.699 / 25.160 / 25.169 | 20.071 / 21.538 / 24.246 | 39.195 / 39.206 / 39.470 | 4/4 |
| Tuning, 512 positions | MiniCPM5 | 26.442 / 26.683 / 32.968 | 42.596 / 37.118 / 41.474 | 33.261 / 34.104 / 40.588 | 79.068 / 81.368 / 91.005 | 3/4 |
| Tuning, explicit depth pricing | MiniCPM5 | 24.250 / 27.382 / 28.061 | 30.920 / 34.626 / 42.112 | 39.247 / 41.418 / 45.156 | 74.898 / 85.022 / 94.234 | 4/4 |
| Final | MiniCPM5 | 23.730 / 27.833 / 30.470 | 33.299 / 31.713 / 40.814 | 35.888 / 35.191 / 42.102 | 81.584 / 84.842 / 94.369 | 2/4 |
| Final | Nanbeige | 9.477 / 9.555 / 9.593 | 24.706 / 25.143 / 25.149 | 21.540 / 21.544 / 23.511 | 39.173 / 39.177 / 39.457 | 4/4 |
| Final, explicit depth pricing | MiniCPM5 | 26.002 / 27.133 / 30.194 | 37.584 / 39.206 / 43.641 | 44.595 / 42.270 / 44.647 | 74.998 / 84.975 / 94.352 | 3/4 |

The 8/8 comparison uses the tuning build's Nanbeige row and its explicit MiniCPM5 pricing row at 4,352 positions. Both used the identical six-observation schedule, with 24/24 strict hashes per model. Pricing every strict MiniCPM5 request cost throughput on code and warm edits. The final build uses pricing for short requests without full prompt reuse. Strict requests with full prompt hits keep the ordinary replay path. The same explicit pricing comparison on the final binary reached 7/8 with 48/48 strict matches. The primary table reports all defaults together. No individual cell is substituted from a faster trial.

On Nanbeige the first build verified 25 proposals and accepted 23 on each fast code request. The tuning build limited short proposals at control rows and accepted 23 of 23 on fast code. Short strict edits can probe bounded SAM continuations. Target verification is unchanged.

## Physical controls

The screening binary used the base revision with timing instrumentation. These are single observations. All rows below used 4,352 positions, eight workers and the archived 4K prompt. Automatic grouping can combine two aligned microbatches. One 1,024-row MiniCPM5 batch per pass reduces expert scratch and keeps the same server pacing boundaries. The first requested SAM control actually launched with depth zero. The receipt labels it as plain. The harness now verifies driver and depth at startup.

| Model | Drafter | Microbatch | Group | Controller | Wall tok/s | Compute tok/s | Prompt wait (s) | Major faults |
|---|---|---:|---|---|---:|---:|---:|---:|
| MiniCPM5 | none | 1024 | auto | Reactive | 93.36 | 93.36 | 0.000 | 227,989 |
| MiniCPM5 | DSpark-7 | 1024 | auto | Reactive | 83.20 | 86.84 | 2.063 | 314,532 |
| MiniCPM5 | SAM-15 | 256 | auto | Reactive | 90.47 | 110.65 | 8.254 | 8,191 |
| MiniCPM5 | SAM-15 | 512 | auto | Reactive | 92.52 | 111.40 | 7.502 | 13,580 |
| MiniCPM5 | SAM-15 | 1024 | auto | Reactive | 99.45 | 106.05 | 2.567 | 50,661 |
| MiniCPM5 | SAM-15 | 1024 | 1 | Reactive | 111.63 | 118.29 | 2.065 | 26 |
| Nanbeige | DFlash2-7 | 512 | auto | Reactive | 45.45 | 49.88 | 8.002 | 0 |
| Nanbeige | DFlash2-7 | 1024 | auto | Reactive | 48.28 | 49.78 | 2.566 | 0 |
| Nanbeige | DFlash2-7 | 1024 | auto | PI | 44.40 | 44.40 | 0.000 | 0 |

### 1,024-token screen

The input is the first 1,024 token IDs of the archived prompt. The release default was 256. The eight-worker order was 4, 5, 6, 7, 0, 1, 2, 3. Shorter teams omit the last efficiency cores. The PI and reactive controls both used 78 °C. This screen varies one or more settings per row and does not form a complete factorial design. Only the full 4K rows qualify for comparison.

| Model | Workers | Context | Microbatch | Pacing | Wall tok/s | Compute tok/s | Prompt wait (s) | Major faults | Start °C |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| Nanbeige | 4 | 4,352 | 128 | PI | 44.59 | 46.46 | 0.924 | 0 | 54.788 |
| Nanbeige | 4 | 4,352 | 128 | Reactive | 40.59 | 45.59 | 2.770 | 0 | 54.961 |
| Nanbeige | 4 | 4,352 | 512 | PI | 47.74 | 47.74 | 0.000 | 0 | 54.795 |
| Nanbeige | 6 | 4,352 | 128 | PI | 52.92 | 57.04 | 1.395 | 0 | 54.982 |
| Nanbeige | 6 | 4,352 | 128 | Reactive | 48.63 | 56.78 | 3.021 | 0 | 54.819 |
| Nanbeige | 6 | 4,352 | 512 | Reactive | 57.61 | 57.61 | 0.000 | 0 | 54.837 |
| Nanbeige | 8 | 4,352 | 1024 | PI | 65.49 | 65.49 | 0.000 | 0 | 54.919 |
| Nanbeige | 8 | 4,352 | 1024 | Reactive | 65.32 | 65.32 | 0.000 | 0 | 54.837 |
| Nanbeige | 8 | 4,352 | 128 | PI | 57.68 | 57.68 | 0.000 | 0 | 54.951 |
| Nanbeige | 8 | 4,352 | 128 | Reactive | 50.38 | 60.40 | 3.372 | 0 | 54.846 |
| Nanbeige | 8 | 4,352 | 256 | PI | 64.06 | 64.06 | 0.000 | 0 | 54.527 |
| Nanbeige | 8 | 4,352 | 512 | Reactive | 70.47 | 70.47 | 0.000 | 0 | 54.617 |
| Nanbeige | 8 | 4,352 | 64 | PI | 47.55 | 52.28 | 1.948 | 0 | 54.892 |
| Nanbeige | 8 | 16,384 | default | PI | 63.71 | 63.71 | 0.000 | 0 | 54.772 |
| MiniCPM5 | 8 | 4,352 | 512 | Reactive | 156.78 | 156.78 | 0.000 | 973 | 54.702 |
| MiniCPM5 | 8 | 4,352 | 256 | Reactive | 165.18 | 165.18 | 0.000 | 107 | 54.916 |
| MiniCPM5 | 8 | 4,352 | 128 | Reactive | 116.66 | 143.91 | 1.662 | 192 | 54.587 |
| MiniCPM5 | 8 | 4,352 | 64 | Reactive | 113.77 | 134.89 | 1.409 | 24 | 54.935 |
| MiniCPM5 | 8 | 4,352 | 1024 | Reactive | 144.09 | 144.09 | 0.000 | 12,022 | 54.969 |
| MiniCPM5 | 4 | 4,352 | 256 | Reactive | 115.38 | 115.38 | 0.000 | 19 | 54.910 |
| MiniCPM5 | 4 | 4,352 | 256 | PI | 97.11 | 97.11 | 0.000 | 17,340 | 54.992 |
| MiniCPM5 | 6 | 4,352 | 256 | Reactive | 137.56 | 137.56 | 0.000 | 1,328 | 54.861 |
| MiniCPM5 | 6 | 4,352 | 256 | PI | 105.44 | 105.44 | 0.000 | 21,834 | 54.813 |
| MiniCPM5 | 8 | 4,352 | 256 | PI | 156.85 | 156.85 | 0.000 | 1,254 | 54.940 |
| MiniCPM5 | 8 | 16,384 | default | Reactive | 152.84 | 152.84 | 0.000 | 4,477 | 54.880 |

## Method

The server used Linux aarch64 on Apple M2 with 16 GiB, a single sequence, file-backed target weights and native CPU kernels. The fallback guard was active for every arm. No GPU path was selected. Every timed prompt ran in strict mode, including the fast and turbo aliases. The default reactive thermal controller stayed active at 78 °C. The threshold triggers feedback between submissions. Temperatures can rise above it during a submission. The separate PI comparison used 78 °C.

* The primary 4K fixture replays the [archived completion inputs](V091-APPLE-M2-LINUX-FINAL.json) used for [v0.9.9](V099-APPLE-M2-LINUX-FINAL.md). It submits token IDs 1024 through 5119 inclusive, requires all 4,096 tokens to be fresh and generates two tokens. Each run starts at or below 55 °C. The [Round 9](V011-ROUND9-APPLE-M2-FINAL.md) inventory is a separate chat workload with a different token count.
* Wall throughput divides fresh tokens by the entire server prompt time. Compute throughput subtracts only measured prompt pacing time. It includes page faults, scheduling, attention and work performed on reduced teams. It does not measure a kernel in isolation. HTTP time is retained separately. Only the wall rate counts against a prefill target.
* The current four chat requests use the Round 9 slippery ice, Rust doubling and Rust rename prompts. The edit changes `inc` to `add_one`. Generation is greedy with thinking off and a limit of 96 output tokens. Only the repeated edit enables prompt caching. A warm hit must have zero fresh prompt tokens. Decode rates divide actual output tokens by server prediction time. The output length and content can differ on relaxed aliases.
* The archived edit changes `total` to `result` in Python and generates 32 tokens. The supplied Nanbeige cold-edit thresholds trace to a [different Rust run](V011-WAVE5-M2-LINUX-EXTREME-TURBO-MEGA-1.md) with 73 cached tokens on repeat, a 1,024-position context and a 32-token cap. Neither current fixture exactly reconstructs that observation. The v0.9.9 Python cold-edit medians were 9.25, 12.30 and 11.77 tok/s. For MiniCPM5 strict prose the requested 24.60 is lower than the 25.03 reported in Round 9 preview E.
* Plain controls run in independent processes with speculation disabled. The SHA-256 input is the UTF-8 response content. Archived completions also require identical output token IDs. Chat results compare content and generated length. These checks cover greedy decoding on the same CPU backend. They establish neither sampling quality nor identical relaxed outputs.
* Each process warms its file cache and primes with a short strict request. A separate workload pass where indicated conditions weights before measurement. These rows remain in the JSON. Each resident arm gets a separate workspace session. Measurements retain the complete timed sequence, including all stalls. Fresh prompt counts and whole-request process major fault deltas come from server timings and field 12 of the process stat record. Fault counts include decoding, so they cannot locate a fault in a particular prompt chunk.

## Reproduction and checks

| Stage | Revision | Server SHA-256 |
|---|---|---|
| First | [b91ed372](https://github.com/oxstack/oxe/commit/b91ed372038cd0a020c986d5e957d72973ad26dc) | `10e6d86145f8a43114a775546a01119cca337260655f88444815dc0e97757be7` |
| Tuning | [bfe87024](https://github.com/oxstack/oxe/commit/bfe8702459423a277a67b935f581d3c34ba8d14a) | `b237b7f5d3fa0ba2459908fb415cdf519d7f0dd93f9ed95f358c3e789628a5e3` |
| Final | [81ef1523](https://github.com/oxstack/oxe/commit/81ef152304dcd88a22b41652036ceacdb9ef87fa) | `0b0c44c012af61a245e6cc38fc9df8c3ebe2452474ceb4dc0195157f53124aea` |

Build with Rust 1.100.1. Set `target` and `draft` to local model paths and `model` to `mini` or `nano`. Place the MiniCPM5 companion beside the target for automatic pressure selection. The lab harness sets the fallback guard, file backing, one sequence and automatic thermal protection. The final Nanbeige 4K run uses the server's file warmup without a second harness sweep. The CPU topology, microbatch and pricing come from server defaults. The first build conditioned the plain and strict arms. Subsequent short trials also warmed each relaxed mode in a separate workspace before timing.

```sh
CARGO_BUILD_JOBS=6 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_DEBUG=0 \
RUSTFLAGS="-C target-cpu=apple-m1" cargo build --release --locked -p server --bin oxe-server

bench=tools/lab/m2/isolated_modes.py
python3 -I "$bench" "$model" "$target" "$draft" --auto-pools --resident --short --condition \
  --arms plain strict fast turbo turbo fast strict fast turbo strict strict turbo fast turbo strict fast fast strict turbo
if [ "$model" = mini ]; then set -- --sam; else set -- --no-warm; fi
python3 -I "$bench" "$model" "$target" "$draft" --auto-pools --resident --archive --long --condition "$@" \
  --arms plain strict fast turbo fast turbo strict turbo strict fast
if [ "$model" = mini ]; then set -- --sam; else set --; fi
python3 -I "$bench" "$model" "$target" "$draft" --auto-pools --long "$@" --arms plain strict
if [ "$model" = nano ]; then
  python3 -I "$bench" nano "$target" "$draft" --auto-pools --resident --archive --short \
    --arms plain strict fast turbo fast turbo strict turbo strict fast
fi
```

For the screen use `--archive --long --rows 1024`, an explicit `--prefill-e` of 0, 2 or 4, and the microbatch indicated in the table. Use `--context 16384` without a batch override for the release-default control. The PI runs set `OXE_THERMAL_PI_TARGET_C=78`. The single-group test used `OXE_PF_GROUP=1`. The explicit pricing trial set `OXE_EV_DEPTH=1` for MiniCPM5.

Formatting, workspace Clippy with warnings denied and the CLI environment scrubbing test passed. The environment documentation tests, server startup and targeted tests, scheduler tests, and weight fault-in tests passed. With `OXE_FORBID_FALLBACK=1`, the generated one-layer Q6_K test matched all 192 finite logit values bit for bit with four, six and eight workers. Eight Q4_K, Q6_K and native MiniCPM5 checks passed on CPU 0 and again on CPU 4. These checks exercise specific paths on both core types. They do not prove that every instruction in a live workload used assembly. The tracked-tree scan found no secrets or SDK material.
