# V011-SILICON-M2-2 · Apple M2 Linux

Base `b0ff3d54` plus `ebcf28c9` from #733. Physical Apple M2, 16 GiB, Linux ARM64, four performance and four efficiency cores, Asahi Vulkan 1.4.363. Release build with LTO disabled, 16 codegen units and no debug info. Nanbeige4.3-3B Q6_K loops over the same 22 blocks twice and includes Q8_0 projections and a Q8_0 head. The [previous traffic estimate](V011-SILICON-M2-1.md) was 5.824 GB per step. At that traffic, 94 GB/s would yield 16.1 tokens/s. This calculation assumes every logical byte crosses DRAM once. No controller counters were collected.

All measurements used systemd scopes with `MemorySwapMax=0`, no system swap and a 200 ms SoC die poll. The tables report sampled peaks. Each rate comparison pools equal work over elapsed time per arm. One ABBA block per comparison cannot establish statistical significance.

## Width and memory layout

A used #733's 212-byte strips. B used the existing 256-byte aligned Q6_K layout with 128-bit loads and the same two-strip M=1 and full-width M=2–8 M2 dispatch. Logical GPU allocations were 4,900,491,140 and 5,405,749,124 bytes respectively. Each process prefills IDs 1024–1087, builds a sequential oracle, rewinds, warms each width and times 16 calls at M=1 or three at M>1. One submission per call. Every FP32 logit in every row matched the sequential GPU oracle bit for bit across all four processes. The 16-row SHA-256 was `cf22ac7499398d122c2c33a6d4cd21f7e0c9f71146a175bd499d6c203b8222a4`.

| M, rows/s | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| 1 | 9.315 | 7.973 | 7.967 | 9.255 | -14.16% |
| 2 | 15.535 | 15.437 | 14.797 | 15.444 | -2.45% |
| 3 | 20.503 | 21.645 | 21.371 | 20.504 | +4.89% |
| 4 | 22.345 | 24.320 | 24.247 | 22.362 | +8.63% |
| 5 | 25.616 | 26.019 | 25.985 | 25.512 | +1.71% |
| 6 | 25.868 | 27.650 | 27.545 | 25.812 | +6.80% |
| 7 | 26.455 | 28.444 | 28.268 | 26.414 | +7.27% |
| 8 | 26.484 | 28.950 | 28.780 | 26.399 | +9.16% |

| Run | Die °C start / peak / end | Peak swap B |
|---|---|---:|
| packed1 | 62.119 / 79.111 / 78.432 | 0 |
| vector1 | 62.121 / 80.375 / 79.437 | 0 |
| vector2 | 62.452 / 82.153 / 80.896 | 0 |
| packed2 | 62.532 / 83.552 / 80.973 | 0 |

The aligned path helps wide verification but costs 505 MB extra and loses on M=1. It remains opt-in. A separate screen transposed each compact block into three 64-byte planes. M=1 fell to 9.105 and M=7 to 25.755 rows/s. That variant was discarded.

## Timestamp profile

Separate M=1 step after a single warm decode. Times in ms. Each bottom-of-pipe timestamp includes intervening barriers and may serialize work. The 444-dispatch trace runs slower than uninstrumented decoding. Wall minus query span includes instrumentation and host readback.

| Stage | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| attention | 2.300 | 2.345 | 2.216 | 2.210 |
| attention_output | 13.416 | 15.648 | 15.628 | 13.525 |
| down | 25.265 | 27.854 | 27.677 | 25.076 |
| embed | 0.000 | 0.000 | 0.000 | 0.000 |
| gate_up | 41.769 | 52.870 | 52.679 | 42.232 |
| head | 9.026 | 9.009 | 8.979 | 8.974 |
| norm | 5.824 | 6.012 | 5.444 | 5.331 |
| qkv | 22.420 | 25.239 | 24.936 | 22.474 |
| rope | 1.827 | 2.003 | 1.615 | 1.575 |
| GPU span | 121.847 | 140.979 | 139.174 | 121.397 |
| Wall | 140.067 | 161.540 | 179.143 | 165.659 |

## Driver pipeline cache

The cache ABBA used the temporary three-plane build for both arms. A started with an empty application cache, B reused A1. Driver-internal and OS caches remained enabled. Each process built 17 pipelines for the first 64-token prefill. The private store contained 318,310 bytes. Validated input counts indicate data supplied to the driver. Driver reuse is opaque. Opening and packing weights dominates startup. A warm application cache saves milliseconds and does not deliver sub-second startup.

| Run | Open s | Through prefill s | Pipeline creation incl. cache I/O ms | Valid inputs |
|---|---:|---:|---:|---:|
| cold1 | 9.839782721 | 10.503023716 | 6.904508 | 0 |
| warm1 | 8.867098079 | 9.522212875 | 3.055916 | 17 |
| warm2 | 8.729257283 | 9.385401389 | 1.132931 | 17 |
| cold2 | 8.925349096 | 9.599227359 | 19.183835 | 0 |

| Run | Die °C start / peak / end | Peak swap B |
|---|---|---:|
| cold1 | 62.966 / 73.062 / 71.597 | 0 |
| warm1 | 62.99 / 71.917 / 69.963 | 0 |
| warm2 | 61.709 / 70.653 / 70.653 | 0 |
| cold2 | 59.849 / 71.499 / 71.219 | 0 |

The cache fallback validates a private directory and regular files, caps each payload at 8 MiB and checks the device header and checksum. Writes use a same-directory temporary file and atomic rename. A trusted parent directory is required. The checksum covers the entry name in the final build. This guards against accidental moves across keys. A hostile same-UID writer remains outside this trust model.

## Direct Q6_K packing

A expanded the 210-byte source through a temporary 256-byte block before compacting each strip. B extracts sixteen codes together with two 128-bit shifts and byte masks, then writes the 212-byte block directly. The output layout and GPU allocation size are identical. First launch per arm uses an empty application cache. Second launch reuses all 17 pipeline entries. The new build also binds the cache checksum to its key. Through the first prefill, mean startup fell from 9.752 s to 5.517 s, a **43.4% reduction**. Pipeline work was less than 7 ms in every process.

| Run | Open s | Through 64-token prefill s | Pipeline ms | Die °C start / peak / end | Peak swap B |
|---|---:|---:|---:|---|---:|
| A1 | 9.297 | 9.942 | 5.711 | 63.289 / 69.078 / 66.026 | 0 |
| B1 | 5.228 | 5.875 | 6.257 | 61.843 / 66.045 / 62.812 | 0 |
| B2 | 4.518 | 5.158 | 0.820 | 62.976 / 69.122 / 67.826 | 0 |
| A2 | 8.920 | 9.563 | 1.269 | 61.402 / 71.212 / 68.897 | 0 |

The final packed build repeated the same 16-row logit digest. M=1–8 measured 9.316, 15.539, 20.460, 22.314, 25.421, 25.847, 26.394 and 26.514 rows/s respectively. Both full-score and compact winner calls passed the KV comparison. The die measured 61.530 / 81.305 / 80.091 °C and peak swap was 0 B. The packed M=1 rate remains near #733. Neither tested alternate layout cleared the single-row gate.

## FP32 resident verification

An extra packed trace split the GPU span by weight format. Q6_K accounted for 93.690 ms, Q8_0 for 18.010 ms and other operations for 10.224 ms. Host recording took 18.710 ms, queue submission 12.592 ms and the fence wait 111.534 ms, with total wall time 143.236 ms. Queue execution and host times overlap. These instrumented timings cannot be added to predict throughput. Uninstrumented M=1 was 9.314 tok/s. Gate, up and SwiGLU already share one shader. The command buffer is reused and recorded once per batch without a layer wait.

The width test also compared the 44 layers of FP32 K and V for newly appended rows against the sequential prefix using SHA-256. Greedy verification writes 649 tile records of three words each per row. Readback falls from 664,576 to 7,788 bytes per row, excluding the existing hidden taps. Tile reduction preserves FP32 total order, breaks ties by lowest ID and surfaces nonfinite values. The CPU selects the best tile. The full-score API remains available. No proportional reduction in latency is inferred from byte counts.


| Run | Die °C start / peak / end | Peak swap B |
|---|---|---:|
| plane1 | 62.844 / 82.345 / 79.255 | 0 |
| packed-widths.1 | 62.548 / 82.522 / 81.277 | 0 |

## Live DFlash2

The live runs preceded the direct packing change. The isolated Vulkan resident example uses the CPU Q4_K_M draft on four performance cores, depth seven and a request-local suffix automaton. Both targets use FP32 KV, FP32 prefill and fused hidden taps. A decodes plain rows. B verifies an anchor and up to seven proposals in one submission, then truncates both histories to the committed prefix. A cold request resets the target and draft. A warm edit reuses just the prompt and its first logits. The CPU server default and persistent caches are unchanged.

The strict arm uses the GPU tile winners. The fast and turbo arms use full scores with the dense verifier margins and gap limits (0.8 / 3.0 and 1.9 / 4.5), the shared two-sided token locks and a 24,576 draft vocabulary cap for turbo. These are isolated greedy policy tests. No sampled decoding, server routing or cross-backend equivalence is claimed. Relaxed outputs can diverge.

The 54- and 65-token prose and code prompts use Wave 5. The 157-token edit wraps the V091 Python rewrite prompt in the same chat template. Each cell measures 15 generated tokens after the prompt winner, including drafting, verification, rollback and feature updates. Cold prefill throughput is listed separately. A thermal cooldown before generation is outside the decode timer. A pause inside a measured interval counts against throughput. Each mode runs in a new process, with one ABBA per prompt and a warm replay after each cold edit.

| Mode and prompt, tok/s | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| strict prose | 9.303 | 9.454 | 9.838 | 9.325 | +3.53% |
| strict code | 9.317 | 15.305 | 15.794 | 9.313 | +66.89% |
| strict edit_cold | 9.094 | 18.123 | 18.169 | 9.118 | +99.28% |
| strict edit_warm | 8.975 | 17.397 | 18.286 | 9.125 | +97.04% |
| fast prose | 9.147 | 9.428 | 9.756 | 9.172 | +4.70% |
| fast code | 9.312 | 14.845 | 15.582 | 9.318 | +63.22% |
| fast edit_cold | 9.114 | 17.929 | 18.044 | 9.101 | +97.50% |
| fast edit_warm | 9.121 | 18.103 | 18.106 | 9.112 | +98.59% |
| turbo prose | 9.131 | 9.493 | 9.797 | 9.304 | +4.62% |
| turbo code | 9.309 | 15.265 | 15.714 | 9.320 | +66.25% |
| turbo edit_cold | 9.125 | 18.047 | 18.018 | 8.990 | +99.11% |
| turbo edit_warm | 8.966 | 18.146 | 18.162 | 9.100 | +100.99% |

| Cold prefill tok/s | A1 | B1 | B2 | A2 | Change |
|---|---:|---:|---:|---:|---:|
| strict prose | 42.747 | 42.859 | 42.945 | 43.586 | -0.60% |
| strict code | 86.735 | 85.008 | 85.447 | 87.173 | -1.99% |
| strict edit_cold | 69.068 | 38.930 | 67.928 | 69.246 | -28.43% |
| fast prose | 42.856 | 42.828 | 43.070 | 43.581 | -0.62% |
| fast code | 86.382 | 85.560 | 84.890 | 87.012 | -1.70% |
| fast edit_cold | 68.990 | 67.625 | 67.873 | 69.105 | -1.88% |
| turbo prose | 42.825 | 42.828 | 43.076 | 43.589 | -0.58% |
| turbo code | 86.629 | 85.414 | 85.424 | 87.205 | -1.72% |
| turbo edit_cold | 69.038 | 40.023 | 67.895 | 39.089 | +0.89% |

| Output IDs, SHA-256 prefix | A1 | B1 | B2 | A2 |
|---|---|---|---|---|
| strict prose | 22e3c4159bfa | 22e3c4159bfa | 22e3c4159bfa | 22e3c4159bfa |
| strict code | 8c83a6b1b42c | 8c83a6b1b42c | 8c83a6b1b42c | 8c83a6b1b42c |
| strict edit_cold | 815051c950db | 815051c950db | 815051c950db | 815051c950db |
| strict edit_warm | 815051c950db | 815051c950db | 815051c950db | 815051c950db |
| fast prose | 22e3c4159bfa | 22e3c4159bfa | 22e3c4159bfa | 22e3c4159bfa |
| fast code | 8c83a6b1b42c | 8c83a6b1b42c | 8c83a6b1b42c | 8c83a6b1b42c |
| fast edit_cold | 815051c950db | 815051c950db | 815051c950db | 815051c950db |
| fast edit_warm | 815051c950db | 815051c950db | 815051c950db | 815051c950db |
| turbo prose | 22e3c4159bfa | 22e3c4159bfa | 22e3c4159bfa | 22e3c4159bfa |
| turbo code | 8c83a6b1b42c | 8c83a6b1b42c | 8c83a6b1b42c | 8c83a6b1b42c |
| turbo edit_cold | 815051c950db | 815051c950db | 815051c950db | 815051c950db |
| turbo edit_warm | 815051c950db | 815051c950db | 815051c950db | 815051c950db |

| Run | Die °C start / peak / end | Peak swap B |
|---|---|---:|
| live-fp32.1 | 61.969 / 86.209 / 77.834 | 0 |
| live-fast.1 | 62.218 / 83.507 / 76.801 | 0 |
| live-turbo.1 | 62.857 / 86.382 / 79.637 | 0 |

Full SHA-256 output digests matched plain GPU generation in all twelve comparisons. The sample provides no evidence of general losslessness for relaxed decoding. In the strict runs, code and both edits included one suffix hit per speculative arm. Prose used only the draft. The cold edit prefill rates include monitor pauses. The table below combines prefill time with the 15 measured decode intervals. It excludes deliberate cooling between phases, model startup and transport.

| Mode and request, seconds | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| live-fp32 prose | 2.876 | 2.847 | 2.782 | 2.848 |
| live-fp32 code | 2.359 | 1.745 | 1.710 | 2.356 |
| live-fp32 edit_cold | 3.923 | 4.861 | 3.137 | 3.912 |
| live-fp32 edit_warm | 1.671 | 0.862 | 0.820 | 1.644 |
| live-fast prose | 2.900 | 2.852 | 2.791 | 2.875 |
| live-fast code | 2.363 | 1.770 | 1.728 | 2.357 |
| live-fast edit_cold | 3.922 | 3.158 | 3.144 | 3.920 |
| live-fast edit_warm | 1.645 | 0.829 | 0.828 | 1.646 |
| live-turbo prose | 2.904 | 2.841 | 2.785 | 2.851 |
| live-turbo code | 2.362 | 1.744 | 1.715 | 2.355 |
| live-turbo edit_cold | 3.918 | 4.754 | 3.145 | 5.685 |
| live-turbo edit_warm | 1.673 | 0.827 | 0.826 | 1.648 |

## 4K prefill and excluded trials

The 2,560-row default cannot hold a 4,096-token prompt. The optional `jit-4k` build expands the resident layout, retaining the same memory preflight. Two launches were declined before allocation with 5,361,467,392 and 5,375,754,240 bytes available against 5,454,145,412 required. After memory recovered, the run used 16 submissions of 256 sequential IDs starting at 1024, with 1.4 s between submissions. The monitor stopped host progress at 75 °C and resumed below 65 °C. GPU submissions already in flight can continue during a pause. The final diagnostic additionally waits for a reading below 64 °C before dispatch.

Elapsed time including pacing was 149.574 s or **27.38 tok/s**, through final prompt logits, ID 152388. This single run was below the [previous CPU range](V011-SILICON-M2-1.md) of roughly 48–50 tok/s. The CPU reference used a different harness. No matched CPU speedup or 4K generation is claimed. The 89.82 °C sampled peak leaves little margin.

| Chunk | Cumulative s | Winner |
|---:|---:|---:|
| 0 | 7.496 | 152369 |
| 1 | 15.561 | 825 |
| 2 | 22.616 | 13 |
| 3 | 29.494 | 13 |
| 4 | 36.550 | 454 |
| 5 | 44.614 | 454 |
| 6 | 54.515 | 13 |
| 7 | 62.578 | 3468 |
| 8 | 74.496 | 152383 |
| 9 | 83.569 | 152382 |
| 10 | 93.470 | 152369 |
| 11 | 103.554 | 1761 |
| 12 | 113.638 | 13 |
| 13 | 124.547 | 454 |
| 14 | 138.483 | 454 |
| 15 | 149.574 | 152388 |

The monitor normally paused the host at 84 °C and resumed below 74 °C. An earlier live test using 512-token chunks for a longer edit crossed the threshold and was terminated. Its peak was 92.757 °C. All its throughput data was excluded. The retained live runs use at most 128 prompt rows per submission and cool before each prefill and generation. The earlier abort, memory refusals and single 4K trial are included below.


| Run | Die °C start / peak / end | Peak swap B |
|---|---|---:|
| liveout | 63.0 / 92.757 / 92.757 | 0 |
| prefill | 63.231 / 63.231 / 63.231 | 0 |
| pp | 59.441 / 59.441 / 59.441 | 0 |
| run4 | 63.094 / 89.82 / 64.713 | 0 |

## Reproduction

Use the release example with a local target and draft. Build with `CARGO_PROFILE_RELEASE_LTO=false`, `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16` and `CARGO_PROFILE_RELEASE_DEBUG=0`. The ABBA layout screen initially reserved 1 GiB outside the graph. The final width and live checks use the original 1.5 GiB reserve. Allow cooling between processes. Monitor the die independently and verify peak swap for every scope.

```sh
git show v0.5.18:crates/server/src/workspace_sam.rs > wave-source.rs
cargo build --locked --release -p model --features resident --example resident
bin=target/release/examples/resident
run_resident() {
  systemd-run --user --scope -p MemorySwapMax=0 "$bin" "$MODEL" "$@"
}
run_resident packed-widths
run_resident vector-widths
run_resident packed-widths "$CACHE_DIR"
run_resident live-fp32 "$DRAFT" wave-source.rs
run_resident live-fast "$DRAFT" wave-source.rs
run_resident live-turbo "$DRAFT" wave-source.rs
cargo build --locked --release -p model --features resident,oxe-gpu/jit-4k --example resident
run_resident paced-4k 1400
```

Set the cache directory under a trusted parent with mode `0700`. The optional private cache directory selects a startup-only measurement. Use distinct empty directories for the two cold arms and reuse the first directory for both warm arms. The live examples are opt-in diagnostics. They do not change the default Linux backend or qualify Vulkan for strict server deployment.

## Validation

Rust 1.99.1 for benchmarks and 1.100.1 for CI checks. Workspace tests used opt-level 0. The final formatting and lint checks included the corrected test fixture for the 512-row batch size. Cargo separately warned about an existing unused optional dependency in the qwen4exp manifest.

| Check | Result | Peak die °C | Peak swap B |
|---|---|---:|---:|
| `cargo fmt --check` | pass | 81.753 | 0 |
| `cargo clippy --locked --workspace --all-targets --features model/resident -- -D warnings` | pass | 90.546 | 0 |
| `cargo test --locked --workspace --lib --bins --no-fail-fast` | 2,850 passed, 196 ignored across 64 binaries | 90.546 | 0 |
| `cargo test --locked -p gguf --test env_documented` | 2 passed | 89.424 | 0 |
| GPU JIT and SPIR-V validation | 7 passed, 6 ignored | 89.239 | 0 |
| GPU JIT with `jit-4k` | 7 passed, 6 ignored | 82.783 | 0 |
| Explicit Vulkan `winner_ties_and_invalid_rows` | pass | 89.239 | 0 |
| Resident example two-sided lock test | pass | 82.783 | 0 |
| `python3 -I tools/ci/scan_tree.py` | zero findings | 73.194 | 0 |

The overlapping workspace and Clippy scopes recorded the same brief temperature excursion above 90 °C. The monitor sampled validation every 100 ms. Test totals exclude filtered subprocess reruns. The requested `scripts/tree-scan.sh` is absent from this checkout, so the table uses the repository CI scanner.
