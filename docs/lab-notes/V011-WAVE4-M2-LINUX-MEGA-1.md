# V011-WAVE4-M2-LINUX-MEGA-1

Physical Apple M2, 16 GiB, Linux ARM64, 4 performance cores and 4 efficiency cores, Vulkan 1.4. The starting point was `ddb9b865` with the three remaining commits through `82b2d53a` replayed from #737. The branch was subsequently rebased onto `82cd2a92` after the NPU and Metal updates landed. The previous [M2 results](V011-SILICON-M2-2.md) belong to that earlier comparison.

Each benchmark ran under a user systemd scope with `MemorySwapMax=0`. System swap was disabled. The monitor sampled the SoC die and the maximum of six GPU sensors every 200 ms, starting each process at a die reading of 65 °C or less. Peaks are sampled, not hardware maxima. Release builds used 16 codegen units, LTO off and debug info off. Rates are tokens/s or verification rows/s. Changes pool equal work over time using harmonic means for rates and arithmetic means for elapsed seconds. One block cannot establish significance.

## CPU

Both arms used the same server with `--spec-type none`, four performance cores for decode, a 1,024-token context, 256-token microbatches and `OXE_PF_TILES=3069` (1021 plus dynamic split bit 2048). A enabled `OXE_W14_RANGE=on` and used all eight CPUs for prefill. B used `off` and four performance cores for prefill. The joint change does not isolate the effect of the kernel switch. A native probe linked against the release kernels reported split arithmetic enabled, range disabled by default and range enabled with explicit `on`.

Each launch issued strict, fast and turbo alias requests in order, temperature zero, 16 output tokens, thinking and prompt caching off. The user text was the zero-based request number followed by ` Explain this code.` and 25 lines of `let x = 12;`. Input counts were 241 for Nanbeige4.3-3B Q6_K and 168 for MiniCPM5-15B-A2.5B Q4_K_M. The tables use server timings. Output message hash prefixes matched within each mode across all four launches. These requests exercise plain decoding without speculative acceptance.

### Nanbeige

| Metric | A1 | B1 | B2 | A2 | B vs A |
|---|---:|---:|---:|---:|---:|
| strict prefill | 63.850 | 47.060 | 47.000 | 64.320 | -26.6% |
| strict decode | 7.920 | 7.930 | 7.610 | 7.900 | -1.8% |
| fast prefill | 64.230 | 47.140 | 47.190 | 64.620 | -26.8% |
| fast decode | 6.320 | 7.920 | 7.890 | 7.920 | +12.4% |
| turbo prefill | 49.270 | 47.070 | 47.070 | 64.360 | -15.7% |
| turbo decode | 7.610 | 7.930 | 7.510 | 7.850 | -0.2% |

| Run | Die °C | GPU °C | Peak swap B |
|---|---:|---:|---:|
| A1 | 88.773 | 73.068 | 0 |
| B1 | 88.321 | 71.302 | 0 |
| B2 | 88.545 | 72.373 | 0 |
| A2 | 90.754 | 74.089 | 0 |

### MiniCPM5

| Metric | A1 | B1 | B2 | A2 | B vs A |
|---|---:|---:|---:|---:|---:|
| strict prefill | 11.700 | 20.620 | 60.210 | 43.910 | +66.3% |
| strict decode | 2.960 | 2.670 | 12.080 | 6.350 | +8.3% |
| fast prefill | 27.100 | 30.680 | 11.580 | 22.730 | -32.0% |
| fast decode | 2.370 | 6.080 | 5.260 | 5.850 | +67.2% |
| turbo prefill | 28.180 | 11.770 | 34.970 | 31.030 | -40.4% |
| turbo decode | 6.880 | 6.210 | 11.610 | 5.680 | +30.0% |

| Run | Die °C | GPU °C | Peak swap B |
|---|---:|---:|---:|
| A1 | 73.785 | 64.120 | 0 |
| B1 | 72.630 | 62.774 | 0 |
| B2 | 73.705 | 62.500 | 0 |
| A2 | 71.704 | 61.929 | 0 |

The 4P-only prefill trial lost 26.6% on Nanbeige strict. Retain the wider team with dynamic work distribution. Static image and text encoder pools use the high-capacity subset selected within caller affinity. The NPU text encoder delegates pool creation to the same panel pool. The server already selected performance cores for decode. On MiniCPM5 the 9.32 GB packed cache exceeded available memory, so the test used file-backed weights. Storage stalls dominated run-to-run variation. These numbers cannot identify a MiniCPM5 kernel winner.

### Dispatch switch alone

Nanbeige strict with eight dynamic prefill workers and four decode workers throughout. A enabled the range and B disabled it. All four requests emitted 32 tokens with the same message hash prefix. The A1 slowdown affected both phases. A2 decode was within 0.4% of the B runs. The data do not establish a large bandwidth improvement.

| Run | Prefill | Decode | Die °C | GPU °C | Peak swap B |
|---|---:|---:|---:|---:|---:|
| A1 | 55.67 | 5.98 | 85.453 | 71.198 | 0 |
| B1 | 63.27 | 7.66 | 86.442 | 70.989 | 0 |
| B2 | 63.62 | 7.65 | 86.722 | 71.000 | 0 |
| A2 | 59.86 | 7.63 | 86.270 | 70.955 | 0 |

## Resident Vulkan

The packed diagnostic uses Nanbeige4.3-3B Q6_K, context capacity 2,560 and prompt IDs 1024–1087. It creates an FP32 sequential GPU oracle of 16 rows, rewinds and compares each of 166,144 logits bitwise for each row at M=1–8. The compact GPU winner path checks IDs and KV against the oracle. The full-score path checks KV and times 16 calls after warmup for M=1 and three for each other width. The 16-row SHA-256 is `cf22ac7499398d122c2c33a6d4cd21f7e0c9f71146a175bd499d6c203b8222a4`. This checks same-backend agreement under the same prefill schedule. It does not qualify a new strict server backend.

A used #737's resident code. B used two streamed strips, four aligned activation vectors, 128 invocations in four 32-lane subgroups for M=1, persistent coherent scratch for non-streamed contexts and cached M=1 and M=8 greedy recordings with separate compact and full outputs. The recorded graph reads the absolute position from unused dense-model router scratch. Other widths still receive the absolute position through push constants. Short untiled forward tails can share strips across rows. Aligned weights remain opt-in. The GPU winner pass inherited from #737 checks invalid values and reduces 166,144 scores to 649 candidate triples. The host finishes that reduction.

### Final width block

A used the prior packed implementation and B the retained changes. The B diagnostic additionally replays both eight-row graphs at a shifted position. Startup includes model packing and the first 64-token prefill. The OS and driver caches were uncontrolled.

| Metric | A1 | B1 | B2 | A2 | B vs A |
|---|---:|---:|---:|---:|---:|
| Open s | 5.886 | 5.742 | 4.609 | 5.096 | -5.7% |
| Through prefill s | 6.543 | 6.483 | 5.255 | 5.750 | -4.5% |
| M=1 | 9.352 | 9.497 | 9.531 | 9.302 | +2.0% |
| M=2 | 15.561 | 15.612 | 15.567 | 15.496 | +0.4% |
| M=3 | 20.512 | 20.612 | 20.575 | 20.443 | +0.6% |
| M=4 | 22.414 | 22.485 | 22.425 | 22.322 | +0.4% |
| M=5 | 25.587 | 25.690 | 25.589 | 25.548 | +0.3% |
| M=6 | 25.884 | 25.929 | 25.817 | 25.835 | +0.1% |
| M=7 | 26.501 | 26.544 | 26.451 | 26.459 | +0.1% |
| M=8 | 26.505 | 26.593 | 26.522 | 26.499 | +0.2% |

| Run | Die °C | GPU °C | Peak swap B |
|---|---:|---:|---:|
| A1 | 84.033 | 84.033 | 0 |
| B1 | 84.492 | 84.492 | 0 |
| B2 | 84.106 | 84.106 | 0 |
| A2 | 83.882 | 83.882 | 0 |


## 4K thermal comparison

The optional `jit-4k` diagnostic ran 16 calls of 256 IDs starting at 1024, with zero fixed delay. It waits for a die reading below 64 °C before each submission. Chunk time sums synchronous forward calls. Elapsed time includes those thermal waits, ending with the last prompt logits. Every chunk winner matched across the four runs, with ID 152388 at the end. This measures prefill only.

The trial hoisted paired cooperative activation loads, narrowed shared-weight barriers to subgroup scope, and split four Flash queries over two heads and two positions. The test order was trial, base, base, trial. The trial also included the initial scratch and decode changes. Base is #737.

| Build | Chunk time s | Elapsed s | Tokens/s | Peak GPU and die °C | Swap B |
|---|---:|---:|---:|---:|---:|
| Trial 1 | 64.108 | 144.983 | 28.25 | 88.166 | 0 |
| Base 1 | 62.380 | 138.231 | 29.63 | 87.916 | 0 |
| Base 2 | 62.386 | 139.498 | 29.36 | 87.238 | 0 |
| Trial 2 | 64.054 | 139.656 | 29.33 | 90.644 | 0 |

The trial spent 2.7% more time in chunk calls and reached 90.644 °C. The prefill shader changes were reverted. The retained code keeps the existing paced diagnostic. This is not evidence of safe unpaced 4K prefill.

## Live verification

Nanbeige4.3-3B Q6_K and DFlash2 Q4_K_M, 4P draft team, 16 generated IDs including the anchor. Each case runs plain, speculative, speculative, plain in one process. Rates cover the 15 post-anchor IDs. Edits reuse the same 157-token prompt for warm replay. The speculative path can copy a prompt suffix or use the draft model, with up to seven proposals. The edit gain includes suffix copying. Strict uses exact greedy acceptance. Fast and turbo use the diagnostic margins and two-sided token locks. All modes use FP32 target, prompt and KV. These are resident diagnostics, not server alias benchmarks. Matching IDs for these prompts cannot establish general equivalence for relaxed acceptance.

| Mode | Case | Prompt | Plain 1 | Spec 1 | Spec 2 | Plain 2 | Change | IDs match plain |
|---|---|---:|---:|---:|---:|---:|---:|---|
| fp32 | prose | 54 | 9.452 | 9.511 | 9.857 | 9.501 | +2.2% | yes |
| fp32 | code | 65 | 9.487 | 15.398 | 15.413 | 9.454 | +62.7% | yes |
| fp32 | edit cold | 157 | 9.279 | 16.826 | 18.188 | 9.278 | +88.4% | yes |
| fp32 | edit warm | 157 | 9.287 | 18.238 | 18.189 | 9.285 | +96.1% | yes |
| fast | prose | 54 | 9.456 | 9.428 | 9.630 | 9.486 | +0.6% | yes |
| fast | code | 65 | 9.487 | 15.263 | 15.624 | 9.391 | +63.6% | yes |
| fast | edit cold | 157 | 9.285 | 17.942 | 17.975 | 9.281 | +93.5% | yes |
| fast | edit warm | 157 | 9.272 | 18.127 | 18.128 | 9.259 | +95.6% | yes |
| turbo | prose | 54 | 9.420 | 9.540 | 9.824 | 9.477 | +2.5% | yes |
| turbo | code | 65 | 9.166 | 15.193 | 15.728 | 9.477 | +65.9% | yes |
| turbo | edit cold | 157 | 9.256 | 18.004 | 18.010 | 9.270 | +94.4% | yes |
| turbo | edit warm | 157 | 9.272 | 18.188 | 18.161 | 9.257 | +96.2% | yes |

| Mode | Die °C | GPU °C | Peak swap B |
|---|---:|---:|---:|
| fp32 | 85.658 | 85.658 | 0 |
| fast | 85.711 | 85.711 | 0 |
| turbo | 86.452 | 86.452 | 0 |

## Rejected experiments and limits

- Permitting unrolling on short packed K loops changed the sequential digest and broke winner KV at width 2 on both 32-thread runs. Retain `DontUnroll`.
- An initial four-subgroup experiment indexed with the workgroup-local lane instead of the subgroup lane. It failed width 1 and was discarded. The retained variant uses both subgroup ID and subgroup-local invocation ID.
- Register caching the 3,072-channel norm with unrolled per-lane sums passed within-build checks but changed the sequential digest to `5bddb08075cc0ddb5d71469ae424c2ffed74265d1a750884696388bc1a49b472`. The original loop restored the reference digest.
- Changing dot order to load consecutive KV components per lane or rescaling queries before an exponential changes the FP32 calculation. Retain coalesced scalar KV lanes and the original scaling and exponential. Half cooperative operands remain an explicit diagnostic. No automatic FP16 prompt mode, relaxed strict checks or persisted speculative state.
- The host still observes the existing dependency barriers between dependent dispatches. Q/K/V and gate already share their input barrier. The two Qwen4 Vulkan modules now park waiting workers on private futexes. They do not participate in resident Nanbeige, so the resident measurements cannot demonstrate a thermal gain from those waits.
- Two early 4K-capacity width launches declined allocation at preflight. No budget was bypassed. The timed width blocks use the default context size.

- Two intermediate blocks saw M=5 fall by 0.5% and M=6 by 0.2–0.4%. The final build restores the original scratch offsets and push constants outside replay. No general speedup across verification widths is claimed.

## Reproduction and validation

Use the repository ARM64 target flags and Rust 1.99.1 for the throughput runs. Set `MODEL` and `DRAFT` to the local Nanbeige model and DFlash2 files. Use a separate process per arm and allow the device to cool before launching. The live example validates its prompt inputs.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_DEBUG=0
mkdir -p target
git show v0.5.18:crates/server/src/workspace_sam.rs > target/wave-source.rs
cargo build --locked --release -p model --features resident --example resident
run_resident() {
    systemd-run --user --scope -p MemorySwapMax=0 target/release/examples/resident "$MODEL" "$@"
}
run_resident packed-widths
for mode in live-fp32 live-fast live-turbo; do
    run_resident "$mode" "$DRAFT" target/wave-source.rs
done
cargo build --locked --release -p model --features resident,oxe-gpu/jit-4k --example resident
run_resident paced-4k 0
```

Validation used Rust 1.100.1 with test optimization level 0. The separately enabled NPU emulation checks produced three failures. Repeating the same filtered tests with `-p model --features resident,npu-prefill --lib` on an untouched archive of `82cd2a92` and on the final code reproduced the same failures. The looped dense guard keeps single-sequence verification on CPU, while these fixtures require HMX dispatch.

| Optional NPU test | Both builds |
|---|---|
| `contiguous_session_assignment_and_multisession_dense_q6k_4sess_parity` | Missing verification GEMMs on session 0 |
| `lever_c_per_request_npu_verify_toggle_and_strict_cpu_parity` | 0 verify calls, expected at least 12 |
| `nanbeige_npu_dense_speculative_verify_tree_and_chain_parity` | 0 verify calls, expected at least 12 |

Two exploratory workspace runs with `model/resident` were stopped after identifying the dispatch conflict. A discarded single-pass fixture experiment exercised HMX but found different argmax IDs in the four-session and tree cases. No change to those assertions, fixtures or the looped verification guard is included.

Formatting, workspace Clippy with all targets, `model/resident` and warnings denied, both environment documentation tests and the tree scan passed. Both `oxe-gpu` library runs included ignored tests and passed 13 of 13 each with `jit` and `jit-4k`, including SPIR-V validation and device checks.
