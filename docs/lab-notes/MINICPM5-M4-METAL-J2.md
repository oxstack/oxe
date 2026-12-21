# MiniCPM5 Metal decode on Apple M4 Pro, Tsunami J2

[Measured code](https://github.com/oxstack/oxe/commit/a73798e19dd28de1f06a665f6bbbcb6bcbd2488b) · [Tsunami J measurements](MINICPM5-M4-METAL-J.md)

Apple M4 Pro, 48 GiB, MiniCPM5-15B-A2.5B-Q4_K_M, eight CPU workers, FP16 KV with capacity 4,352, strict greedy. Keep resident decode, split attention and GPU drafting opt-in. The 185 GB/s routed floor, 0.85 ms attention budget and 10.5 ms step budget all failed. This is a development measurement. Some profiling and an initial ABBA run overlapped local builds.

## Routed projections

The layer 12 width-16 result rose from 105.8 GB/s in J to 119.6 GB/s here. The new scheduler splits each expert's occurrences into panels of at most four. Each extra panel rereads the weights. Slot IDs and the final reduction order stay fixed. The per-lane gate/up accumulator count drops from 64 floats at width 16 or 32 at width 8 to at most 16 at width 4.

| T | L12 Q4_K experts | ms | GB/s | L1 Q6_K experts | ms | GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 0.204 | 139.1 | 16 | 0.213 | 153.3 |
| 2 | 32 | 0.361 | 156.8 | 31 | 0.372 | 170.0 |
| 4 | 52 | 0.570 | 161.4 | 58 | 0.645 | 183.4 |
| 8 | 73 | 0.869 | 148.7 | 90 | 1.003 | 183.0 |
| 16 | 96 | 1.421 | 119.6 | 125 | 1.572 | 162.3 |

The gate takes the median of nine GPU durations after warmup at each tabulated point. Its numerator counts each selected expert once. Its denominator includes routing, paired gate/up, SwiGLU, down and combine. All 32 layer/width cases replayed at zero ULP against individual rows, including skewed inputs above eight rows. All twelve standalone matrices passed widths 1–16.

The 130,560 × 2,048 Q6_K head streams 219,340,800 bytes in one projection. Its 0.99788 ms mean in the 4K phase trace implies 219.8 GB/s. The separate 18-dispatch probe measured 146.6 GB/s during builds and 165.7 GB/s on a repeat with compilation idle. These measurements are sensitive to GPU clock and workload. At T=1, the head launches 4,080 threadgroups. The routed branch already launches 256 for gate/up and 1,024 for down, with only 28.3 MB total at L12. Down has one 512-input iteration per lane, compared with four iterations for the head. Routing, dependent dispatches and combine remain exposed. The Q6_K routed label describes down only. Gate and up use Q4_K in both layers.

Metal reported a 1,024-thread limit and zero static threadgroup bytes for all three projection families. This rules out a small dispatch grid as the sole explanation. Live wave occupancy and spills were unavailable. The timings cannot establish a register-spill cause. All bandwidth numbers are effective rates, without DRAM counters.

### Isolating panel width

The [standalone probe](https://github.com/oxstack/oxe/blob/8cda9802a9e603cc59067646e718cbc7864f52eb/crates/metal/tests/mini_width.mm) compiles each width separately against the same packed dot implementation. Use 64 synthetic experts with repeated nonzero activations, constant packed bytes, 128 threads per group, four dispatches per command, four warmup commands and nine measured commands. Median GPU milliseconds per dispatch follow. Every output matched the one-row result bitwise.

| W per expert | Q4_K gate/up | Q4_K down | Q6_K down |
|---:|---:|---:|---:|
| 1 | 0.41219 | 0.21344 | 0.24502 |
| 2 | 0.46159 | 0.23922 | 0.24450 |
| 4 | 0.67952 | 0.34529 | 0.39331 |
| 8 | 2.18255 | 0.60541 | 0.96344 |
| 16 | 6.39384 | 1.15884 | 1.22340 |

The sharp slowdown is concentrated in the pair. One W=16 pair costs 2.35 times four W=4 dispatches. The down projections instead favor one W=16 dispatch over four W=4 dispatches on this uniform workload. The production scheduler shares the four-row limit between both projections. Sweeping 32, 64, 128, 256 and 512 threads moved W=1 pair time only from 0.41181 to 0.41409 ms. At W=1 the isolated pair, Q4_K down and Q6_K down reach 183.2, 176.9 and 224.7 GB/s respectively. The last figure excludes all routing and the paired projection.

## Split attention

Each group covers 256 logical positions and four adjacent queries sharing a KV head. A 4,096-key row launches 128 groups. Each summary contains four queries' independent maxima, masses and weighted outputs. The merge rescales summaries in ascending chunk order and applies the sigmoid gate. Tree siblings are excluded before reduction. Split mode uses 4.38 MiB for summaries at capacity 4,352, replacing 8.50 MiB of global scores. Both figures include all sixteen verification lanes. At capacity 32,768 these sizes are 33 and 64 MiB.

| Input tokens | J path attention ms | Split attention ms | J path GPU ms | Split GPU ms |
|---:|---:|---:|---:|---:|
| 512 | 0.67134 | 0.90229 | 12.37814 | 12.77915 |
| 2,048 | 1.36352 | 1.71321 | 13.10219 | 13.57939 |
| 4,096 | 2.29590 | 2.56526 | 14.05539 | 14.28698 |

Each trace starts with empty KV and resident prefill. Average the last 24 of 32 generated steps. Stage counters split the encoders and add overhead. With counters disabled, one submission and the original attention path, the separate 4K wall run measured **13.3080 ms** per step, 13.0690 ms GPU and 0.2390 ms difference, or **75.14 tok/s**. J recorded 14.0060 ms. The split path regressed at every context and remains off.

Both paths passed same-backend replay at widths 1–16 for full logits, greedy scores, taps and committed KV, including tree, partial commit, slot swap, restore and continuation after 255 resident rows. The split path changes FP32 reduction order and uses a distinct state identity. Independent full-vocabulary FP32 and llama.cpp comparisons remain open.

## Five-layer DSpark

The experiment uses MiniCPM5-15B-A2.5B-DSpark, a fixed 16,384-row Q4_K head and all-Q4_K projections including FC and K/V. The 37 packed matrices occupy 222,363,648 bytes. A draft uses one synchronous submission for embedding, pending feature injection, five bidirectional layers, output normalization, shortlist projection and top 64. Verified prefix KV is shared FP16. The local block stays separate. The CPU still handles Markov scoring, Horizon, prefix management and target verification scheduling.

The encoder binds the previous Metal taps directly on an exact prefix match. Host tap copies and comparison remain for commit, snapshots and fallback. Gathered paths and CPU prefill may need staging. Weight views are rebound per submission. This does not achieve a zero-copy handoff for every round. In exploratory profiles the draft-only 8 × 16 SIMD matrix path reduced median seven-row GPU duration from 4.8883 to 3.9396 ms across 72 commands per build. Three-row commands remained near 2.95 ms. Neither includes CPU work or submission overhead.

## End-to-end ABBA

Repeat with compilation idle, no profiling, J attention and resident batched verification. For each workload run fresh CPU, Metal, Metal and CPU engines in order with loaded target weights. Count all committed steps in the last burst and divide by total decode seconds. Timing includes synchronization, drafting, verification and commit. Exclude prefill and weight loading. Compare the first 64 generated IDs per arm.

| Workload | CPU tok/s | Metal tok/s | Metal ms/token | Metal accepted/drafted | CPU vs Metal equal IDs |
|---|---:|---:|---:|---:|---:|
| Prose | 110.27 | 76.15 | 13.132 | — | 19/64 |
| Fresh Rust | 113.75 | 76.53 | 13.066 | — | 64/64 |
| Warm edit | 110.20 | 70.76 | 14.133 | — | 29/64 |
| Linear DSpark | 107.05 | 69.94 | 14.298 | 80/172 | 64/64 |
| Horizon tree DSpark | 121.07 | 77.60 | 12.887 | 86/156 | 64/64 |
| Cold 4K handoff | 86.44 | 60.55 | 16.514 | — | 64/64 |

Prose uses 18 input tokens. Fresh Rust and both speculative runs use a 32-token function prefix and CPU prefill. The warm edit keeps a 512-row resident anchor and replaces an 18-token suffix with that prefix. Cold starts empty with 4,096 input tokens. CPU uses 256-row prefill batches and Metal uses one resident prompt. Mean cold prefill took 16.3133 s on CPU and 4.0370 s on Metal.

Each speculative arm committed 65 steps. Other arms committed 64. Both CPU and GPU drafters used the experimental fixed shortlist with SAM disabled. Each Metal arm executed 24 linear or 21 tree GPU draft rounds. All speculative streams reproduced 64/64 tokens from their own plain Rust backend. CPU and Metal differed on prose and warm edits. Tree throughput fell below J's 85.52 tok/s with its original CPU drafter and different head configuration.

## Checks and reproduction

Rust 1.100.1. Workspace all-target Clippy passed with warnings denied on macOS and when cross-checking x86_64 Linux. The model and Metal crates passed the same check on aarch64 Linux. A separate full aarch64 Linux workspace attempt stopped at the Qwen graph build because the host linker rejected the ELF options. No Linux execution is claimed.

The default and all-feature Metal suites passed including ignored hardware tests. The MLX reload test used the repository's synthetic Qwen2 4-bit fixture with a 256-position limit. The model MLX scalar and replay test, 19 non-ignored DSpark tests, both environment documentation tests and the SDK tree scan passed.

Run from the repository root with the target and sidecar supplied in shell variables. The routed gate is expected to exit unsuccessfully below the stated floor. Use the same toolchain and the same model files for comparisons.

```sh
cargo build --locked --release -p oxe-metal --example mini_decode --example metal_moe
export OXE_MINI_METAL_DECODE=on OXE_MINI_METAL_VERIFY=on
D=target/release/examples/mini_decode
M=target/release/examples/metal_moe
"$M" "$MODEL"
for mode in off on; do
    for size in --profile512 --profile2048 --profile; do
        OXE_MINI_METAL_FLASH="$mode" OXE_METAL_RESIDENT_PROFILE=decode "$D" "$MODEL" "$size"
    done
done
OXE_METAL_RESIDENT_PROFILE=wall "$D" "$MODEL" --profile
OXE_MINI_METAL_DSPARK=on "$D" "$MODEL" "$DSPARK"
clang++ -std=c++17 -fobjc-arc -framework Foundation -framework Metal \
    crates/metal/tests/mini_width.mm -o target/mini_width
for threads in 32 64 128 256 512; do target/mini_width "$threads"; done
python3 crates/metal/tests/mini_gate.py "$MODEL" "$M" --minimum 185
```
