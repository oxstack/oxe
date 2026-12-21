# MiniCPM5 Metal decode on Apple M4 Pro, Tsunami J

[Measured implementation](https://github.com/oxstack/oxe/commit/e99a477c2d1e106120f5586435143fbda2027e5d) · [Base from #575](https://github.com/oxstack/oxe/commit/f70af2fb29caef90371c124c6abebf996b53df25) · [Earlier measurements](MINICPM5-M4-METAL-DECODE.md)

Keep resident decode opt-in. At 4,096 input tokens the normal step took 14.006 ms, down 18.9% from the same-host base. The 7.5 ms target, 0.25 ms host budget and routed bandwidth gate remain open. DSpark still drafts on CPU.

## Plain decode profiles

Apple M4 Pro, 48 GiB, MiniCPM5-15B-A2.5B-Q4_K_M, 4,352 positions of FP16 KV, eight CPU workers, strict greedy. Start from empty KV and prefill on the resident graph. Average steps 9–32 of 32 with one submission per step. Wall includes the wait and host output work. GPU measures command start to end. These short windows exclude prefill and compilation.

| Build | Input tokens | Wall ms | GPU ms | Wall less GPU ms | tok/s |
|---|---:|---:|---:|---:|---:|
| Base, full logits | 4,096 | 17.2734 | 15.8467 | 1.4267 | 57.89 |
| J, greedy | 4,096 | 14.0060 | 13.7115 | 0.2944 | 71.40 |
| J, greedy | 512 | 12.0812 | 11.8237 | 0.2576 | 82.77 |

The active KV buffer survives consecutive calls. Slot swaps and remapping release it before the old mapping can disappear. The strict greedy scope reads 16 bytes per row for the top two IDs and their exact scores. Sampling and explicit full-logit calls retain all 130,560 scores.

A single-row dispatch combines RMS normalization, query, gate, key, value, rotary embedding and KV append. Output projection adds directly into the residual. Shared gate and up run alongside the router. Shared down uses an extra panel in the expert dispatch. The final combine also writes the residual and taps. Prompt expert tiles apply SwiGLU to the two FP32 fragments before storing.

## End-to-end ABBA

[Driver](https://github.com/oxstack/oxe/blob/e99a477c2d1e106120f5586435143fbda2027e5d/crates/metal/examples/mini_decode.rs) with both MiniCPM5 Metal switches on and profiling disabled. Each row runs CPU, Metal, Metal, CPU with fresh engines and loaded weights. Each rate divides total committed tokens by total decode seconds. Charge the entire final burst after reaching 64 steps per arm. Include synchronization, drafting and commit, exclude prefill. Compare the first 64 greedy IDs per arm. These measurements use a repeat with compilation idle. A first run overlapped builds.

| Case | CPU tok/s | Metal tok/s | Metal ms/token | Metal accepted/drafted | CPU vs Metal equal IDs |
|---|---:|---:|---:|---:|---:|
| Prose | 111.47 | 75.93 | 13.171 | — | 19/64 |
| Fresh Rust | 81.79 | 76.15 | 13.132 | — | 64/64 |
| Warm edit | 106.00 | 70.15 | 14.254 | — | 29/64 |
| Linear DSpark | 113.19 | 78.53 | 12.734 | 90/154 | 64/64 |
| Horizon tree DSpark | 120.35 | 85.52 | 11.693 | 96/138 | 64/64 |
| Cold 4K handoff | 94.24 | 59.75 | 16.736 | — | 64/64 |

Prose has 18 inputs. Fresh Rust and both DSpark cases use the same 32-token function prefix and CPU prefill. The warm edit reuses a 512-row resident anchor and replaces an 18-token suffix with that prefix. The cold case uses an empty cache, CPU ubatches of 256 or one resident prompt. Average prefill took 16.4121 s on CPU and 4.0393 s on Metal.

Both tree runs committed 65 steps per arm. All other runs committed 64. The two CPU Rust rates were 61.15 and 123.47 tok/s. Both count. MiniCPM5-15B-A2.5B-DSpark runs with SAM disabled. The Metal target caps neural verification at eight rows, falling to four after a single committed row. Exact copies keep the wider budget. Both speculative paths reproduced their respective plain Rust streams. CPU and Metal can diverge on other inputs. This comparison does not establish independent numerical accuracy.

## Routed branch

[Gate](https://github.com/oxstack/oxe/blob/e99a477c2d1e106120f5586435143fbda2027e5d/crates/metal/tests/mini_gate.py) on the single-pass packed kernels before the final attention and residual edits. Each timed point uses the median of nine GPU durations after warmup, including routing and combine. Divide unique packed expert bytes by duration for effective GB/s. Real weights, deterministic activations. All 32 layer and width combinations replayed bitwise, including deliberately skewed wide panels. The gate returned NO-GO below 140 GB/s.

| T | L12 Q4_K experts | ms | GB/s | L1 Q6_K experts | ms | GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 0.205 | 138.2 | 16 | 0.219 | 149.1 |
| 2 | 32 | 0.377 | 150.2 | 31 | 0.384 | 164.9 |
| 4 | 52 | 0.593 | 155.1 | 58 | 0.658 | 179.7 |
| 8 | 73 | 0.882 | 146.4 | 90 | 1.020 | 180.0 |
| 16 | 96 | 1.606 | 105.8 | 125 | 1.639 | 155.5 |

## Exactness and remaining work

The release driver checked all vocabulary logits, five feature taps, committed KV, greedy IDs and both top scores across widths 1–16. It exercised slot replacement, tree siblings, partial commit, snapshot restore and a 16-row continuation after 255 resident rows. A separate byte comparison against the base covered all logits and taps for 16 sequential inputs plus the serialized state after those inputs. All matched. The projection probe replayed all 12 matrices at widths 1–16. The driver also passed with verification batching disabled. The layer 12 routed prompt probe at 129 rows produced the same output hash before and after the SwiGLU fusion.

An early implementation that fetched all Q4_K metadata into registers took 19.16 ms at 4K. The measured build decodes two channels per packed scale word. A one-threadgroup-per-query prototype that kept all scores on chip took 18.85 ms. The measured path keeps the original softmax reduction order, shares each key across eight queries and stages softmax rows up to 4,352 positions on chip. It still allocates global scores. Online split attention would change reduction order and needs a separate numerical audit. Resident draft execution, direct GPU tap consumption and fresh independent FP32 and llama.cpp comparisons remain open.

## Reproduction

Use the release examples on Apple Silicon with the target and sidecar file names supplied in shell variables.

```sh
cargo build --locked --release -p oxe-metal --example mini_decode --example metal_moe
export OXE_MINI_METAL_DECODE=on OXE_MINI_METAL_VERIFY=on
target/release/examples/mini_decode "$MODEL" "$DSPARK"
OXE_METAL_RESIDENT_PROFILE=wall target/release/examples/mini_decode "$MODEL" --profile
OXE_METAL_RESIDENT_PROFILE=wall target/release/examples/mini_decode "$MODEL" --profile512
target/release/examples/metal_moe "$MODEL"
python3 crates/metal/tests/mini_gate.py "$MODEL" target/release/examples/metal_moe
```
