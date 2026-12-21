# MiniCPM5 resident decode on Apple M4 Pro

[Measured implementation](https://github.com/oxstack/oxe/commit/ba39cc31bfbfeee1ad5bd9afb5ce1c598c651001) · [initial attention profile](https://github.com/oxstack/oxe/commit/4461d2494acd1609f39e21dc61efc5e825b6ff56)

**Keep decode and batched verification opt-in.** On Apple M4 Pro with 48 GiB, MiniCPM5-15B-A2.5B-Q4_K_M benefited most from resident cold prefill. CPU decode still won. Same-backend verification replayed exactly. CPU and Metal produced different greedy continuations on some prompts.

## End-to-end ABBA

The [driver](https://github.com/oxstack/oxe/blob/ba39cc31bfbfeee1ad5bd9afb5ce1c598c651001/crates/metal/examples/mini_decode.rs) runs CPU, Metal, Metal, CPU for each case. Eight CPU workers, 4,352-position FP16 KV, 16 verification lanes, strict greedy, loaded weights, fresh engine per arm. Rates divide all committed steps by total decode wall time across both runs. Decode starts with the prefill winner as input. Stop after at least 64 steps and charge the complete final burst. Compare the first 64 next-token IDs. Times include target work, draft work where applicable, synchronization and commit. They exclude loading, pipeline compilation, tokenization and prefill.

| Workload | CPU tok/s | ms/token | accepted/drafted | Metal tok/s | ms/token | accepted/drafted | Equal IDs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 119.39 | 8.376 | — | 59.08 | 16.925 | — | 19/64 |
| Fresh Rust | 88.39 | 11.314 | — | 58.53 | 17.084 | — | 64/64 |
| Warm edit | 106.83 | 9.361 | — | 56.90 | 17.573 | — | 29/64 |
| Linear DSpark | 107.25 | 9.324 | 94/142 | 68.17 | 14.670 | 92/160 | 64/64 |
| Tree DSpark | 132.66 | 7.538 | 98/152 | 74.58 | 13.409 | 98/144 | 64/64 |
| 4K handoff | 88.84 | 11.257 | — | 48.15 | 20.768 | — | 64/64 |

The CPU runs varied most on fresh Rust (121.58 and 69.43 tok/s) and linear DSpark (91.72 and 129.13 tok/s). Both observations count. Each tree arm committed 130 tokens across the two runs. All other arms committed 128.

Prose uses 18 prompt tokens. Fresh Rust and both DSpark cases use the same 32-token function prefix. Short inputs use the same CPU prefill schedule. Warm edit reuses 512 resident prompt rows on both arms, discards an 18-token suffix and prefills the 32-token replacement. The cold case starts from empty KV and uses exactly 4,096 input tokens. CPU uses 256-row ubatches. Metal submits the resident prompt directly into the same KV mapping that decode reads.

Cold prefill averaged 16.052 s (255.2 tok/s) on CPU and 4.121 s (993.9 tok/s) on Metal. No KV export or re-import occurs at handoff. The first CPU and Metal differences occurred at step 13 on prose and step 30 on warm edit. Later positions compare independently generated sequences.

MiniCPM5-15B-A2.5B-DSpark runs with SAM disabled to measure neural proposals. The linear arm disables tree selection. The tree arm uses Horizon. The driver counts accepted and drafted tokens from DSpark statistics.

## Where the 4K decode time went

The normal step has one command buffer and one completion wait. The phase run uses Metal stage timestamp counters with GPU events ordering 169 compute passes inside that same submission. Each column averages steps 9–32 after a 4,096-token prompt. All values are milliseconds per committed token. Profiling introduces pass boundaries, so measure wall time separately with the normal encoder.

| GPU counter | Initial | Optimized |
|---|---:|---:|
| Q/K/V and attention gate | 3.7088 | 3.6777 |
| GQA scores, softmax and V reduction | 16.5121 | 2.6255 |
| Output projection | 1.2017 | 1.1979 |
| Dense FFN, layer 0 | 0.2427 | 0.2249 |
| Shared FFN | 1.9665 | 1.6745 |
| Routed FFN | 5.9965 | 6.0291 |
| Final norm and head | 0.9082 | 0.9091 |
| Other kernels | 0.1226 | 0.1090 |
| GPU interval outside counters | 1.6695 | 1.6990 |
| GPU total with counters | 32.3286 | 18.1466 |

| Normal submission | Initial | Optimized |
|---|---:|---:|
| Host encoding | 0.0988 | 0.0900 |
| Command buffer commit | 0.0017 | 0.0031 |
| Completion wait including GPU work | 31.6271 | 17.6313 |
| Remaining host work | 0.2195 | 0.0914 |
| Step wall | 31.9470 | 17.8159 |
| GPU execution | 30.4685 | 16.3607 |
| Wall less GPU | 1.4785 | 1.4552 |

The completion wait overlaps GPU execution. Only the first four rows of the second table add up to wall time. There is no per-layer host synchronization. Even after optimizing attention, the routed FFN and attention projections alone consume more than the entire 10 ms budget for 100 tok/s.

The two normal profile runs imply 31.3 and 56.1 tok/s for their 24-step windows. The longer ABBA measurements above use independent runs and include the first steps.

The old attention dispatch scheduled one SIMD group per query and key position and another per query and V channel. Four adjacent query heads now share each K load. The softmax reduction uses 128 threads, and each V group handles four channels across four queries. Contiguous prefix reads use four positions at a time. The provisional tail gathers only ancestors in the same logical order. This keeps sibling slots out of the softmax and the FP32 reduction. The single-row shared and dense paths also fuse both input projections and SwiGLU.

## Routed bandwidth

The [gate](https://github.com/oxstack/oxe/blob/ba39cc31bfbfeee1ad5bd9afb5ce1c598c651001/crates/metal/tests/mini_gate.py) reports logical unique packed expert bytes divided by GPU duration, including router and combine. These are effective GB/s. Each shown point uses the median of nine timed submissions after warmup, with deterministic activations and real weights.

| T | L12 Q4_K experts | ms | GB/s | L1 Q6_K experts | ms | GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 0.218 | 130.1 | 16 | 0.228 | 143.1 |
| 2 | 32 | 0.410 | 138.2 | 31 | 0.407 | 155.2 |
| 4 | 52 | 0.636 | 144.6 | 58 | 0.698 | 169.4 |
| 8 | 73 | 0.969 | 133.3 | 90 | 1.079 | 170.2 |
| 16 | 96 | 1.684 | 100.9 | 125 | 1.725 | 147.8 |

The standalone T=1 Q6_K vocabulary head measured 177.9 GB/s over 18 dispatches in one submission. The routed gate returned NO-GO because some timed points fell below 140 GB/s. Neither probe establishes sustained 180–235 GB/s.

The previous narrow probe already used register reductions. Its Q4_K down projection moves 144 bytes per 256 weights versus 210 for Q6_K, with scale and minimum decoding on top of the dot products. The whole branch also includes two Q4_K input projections for both variants. The new small-width path loads two adjacent packed rows per lane with `uint4`, shares activation reads, and uses four SIMD groups per routed threadgroup. The router writes exact indirect dispatch dimensions. A 16-occurrence panel removes the second weight pass for popular experts. Wide panels still do more FP32 arithmetic per byte, even when reading a weight only once.

## Strict checks and numerical quality

* Sequential Metal steps and every width 1–16 matched bit for bit on all 130,560 logits per row, all five 2,048-channel feature taps and serialized committed KV. The driver also checks a noncontiguous tree path, rejected siblings, snapshot restore, copy verification, partial commit and a 16-row continuation from a 255-token resident prefix.
* The [server with the 16-lane limit](https://github.com/oxstack/oxe/commit/a2b89d8ed89261c516ed5029d1cf77aa68c9e4ac) passed disk StateStore replay and the paired Horizon audit with DSpark and SAM enabled. For each of code, JSON, prose and edit prompts, both schedules reproduced 96 full logit rows and the greedy stream from plain Metal. The first edit audit exposed an oversized proposal. The server now reserves one of 16 rows for the root and caps proposals at 15.
* An independent [teacher-forcing comparison](https://github.com/oxstack/oxe/blob/ba39cc31bfbfeee1ad5bd9afb5ce1c598c651001/tools/lab/macos/metal_reference.cpp) used the synthetic prefix of IDs 1 through 128 and forced the Metal continuation. The table averages KL in nats over 64 finite full-vocabulary rows including the prefill row. It measures this fixture only. The FP32 reference reads original GGUF rows with FP32 shadow KV. [llama.cpp Metal](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) used GPU layer offload.

| Reference → candidate | Mean KL | Top-1 |
|---|---:|---:|
| FP32 → Metal | 0.002458 | 64/64 |
| FP32 → CPU | 0.050897 | 63/64 |
| llama.cpp Metal → Metal | 0.009716 | 63/64 |
| llama.cpp Metal → CPU | 0.037270 | 62/64 |

## Reproduction

Set `MODEL` and `DRAFT` to the target and DSpark GGUFs. Use the same compiler settings on both arms. The [reference procedure](V071-APPLE-M4-PRO-METAL-Cold prefill averaged 16.052 s (255.2 tok/s) on CPU and 4.121 s (993.9 tok/s) on Metal. No KV export or re-import occurs at handoff. The first CPU and Metal differences occurred at step 13 on prose and step 30 on warm edit. Later positions compare independently generated sequences.-WAVE4.md#reproduction) also uses the decode switches below.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_INCREMENTAL=0
export OXE_MINI_METAL_DECODE=on OXE_MINI_METAL_VERIFY=on
cargo build --release --locked -p oxe-metal --examples
bin=target/release/examples
"$bin/mini_decode" "$MODEL" "$DRAFT"
OXE_MINI_METAL_VERIFY=off "$bin/mini_decode" "$MODEL"
OXE_METAL_RESIDENT_PROFILE=wall "$bin/mini_decode" "$MODEL" --profile
OXE_METAL_RESIDENT_PROFILE=decode "$bin/mini_decode" "$MODEL" --profile
"$bin/metal_moe" "$MODEL"
python3 -B crates/metal/tests/mini_gate.py "$MODEL" "$bin/metal_moe"
export OXE_TEST_MODEL="$MODEL" OXE_TEST_DRAFT="$DRAFT" OXE_DSPARK_TREE=1
cargo test --locked -p server --lib -- --ignored mini_metal_state_store_replay horizon_paired_minicpm5 --test-threads=1
```
