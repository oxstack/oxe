# Wave M4 on Apple M4 Pro

20 December 2026 · macOS 27.3 arm64 · 48 GiB unified memory · Qwen4-35B-A3B UD-Q4_K_S · [measurements and returned IDs](QWEN4-M4-WAVE-M4-SCHEDULE-INVARIANT.json)

**32/32 generated ID arrays matched within Q8 self.** Greedy and temperature 0.6 with seed 42 each contributed 16 comparisons against the 4,096-row Q8 control. All 24 captured final prompt logit arrays contained finite, byte-identical FP32 values across 248,320 entries (maximum 0 ULP). The other eight requests checked generated IDs only. Per mode the count is two segmented cold prompts, three ladder requests at each budget and eight combined requests including the five standard cases.

**Keep the switch off by default.** All four long workloads and 4K changed IDs versus original all-off in both modes. Prose, code and both short edits retained the original IDs. The Q8-disabled M3 rerun reproduced four failures in its 20 segment and combined comparisons, at 20,480 and the 15,000 edit in each mode. Relative to the corresponding M3 schedule, 4K throughput fell 7.21% greedy and 7.60% sampled. The 1–2% overhead goal failed. These runs do not establish accuracy against independent FP32 or llama.cpp references, bit equality at every decode step, or equality for arbitrary splits or sampling seeds. This experiment does not clear the strict release gate.

## Where the rounding changed

The [Wave M3 experiment](QWEN4-M4-WAVE-M3-LONG-CHAIN-LADDER.md) mixed projected FP16 K/V in the current chunk with Q8 reconstructions for earlier chunks. With `OXE_METAL_KV_Q8_SELF=1`, the current row uses the selected signed byte converted to half and multiplied by the stored half scale, exactly like `qsa_prefix`. This reuses the quantizer's result in registers. The Metal test compares the fused result with an independent dispatch over cache memory and checks the cache bytes against the original writer. Step attention already reads Q8.

**Q8 alone failed.** A two-output greedy diagnostic on 16,456 tokens gave the following results. The first two schedules used CPU SGEMM for recurrent Z on long chunks. All three used Metal for the 72-row tail.

| Rows before tail | First two IDs | Different prompt logits vs 4,096 | Maximum absolute delta | Maximum ULP distance |
|---|---|---:|---:|---:|
| 4 × 4,096 | 760, 6813 | 0 | 0 | 0 |
| 1 × 16,384 | 760, 6813 | 0 | 0 | 0 |
| 32 × 512 | 2324, 6813 | 248,320 | 5.314229607582092 | 2,152,832,956 |

For eligible layers at 768 rows and above, `gate_rows` expands Q8 weights to FP32 and Accelerate multiplies them by FP32 activations. Below 768 rows, Metal rounds both operands to half before FP32 accumulation. Moving the same rows across this threshold changes the inputs to the recurrent output gate. We kept Z on Metal for every resident width under the switch. The 4,096-row control then matched the earlier ladder byte for byte. Its prompt-logit SHA-256 changed from `3172452531d73d3d98e22c9c0a895157149918ff8e28ff09c3bee8b0cc030264` to `8d46ecfea7440ca854245e6795670b780edd12da8053698905f5b6c48d08d2d1`. ULP distance uses ordered FP32 encodings with ±0 coalesced. Large distances include sign crossings.

The sparse selector emits the chosen pools in position order and breaks ties by position. QSA reduces 32 selected keys at a time per query, independent of prompt width. GDN WY groups eight rows per block. The measured splits align to eight rows. An arbitrary split inside a block can change the triangular solve and state update order. These results cover the recorded schedules only.

## Controls and scope

* **All off** uses the original projected current rows, the width-dependent Z path and the original continuation graph.
* **Q8 control** enables only the new switch. It admits resident continuations within the existing 35 GiB working-set gate. Both long prompts start with 4,096-row submissions and continue on Metal. The initial 16,456 rows end with 72 and the 20,480 rows use five full submissions.
* **Segment** adds the M3 segment switch. The first 16,384 rows precede 72 or 4,096 rows. **Both** adds a 768 MiB ladder. On cacheable long requests its 512-row captures take precedence over segmentation. **Ladder** uses the ladder alone at 768 MiB and **default** uses 256 MiB. All these schedules use Q8 unless explicitly marked off.

Each edit changes one ID cumulatively in the same 16,456-token prompt. The 768 MiB ladder retained 11,776 and 14,848 rows. The smaller FIFO retained only the latter useful checkpoint. Times measure HTTP request to first content. Prompt rates use the server timer. Each cell is one observation. OS file caches, thermals and clocks were uncontrolled.

For the tables below, M3 and M4 use segmentation on the cold long cases and both switches on the edits and standard cases. M3 disables Q8 self. M4 enables it. Both columns were measured again with the same instrumented executable. Positive TTFT deltas mean slower. The speed ratios divide control TTFT by M4 TTFT. Rates use whole-prompt prefill for 16,456, 20,480 and 4K and decode for the remaining rows. The short edit and warm replay each have 985 input tokens, prose has 44 and code has 53. Long edit labels give the changed index. These timings describe different arithmetic across the original and new controls.

## Greedy

| Case | All off ms | M3 ms | Q8 control ms | M4 ms | vs all off | vs Q8 control | TTFT Δ vs M3 | M4 IDs equal all off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16456 | 33,824.83 | 25,001.21 | 25,711.74 | 25,466.99 | 1.33× | 1.01× | +1.86% | No |
| 20480 | 45,315.94 | 31,542.15 | 32,034.59 | 32,113.54 | 1.41× | 1.00× | +1.81% | No |
| 12200 | 32,656.55 | 9,347.53 | 25,748.63 | 9,353.42 | 3.49× | 2.75× | +0.06% | No |
| 15000 | 33,410.28 | 3,403.65 | 25,706.42 | 3,398.61 | 9.83× | 7.56× | -0.15% | No |

| Case | All off tok/s | M3 tok/s | Q8 control tok/s | M4 tok/s | Rate Δ vs M3 | Output IDs off / M4 |
|---|---:|---:|---:|---:|---:|---:|
| 16456 | 486.54 | 658.28 | 640.07 | 646.24 | -1.83% | 8 / 5 |
| 20480 | 451.97 | 649.58 | 639.36 | 637.88 | -1.80% | 16 / 16 |
| 4k | 695.87 | 677.23 | 625.58 | 628.39 | -7.21% | 64 / 64 |
| prose | 66.09 | 66.47 | 66.42 | 66.98 | +0.77% | 128 / 128 |
| code | 71.61 | 71.26 | 70.85 | 71.40 | +0.19% | 160 / 160 |
| edit | 108.12 | 107.59 | 101.99 | 119.09 | +10.69% | 192 / 192 |
| warm | 144.47 | 144.13 | 144.32 | 143.89 | -0.17% | 192 / 192 |

## Temperature 0.6, seed 42

| Case | All off ms | M3 ms | Q8 control ms | M4 ms | vs all off | vs Q8 control | TTFT Δ vs M3 | M4 IDs equal all off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16456 | 33,322.61 | 24,420.35 | 25,954.61 | 25,550.97 | 1.30× | 1.02× | +4.63% | No |
| 20480 | 46,114.50 | 30,271.95 | 32,044.71 | 32,367.23 | 1.42× | 0.99× | +6.92% | No |
| 12200 | 32,710.61 | 9,348.01 | 25,714.92 | 9,669.69 | 3.38× | 2.66× | +3.44% | No |
| 15000 | 33,558.11 | 3,398.48 | 25,711.06 | 3,411.46 | 9.84× | 7.54× | +0.38% | No |

| Case | All off tok/s | M3 tok/s | Q8 control tok/s | M4 tok/s | Rate Δ vs M3 | Output IDs off / M4 |
|---|---:|---:|---:|---:|---:|---:|
| 16456 | 493.88 | 673.93 | 634.08 | 644.12 | -4.42% | 8 / 5 |
| 20480 | 444.14 | 676.82 | 639.17 | 633.01 | -6.47% | 16 / 16 |
| 4k | 698.19 | 679.56 | 657.24 | 627.90 | -7.60% | 64 / 64 |
| prose | 68.39 | 68.51 | 69.09 | 68.78 | +0.39% | 128 / 128 |
| code | 67.45 | 68.93 | 66.85 | 68.46 | -0.68% | 160 / 160 |
| edit | 100.91 | 92.31 | 102.93 | 100.69 | +9.07% | 192 / 192 |
| warm | 131.57 | 102.09 | 131.62 | 131.25 | +28.56% | 192 / 192 |

## Peak process RSS in GiB

| Schedule | Q8 off greedy | Q8 on greedy | Q8 off seed 42 | Q8 on seed 42 |
|---|---:|---:|---:|---:|
| off | 16.607 | 13.443 | 16.814 | 13.470 |
| segment | 6.185 | 6.214 | 6.685 | 6.165 |
| ladder | — | 4.932 | — | 4.931 |
| both | 14.149 | 14.039 | 14.126 | 14.005 |
| default | — | 4.446 | — | 4.433 |

RSS uses wait4 and excludes some GPU memory. Compare within the same schedule. The arms cover different requests. The dash denotes an omitted run.

## Reproduce

Stacked on [M3 at 3df8a8d6](https://github.com/oxstack/oxe/commit/3df8a8d6e30c1e443aeab37005a6c518b3620c2e). Use Rust 1.100.1, the production ggml archive, the local v0.5.18 source tag and APFS clones of both local shards and the R4 sidecar in an isolated directory. No draft weights are needed. Use a disposable checkout for the [logit capture patch](../../tools/lab/m4-night/wave_m4_logits.patch). It writes the last non-quiet prefill row to the harness's temporary HOME and adds about 970 KiB of file output per measured long or 4K request. Keep that build isolated from normal serving. The timed instrumented binary had SHA-256 `01bf6dd8a8263b6a26749f5d7d45e871260048af7575244b48d52a84ea8c4900`. The patch reproduces the diagnostic with formatting changes.

Set MODEL to the isolated first shard and OUT to an empty directory. Run from the repository root.

```sh
git apply tools/lab/m4-night/wave_m4_logits.patch
cargo +1.100.1 build --locked --release -p server --features m3-lab --bin oxe-server
lab=tools/lab/m4-night
bin=target/release/oxe-server
OXE_METAL_KV_Q8_SELF=1 python3 "$lab/wave_m3.py" "$bin" "$MODEL" "$OUT/results"
python3 "$lab/wave_m4_check.py" "$OUT/results"
OXE_METAL_KV_Q8_SELF=0 python3 "$lab/wave_m3.py" "$bin" "$MODEL" "$OUT/base" --arms off segment both
```

The last invocation reports M3 mismatches with a nonzero exit after saving results. In the JSON, `results` uses Q8 self and `base` disables it. Within each group the `off` arm disables segmentation and ladder. Logit distances and ID equality use that group's own control at the same temperature. Each chain triple gives row count, absolute base and GPU milliseconds. The full matrix used fresh processes per arm, loopback, isolated HOME and XDG cache, 21,504 context, reasoning and idle reprefill off, native MTP, all 256 experts per layer, six seconds after preparing prompts, and at most 16 generated IDs per long case. No baseline mismatches were filtered.

## ANE feasibility

The local 764 MiB Qwen4 DFlash2 BF16 file was present. The existing `apple_draft_ffn` loader in `crates/model/src/dflash.rs` constructs Core ML feed-forward blocks. `Resident::run` in `crates/oxe-ane/src/macos.rs` borrows its buffers exclusively for a synchronous prediction. The server observes the chosen target token before preparing the draft. Running the same draft during that token's argmax requires a provisional input and a cancellation or discard path for wrong guesses, including draft state. M3 admission also excludes DFlash2. This requires separate implementation and validation. No ANE switch was added and no overlap speedup was measured.
