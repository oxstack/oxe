# Wave 3A · Qwen4 Metal decode on M4 Pro

16 December 2026 · [Measurements and hashes](V090-WAVE3A-M4-PRO-METAL-CEILING.json) · [Code](https://github.com/oxstack/oxe/commit/58817ffad293ae60a4aa4e15f1fbd216fedbcf7b) · [Wave 2A](V090-WAVE2A-M4-PRO-SINGLE-CB-DECODE.md)

**Keep the Metal step opt-in at every width.** The larger verification windows benefited most from sharing activations and dispatching only active experts. The existing CPU-expert policy remains the default.

## End-to-end results

Apple M4 Pro, 48 GiB, macOS 27.2.1, Qwen4-35B-A3B UD-Q4_K_S with resident R4 experts and Q8 K/V. All rates are tokens per second. The [default control](https://github.com/oxstack/oxe/blob/27770e6658aadafbb9cb1ea6dc3c7518c7d594e2/docs/lab-notes/V090-M4-PRO-METAL-RESIDENT-DECODE.json) and Wave 2A columns are historical.

| Strict workload | Default | Wave 2A | Wave 3A |
|---|---:|---:|---:|
| Prose decode, 44 → 128 | 68.23 | 31.39 | 41.76 |
| Warm edit decode, 985 → 192 | 158.79 | 38.78 | 82.95 |
| Warm whole-prompt prefill, 4096 → 1 | 683.44 | 673.71 | 673.82 |

The measurements predate the integration of #243, #244 and #246 into this branch. The pinned Rust 1.100.1 release build used the Flash server with eight decode and eight batch threads, context 18,432, ubatch 2,048, native MTP depth three and SAM. Three fresh speculative processes each ran 4K, 16K, prose, code, edit, warm edit and seeded sampling in order. Only warm edit reused KV, with 985 cached input tokens. A separate process measured four 4096-token prefills with reuse disabled and discarded the first. Prefill code is unchanged. The plain control disabled speculation in a separate process. Its prose and warm edit rates were 20.06 and 18.54 tok/s.

The improvement was workload dependent. Uncached edit declined from 54.35 to 52.07 tok/s. Seeded sampling declined from 24.92 to 22.22 tok/s and was measured separately from the exact greedy checks. Median peak RSS rose from 16.40 to 16.83 GiB. These are whole-process comparisons across runs. The only new per-context Metal scratch allocation in the normal step is the 24-byte indirect grid.

## GPU profile in milliseconds per target call

Run with `OXE_METAL_QWEN_STEP=1 OXE_METAL_STEP_PROFILE=1` and Metal auto. Each pair compares the [Wave 2A kernels](https://github.com/oxstack/oxe/commit/25111c73e0848dd9cbd851438b33bc41034ad5d6) with the Wave 3A kernels. Each column is one verification call at that width. A draft can be rejected, so dividing by width does not give delivered token latency.

| Median, ms | T1 before | T1 after | T4 before | T4 after | T8 before | T8 after |
|---|---:|---:|---:|---:|---:|---:|
| GPU command buffer | 33.813 | 28.756 | 65.731 | 39.430 | 105.899 | 64.799 |
| Host wall including GPU | 35.707 | 30.905 | 74.332 | 48.547 | 115.080 | 73.700 |
| Wall less GPU | 1.896 | 2.064 | 8.611 | 9.102 | 9.022 | 9.061 |
| Host IQ4_NL gather | 0.037 | 0.042 | 0.048 | 0.043 | 0.070 | 0.072 |
| Dense projections | 10.347 | 10.074 | 26.162 | 10.686 | 43.556 | 19.811 |
| Hyperconnections | 7.666 | 6.693 | 10.403 | 9.481 | 13.834 | 13.180 |
| PLE GPU | 0.213 | 0.242 | 0.302 | 0.279 | 0.513 | 0.493 |
| GDN | 1.234 | 1.032 | 1.119 | 0.963 | 1.272 | 1.227 |
| QSA | 1.543 | 1.550 | 1.571 | 1.504 | 1.604 | 1.620 |
| Router and compaction | 1.451 | 0.981 | 1.537 | 0.941 | 1.672 | 1.175 |
| Routed gate/up | 7.725 | 5.463 | 16.215 | 9.746 | 25.820 | 17.883 |
| Routed down and combine | 3.263 | 3.257 | 10.320 | 5.635 | 17.799 | 9.865 |
| Shared expert | 7.863 | 5.342 | 10.421 | 9.710 | 12.696 | 17.069 |
| Q6_K head | 2.961 | 2.318 | 5.379 | 3.167 | 11.867 | 4.982 |
| Argmax | 0.279 | 0.290 | 0.232 | 0.270 | 0.231 | 0.246 |

The probe records Metal timestamp counters at the beginning and end of each compute encoder and sums intervals by stage. Command-buffer time uses GPUStartTime and GPUEndTime. **Encoder intervals overlap and include waits.** The shared expert interval in particular can overlap routed work. The stage rows cannot be summed to obtain GPU time or interpreted as isolated shader execution times. Profiling off retains one serial encoder, one command buffer and one completion wait.

To reproduce the encoder breakdown on an Apple Silicon host with a fully resident model and the production ggml build, set `OXE_MODEL_QWEN4` to shard one and run the live test. The log contains one `metal_step_ms` record per target call. Native server draft calls emit separate `metal_step_mtp_ms` observations.

```sh
OXE_METAL=auto OXE_METAL_QWEN_STEP=1 OXE_METAL_STEP_PROFILE=1 \
OMP_NUM_THREADS=8 KMP_BLOCKTIME=0 \
cargo +1.100.1 test --locked --release -p server --lib --features flash \
  native_metal_window_rejection_replays_full_logits -- --ignored --nocapture
```

The fixed-input comparison used the live `native_metal_window_rejection_replays_full_logits` test, prompt IDs 42 through 195 and continuation 196 through 220. A local timing harness linked each Objective-C++ version into the same release test driver. Width one uses the 24 successive calls after the first token. At widths four and eight the harness repeated the first verification from the restored checkpoint six times before commit and discarded the first call. Those calls include reimporting the state. Their host gather is a single observation per width because the harness repeats the GPU entry after gathering. Wall less GPU includes host preparation, queueing and completion. The host IQ4_NL row conversion is outside that interval. Some compilation overlapped the diagnostic runs. The separate throughput series disables the probe.

The dense row includes GDN QKV, Z and output and QSA Q, K, V and output. GDN includes convolution, gates, normalization, history and recurrence. QSA includes the indexer, RoPE, cache writes and attention. This short prompt does not exercise long-context sparse scoring. The down interval includes the fused width-one residual or the later combine at wider widths.

## What changed

- Q8_0 projections compute four adjacent outputs per SIMD group through width four and two thereafter. A width-two specialization avoids unused lanes on common prose calls. The kernels keep the same K traversal, half conversion and FP32 reduction order. A four-output tile at width eight made the dense interval longer, so wide calls use two outputs.
- Router compaction uses SIMD prefix sums. The GPU writes two indirect grids in 24 bytes. Their Y dimension counts distinct active experts across all rows. Q4_K and IQ4_NL gate/up and Q5_K down reuse an activation across two channels and process four matching routes at a time. An expert with more routes rereads fragments for the next four. Width one retains its fused down path.
- Q6_K computes two vocabulary outputs per group through width eight. A 25-row specialization lets all rows share each head fragment even above width 13. Wave 2A ran two vocabulary tiles at width 25. A single logical traversal does not guarantee a single physical DRAM read.

## Interpreting the ceiling

The checked tensor dimensions imply about **3.00 GB of logical weights** for one token. The Q8_0 dense matrices alone use 1,359,216,640 bytes. Hyperconnections use 364 MB, shared projections 134 MB, routed weights 598–608 MB, the Q6_K head 417 MB, FP32 routers 84 MB and BF16 PLE projections 42 MB. This counts one traversal per active matrix. It omits state, cache traffic and small parameters. At the proposed 273 GB/s and 75% efficiency this works out to about 14.7 ms before other work. This estimate does not measure DRAM bandwidth.

A separate profiled HTTP sequence ran prose, edit and warm edit. Native draft observations across these three requests had medians of 1.52 ms before and 1.29 ms after. The timer covers the server's draft cost observations and excludes separate catch-up and checkpoint work. In the final warm request the two traces verified 201 rows in 12 and 11 calls respectively. Both reached width 25 and neither logged a neural draft observation during that suffix. The suffix is inferred from generated tokens minus the initial token and accepted drafts, checked against the reported draft count.

The warm request spent 2.936 s and 2.050 s in GPU command buffers respectively. Dense projections fell from 950 to 544 ms, routed gate/up from 832 to 560 ms and routed down plus combine from 532 to 309 ms. The head still took 259 and 252 ms. The instrumented runs also spent 0.227 and 2.657 s outside the step wall timer. This unassigned time makes it unsafe to attribute the end-to-end gap solely to GPU work or to extrapolate tokens per second from the traces.

The current R8 Q6_K layout packs the low four bits together and stores the high two separately. A high-four-bit screen would need both streams or a different packing. The verifier also publishes full logits for replay and sampling. This experiment retains every logit. It adds no high-plane certificate, tree pruning, GPU blk.40 or explicit concurrent encoder. The linear verifier already avoids siblings that would switch backend arithmetic. Shared and routed work share scratch buffers, so concurrent dispatch would need independent lifetimes and explicit dependencies.

## Correctness and resources

- Greedy token-ID and UTF-8 SHA-256 matched plain Metal on 18/18 requests. The 154-token cold replay matched 3/3. Seeded sampling was outside the greedy comparison.
- The checkpoint test passed with and without profiling. It compared every finite logit to sequential decoding at widths 2–25, then rewound full commits and compared the recurrent bytes and next logits to direct partial commits. The standalone Metal test passed 25 recurrence widths, seven QSA contexts and shrinking grids of 200, 37 and eight active experts.
- Median peak process RSS was 16.83 GiB. All three idle CPU measurements were 0.00% over three seconds after two seconds of settling. The last ten of 14 repeated uncached 44 → 12 calls changed RSS by +2.53 MiB, with Mach ports stable at 108. Process metrics cannot establish zero Metal leaks or measure all unified memory.

### Numerical checks

The [teacher-forced protocol](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md) covers 64 × 248,320 finite logits after a 5,548-token prompt. The first row comes from prefill and the next 63 use incremental decoding. KL is the mean in nats from the reference to the Metal step.

| Reference | Top-1 / 64 | Mean KL | Maximum absolute error |
|---|---:|---:|---:|
| Independent FP32 | 63 | 0.00309866 | 4.345611 |
| llama.cpp Metal | 64 | 0.00199689 | 3.364222 |
