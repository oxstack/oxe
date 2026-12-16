# Qwen4 single-command-buffer decode on M4 Pro

16 December 2026 · [Raw timings and hashes](V090-WAVE2A-M4-PRO-SINGLE-CB-DECODE.json) · [Implementation](https://github.com/oxstack/oxe/commit/663cd063c9bde7824f80b742153b95d53f8564d8) · [Track 1](V090-M4-PRO-METAL-RESIDENT-DECODE.md)

**Keep every width off by default.** The linear Metal step removes the 40 host handoffs, but generation still misses both Track 1 medians. Set `OXE_METAL_QWEN_STEP=1` before launch to reproduce the experiment. Leave `OXE_METAL_QWEN_WINDOW` unset.

| Strict workload (tok/s) | Track 1 guarded | Wave 2A preview |
|---|---:|---:|
| Prose, 44 → 128 | 68.23 | 31.39 |
| Warm edit, 985 → 192 | 158.79 | 38.78 |
| Warm whole-prompt prefill, 4,096 → 1 | 683.44 | 673.71 |

Apple M4 Pro, 48 GiB, macOS 27.2.1, Qwen4-35B-A3B UD-Q4_K_S, fully resident R4 experts, Q8 K/V. The control column uses [Track 1 measurements](https://github.com/oxstack/oxe/blob/27770e6658aadafbb9cb1ea6dc3c7518c7d594e2/docs/lab-notes/V090-M4-PRO-METAL-RESIDENT-DECODE.json). The preview was measured on the Track 1 branch before rebasing onto the merged #240 and #242. It used the same token arrays, Flash server, 8 decode and 8 batch threads, context 18,432, ubatch 2,048, native MTP depth three and SAM. Each of three fresh processes ran 4K, 16K, prose, code, edit, warm edit and seeded sampling. Only the warm edit reused KV. The separate 4K series disabled reuse and discarded the first of four calls. Local compilation overlapped portions of the HTTP series. Treat these as preview measurements. The subsequent checkpoint bank and detach guards and test instrumentation were outside the measured hot path.

## What runs on Metal

The host gathers sparse IQ4_NL token and PLE rows, validates weight views and encodes one command buffer for 30 GDN and 10 QSA layers, the output hyperconnection, full Q6_K head, argmax and next-candidate scores. One completion wait follows submission. The CPU consumes winners, selected logits or full distributions and hidden rows as requested. Native blk.40 stays on its existing path. Native draft trees retain the contiguous linear prefix for this experiment.

The encoder caches pipelines and bindings per device or context. It specializes dense work for widths 1, 2–4, 5–8 and 9–25, using up to 13 rows per tile. The GPU selects eight router logits with lower-ID ties, compacts expert routes and reuses weight fragments over up to eight matching lanes. Width one fuses routed down with the shared output and four residual streams. Wider windows use a separate combine. Shared and routed kernels run serially. Long-context QSA selects exactly 512 complete pools plus the causal tail. Short contexts skip scoring.

Two record banks retain convolution inputs, keys, rounded deltas and gates. Acceptance publishes a length. The next invocation replays that prefix into the GPU base and evaluates the next window without snapshotting the full state. Host checkpoints and backend transitions materialize the accepted state. Contexts above 65,536 tokens, paged or Q4 V caches, DFlash taps, tree verification and relaxed acceptance stay on the previous graph. The experiment has a distinct cache tag.

## Correctness and resources

- Greedy token IDs and UTF-8 SHA-256 matched plain Metal on 18/18 requests. The 154-token cold replay matched 3/3 times. Sampling throughput is descriptive only. The Leviathan rejection test passed.
- The live 154-token checkpoint test confirmed all 25 Metal widths. Widths 2–25 matched the finite sequential logits on every row. Committing all rows then rewinding to half reproduced the recurrent bytes and next logits of a direct half commit. Native prompt and quiet replay also passed. Run the ignored `native_metal_window_rejection_replays_full_logits` server test with the step flag, Metal auto and `OXE_MODEL_QWEN4`. The standalone `bash crates/qwen4exp/tests/metal_step.sh` checks GDN journal replay and tied sparse selections through 65,536 tokens.
- Median peak process RSS was 16.40 GiB. All three idle readings were 0.00% over three seconds after settling for two seconds. A separate 14-request probe repeated 44 → 12 without cache reuse. Over the last ten observations RSS increased by 3.00 MiB to 18.673 GiB. Mach ports held at 106. These process measurements cannot exclude Metal leaks or account for all unified memory.
- An additional 4K run without concurrent builds measured 653.65 tok/s after discarding the first call. The headline retains the first series.

### Numerical check

The [full-vocabulary protocol](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md) uses the same 5,548 prompt tokens and 64 teacher-forced rows on every backend. Row one comes from prefill. The remaining 63 use the incremental path. All 248,320 logits per row were finite. KL is the mean in nats from reference to backend. Maximum absolute difference covers every logit. The FP32 reference uses independently dequantized projections and FP32 KV in a private llama.cpp build.

| Reference | Backend | Top-1 / 64 | Mean KL | Max abs |
|---|---|---:|---:|---:|
| fp32 | llama | 63 | 0.00356808 | 2.826675 |
| fp32 | cpu | 64 | 0.00422332 | 6.544571 |
| fp32 | metal | 63 | 0.00309866 | 4.345611 |
| llama | cpu | 63 | 0.00370187 | 6.024308 |
| llama | metal | 64 | 0.00199689 | 3.364222 |

Here **llama** denotes llama.cpp Metal, **cpu** denotes the oxe CPU control and **metal** denotes this preview. Different arithmetic can change greedy text. The 18/18 comparison uses the same target backend.

## Interpretation

Track 1 measured the whole expert region, including math and dispatch. Its 97% figure describes the share of the slowdown in that region. It cannot isolate the cost of synchronization. This implementation still dispatches many small kernels, reads the entire head, and launches groups up to the route bound even when fewer experts are active. A GPU trace would be needed to apportion the remaining time. The experiment did not change the eight-token prefill WY schedule or implement optional high-plane screening.
