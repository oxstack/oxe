# V011-ANTHROPIC-HTTP-SPECULATOR-1

Based on `0078c40b`. These are development measurements on a generic x86-64 CPU. The server tests use a synthetic tokenizer, a native Qwen template and a stub engine.

## Messages

`cache_control.type = "ephemeral"` marks a tool definition, system text block or message content block. Up to four marks are accepted. The 5m and 1h TTL labels are accepted as hints. Eviction follows the engine's ordinary cache policy, with no TTL guarantee.

The normal translation retains system newlines and content concatenation. The marked HTTP path renders an additional suffix probe per breakpoint and compares token IDs with the unmodified render. This avoids substring searches through duplicated text and handles tokenizer merges at a cut. The original template determines tool and system order. Only the unmodified prompt, including any exact echo substitutions, reaches generation. A cut inside an echo substitution falls back to the ordinary route.

The worker accepts one `snap_at` per request. The deepest eligible mark supplies the upper bound. The worker can keep an earlier grid or message boundary or decline the hint. No extra prefill split is forced. A short static block can therefore create zero tokens. The same worker enforces strict prefill and fast-taint isolation. LAN ephemeral policy and verification bypass shared hints. Explicit snapshot and turn headers, disabled prompt caching, and unsupported templates use the normal service. The dedicated ChatML route shares the HTTP generation runner, cancellation, fair scheduling and echo storage. It bypasses service-only memoization, batching, idle prefill and post-reply persistence scheduling.

Final usage partitions the prompt into actual reads, newly retained tokens through `timings.snap_pos` beyond the read prefix, and remaining input. `message_start` is provisional and carries the full prompt with zero confirmed reads and writes. `message_delta` contains the authoritative counts. A worker receipt at prefill completion would be needed to communicate confirmed counts before the first streamed token. The current worker exposes these only at completion. A shared service hook for rendered hints would also remove the extra route and allow the same behavior on non-HTTP callers.

## HTTP

A bounded-depth counter and a scan of quoted keys and values route the two OpenAI schema endpoints. The scanner skips escaped quotes, honors last-key-wins semantics and decodes only short escaped routing strings. The regular service parses and validates the body once. Authorization scans every pair of supplied and configured keys using borrowed slices, keeps the last matching tenant via masks and reuses that result for routing. Hibernation still requires the first bearer header.

## BF16

`bf16_pack` accepts raw u16 words. B32 stores a little-endian element count and either raw words or a low-byte plane plus 32 interleaved rANS states over high bytes. Frequencies sum to 4096. Renormalization consumes at most one 16-bit digit per lane and step. Inputs at or above 1,048,576 words use eight independent length-prefixed shards with scoped decode workers. The raw fallback limits expansion to eight bytes. The decoder checks lengths, frequency totals, state ranges, final states and digit consumption. This is a codec, without an integrity checksum. Tests separately compare every word and SHA-256 of little-endian bytes, including all 65,536 bit patterns.

The benchmark uses 1,048,576 deterministic approximate Gaussian weights with log-uniform scale variation over six octaves and BF16 rounding. It decodes the frame 100 times, including output allocation and thread startup. The 2,097,152-byte input occupied 1,485,480 bytes, a **29.17% saving** at **2.385 GB/s** of reconstructed bytes. The supplied 28.82% census estimate motivates the experiment. This synthetic result does not establish the ratio on the production GGUF.

## Draft runtime

OXS1 stores the target checkpoint digest, vocabulary length, layer count, block length, a 256-ID shortlist, then width-32 Q8_0 embeddings and output heads. Each row has an FP16 scale and 32 signed bytes. The last eight IDs contribute to an exponentially weighted hidden vector. Independent heads rank the shortlist for each future offset and select four of 128 experts for each layer. The layer predictions cover one routing decision per layer. The output arrays are valid through `block` and `layers` respectively. Predictions are advisory. The crate is standalone and does not change target verification.

The loader limits image size plus a 4 KiB working allowance to 8 MiB. Prediction allocates no heap memory. `place` copies into caller-provided local storage and borrows it for the runtime lifetime. An accelerator must supply its own VTCM mapping. Hardware-managed SLC and L2 residency cannot be guaranteed by a Rust borrow or a size limit.

| Synthetic checkpoint | Image bytes | Median | p95 |
| --- | ---: | ---: | ---: |
| Block 8 | 5,445,420 | 0.114 ms | 0.157 ms |
| Block 12 | 5,480,236 | 0.127 ms | 0.171 ms |

Each release run used 1,000 varying eight-ID contexts, 151,936 embeddings and 48 layers. Times exclude model load and target verification. Random weights measure execution cost only. No acceptance or end-to-end speedup is inferred.

`TinySpeculator::initialize` builds trainable heads over supplied embeddings. `Teacher::capture` accepts full target logits per future offset and router logits per layer. It exports shortlist logits and full routing rows as JSON or little-endian OXT1. `Teacher::from_binary` checks compatibility. `train` performs a soft-target SGD step on quantized heads with fixed embeddings and scales. Keep exported data local since it contains context IDs. Next steps are to collect authorized target traces, measure shortlist coverage, acceptance and expert recall, and check latency and cache counters on deployment hardware with a live target competing for cache.

## Verification

The server library suite passed 586 tests with 44 ignored by the harness. The focused run passed 58 including the TCP breakpoint, state-policy isolation, strict taint clamp, schema routing, tenant and SSE checks. Two focused cases require ARM64 kernels or an external tokenizer. All seven release crate tests passed including the benchmark. Both environment documentation checks passed. Formatting, Clippy with warnings denied and the tracked-tree scan passed.

## Reproduction

```sh
cargo test --locked -p server --lib -- --test-threads=2
cargo test --locked -p server --lib -- anthropic http access_rules workspace_sam tests_v020_hints fast_taint
cargo test --locked --release -p oxe-speculator -- --include-ignored --nocapture
cargo test --locked -p gguf --test env_documented
cargo fmt --check
cargo clippy --locked -p server -p oxe-speculator --lib --tests -- -D warnings
cargo clippy --locked -p oxe-speculator --all-targets --release -- -D warnings
python3 -I tools/ci/scan_tree.py
```
