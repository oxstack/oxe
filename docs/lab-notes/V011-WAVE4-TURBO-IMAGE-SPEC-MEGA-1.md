# Wave 4 inference experiments

Base `ddb9b865`. These measurements cover synthetic inputs. End-to-end speed, acceptance, quality and peak RAM on Snapdragon X Elite and Snapdragon X Plus remain open. No release benchmark has been published.

## Verification and edits

HYDRA accepts 64 candidate edges and prices the implicit root separately. The simulator accepts 65 latencies. Legacy 33-point traces hold the last observed cost constant for wider plans, so use a measured 65-point curve for decisions. Relaxed mass is an unconditional probability of reaching and accepting an edge. The planner checks probability conservation. At layer 6 turbo excludes edges below 8% of the best sibling and their descendants. This is an offline policy. It does not alter token acceptance or train an online estimator.

The dense greedy copy path grows from 8 to 16, 32 and 64 rows after complete hits. A miss halves the horizon, and a position discontinuity resets it. Wide proposals use long workspace matches or verified edit hints. They require packed Nanbeige support for batches above the ordinary lane count. Otherwise the driver truncates before indexing the ordinary lane arrays. The 32-bit target masks remain unchanged. Proposals combine verbatim suffixes, indentation reanchoring, lexical identifier rebinding and three-token line bookmarks. The line table builds incrementally on demand, with 4096 direct slots. A collision can lose a proposal. Exact key checks, turn boundaries, rejection records and target verification still apply. This is lexical matching, without an AST parser.

## Looped verification and OXS2

The opt-in linear cascade uses the contiguous Loop-1 arena as a queue. It defers at most 16 positions and stops on disagreement, a protected edge, nonfinite confidence or a gap below 3.5 in fast or 1.8 in turbo. The first uncertain position runs its target head. Batched Loop-2 catch-up precedes commit because the next draft consumes Loop-2 taps. This saves work on discarded suffixes. Every committed row still requires the second loop. There is no cross-round backlog. The server uses its greedy argmax scope to opt out of logit retention. Default deferred, full-logit, branching and sampled paths keep their existing verification rules.

OXS2 is an advisory library beside OXS1. Each checkpoint holds a target digest, 256-wide signed INT8 convolution and SwiGLU weights, local vocabulary rows and two 128-expert heads. The 24 MiB limit applies to the checkpoint. A caller can provide a preplaced arena. Cache residency depends on the platform. The prompt owns the last four committed pairs of projected L8 and L10 taps and a shortlist of up to 4096 local IDs. Rebuild from the committed prefix after rollback. Forecast callbacks receive four IDs at offsets 1 and 2. Production capture, ID mapping and router scheduling are left to the engine integration. The offline trainer fits the output rows with fixed feature projections.

Teacher streams begin with the raw 32-byte target digest. Each record has 2048 signed tap bytes in time, layer and channel order, one little-endian u32 token, then two sets of four little-endian u16 expert IDs. The trainer refuses truncated input and existing outputs.

```sh
cargo run --locked --release -p oxe-speculator --bin oxe-speculator-train -- 4096 draft.oxs2 < teacher.bin
cargo test --locked --release -p oxe-speculator distill_and_predict -- --nocapture
cargo run --locked --release -p hydra --bin hydra-sim -- --turbo
```

## Expert archives and packed attention

`oxe cache pack-turbo MODEL` builds MiniCPM5 trellis records and a lossless OXQ2Z envelope. Optional `--hessian FILE` supplies 27 × 160 × 512 little-endian FP32 diagonal entries in layer, expert and neuron order. Only exactly zero curvature removes a row. This can affect inference outside calibration. OXQ2Z applies 32-way byte rANS to bounded 64 KiB pages with raw fallback and a terminal SHA-256 over the full uncompressed archive. The digest verifies transport fidelity. Quantization and pruning are lossy.

The command verifies the complete stream before publishing sibling files. Use a writable filesystem with room for both archives. Automatic turbo discovery prefers OXQ2H and can expand OXQ2Z into anonymous disk storage on that filesystem, capped at 6 GiB. The loader checks model and slot fingerprints, shapes, coding and record integrity before attaching. Missing or unusable automatic stores fall back to ordinary weights. The strict prompt keeps the existing identity. Active expert decode has separate fast and turbo tags and rejects state export. No bit-rate or real-model quality claim has been measured here.

Quest uses eight 32-token bounds per 256-token block in header version 3. The previous version is rejected. The strict F16 draft retains separate 64-token pages. Turbo sparse scoring starts at position 1024 when enough middle chunks remain. Fast keeps 4096. A 512 MiB index guard bounds extra box storage. Consecutive turbo configuration can retain native TQ4. Mode exit materializes the committed packed suffix for replay. The strict cache clamp must discard tainted suffixes before reuse. Unpacking alone cannot recover original precision.

## PHOTON-TURBO

`image_flow::roi::run_turbo` accepts a patch mask or a step-zero velocity norm threshold. The sampler reorders image tokens and their position embeddings together. Text and dirty patches form the live prefix. Each block stores its own full K/V and updates just the prefix between refreshes. The cosine halo participates in the dirty fraction. Above 75%, or when cache allocation exceeds the supplied budget or the 1536 MiB ceiling, the sampler uses dense forwards. An explicit mask needs an initial full pass and a midpoint refresh. Velocity selection also needs the initial probe before the compact order is known.

Clean latent tokens are never updated. After decoding, use `Edit::restore_background` with the original RGB buffer to prevent decoder receptive fields from moving clean pixels. The synthetic 8 × 8 mask has one dirty token and four halo tokens. Eight steps schedule 158 image rows instead of 512. Text, attention over all keys, refreshes and orchestration still cost time. The row ratio is not a latency prediction.

## Host observations

| Experiment | Result |
| --- | --- |
| Host debug channel wakeup, median of 31 capacity returns to receive under build load | 131.427 µs |
| Host release OXS2, 1024 candidate rows and two router heads, eight calls | 715.225 µs per call |
| Host synthetic Q6_K conversion, 8192 × 1680 bytes, three warm serial runs | 82.34, 84.85, 82.05 ms |
| Same rows, up to eight workers | 20.93, 20.49, 21.86 ms |
| AArch64 QEMU, same conversion, serial and concurrent memory outputs plus file output | Byte-identical, three warm parallel runs 70.76, 51.18, 49.41 ms |

The converter uses disjoint 64-row tiles. Timing includes thread launch. Host and emulator timings were taken during builds. The 417 MB first load and sub-50 µs handoff target need physical measurements. Preload now waits on worker release or a new request notification and stream backpressure uses channel wakeups with the original timeout. Logit audit rows reuse up to 16 buffers per engine. The ownership API still copies retained scores. DiT jobs reuse bounded worker-local buffers.

## Targeted verification

Formatting, all-target Clippy with warnings denied, both environment registry tests and the tracked tree scan passed. The QEMU model selection passed 19 tests. These targeted checks do not establish full workspace or physical host parity.

* AArch64 QEMU passed 23 HYDRA, OXS2 and OXE-Z checks with one ignored test. An actual 96-neuron trellis expert also survived the entropy archive with identical bytes and digest.
* The packed verifier matched scalar winners and KV at 17, 24, 32, 33, 48 and 64 rows. After shortening each commit to seven rows, three subsequent tokens matched clean replay. The Loop-2 fixture checked each attention head against ordinary processing in F16 and KV8. Separate strict split-loop tests exercised greedy and sampled decoding.
* Six AArch64 QEMU image checks passed. One compares live queries against dense DiT with identical clean inputs. The halo uses a floating-point tolerance. The clean negative-zero latents match bitwise and the RGB composite has zero background error, equivalent to infinite background PSNR.
* Quest scanned 4096 boxes at 128K context with head dimension 128 in 1485.4 and 2445.8 µs in two emulator runs under build load. Both agreed with scalar scoring.

## Physical verification

Run from the checkout on each ARM64 Linux host with a local model. Use one thread for tests that share environment or CPU placement. Keep prompt tokens, context, backend, quantization, cache state, thread placement and output length fixed when comparing builds.

```sh
export RUST_TEST_THREADS=1
cargo test --locked -p model --lib -- nanbeige_copy_packed nanbeige_cascaded split_loop_strict quest_ gqa16_native packed_tree_compaction
cargo test --locked -p server --lib -- fast_mode_prefills turbo_prefill_taint alternating_agent_branches preload_wait send_frame
cargo test --locked -p image-dit -p image-flow --lib -- roi_ masked_refresh rgb_composite
c++ -std=c++17 -O3 -pthread -Icrates/kernels-sys/csrc crates/kernels-sys/tests/plane_conversion.cpp -o target/plane-conversion
target/plane-conversion
cargo build --release --locked -p oxe-cli --bin oxe
target/release/oxe bench --model "$MODEL" --batched-prompt --prompt-len 2048 --warmup 16 --tokens 128
target/release/oxe cache pack-turbo "$MODEL"
```

Record plain versus speculative strict token and logit equality on the same backend before measuring fast or turbo. Exercise a rejected prefix, rewind, fresh prompt, mixed modes and disk restore. Measure warm and cold sessions separately. Inspect target distributions for sampling, control-token transitions, peak memory, sidecar disk usage, expert recall, mask coverage and final RGB background error. Treat all model-level speedup targets as unverified until these runs are complete.
