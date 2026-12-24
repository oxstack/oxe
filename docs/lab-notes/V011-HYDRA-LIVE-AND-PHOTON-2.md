# V011-HYDRA-LIVE-AND-PHOTON-2

Base `3e17837f`. This is an engineering qualification record. All new timings below use synthetic inputs on Linux x86-64. No release chart changes.

## HYDRA

The motivating observations supplied for ordinary prose were 79.89 versus 84.74 tok/s on Apple M4 Pro and 47.41 versus 54.36 tok/s on Snapdragon X Plus (six cores), fixed M=8 versus plain. At 3.5 plain steps per verify, even 2.5 commits lose before paying the draft cost.

* Keep copy first. After the existing cooldown and before neural work, cap greedy MoE DSpark linear/tree and DFlash2 budgets. Preserve the dense, Horizon, fusion, NPU and relaxed driver paths. The separate server tree selector with expert telemetry has already launched the draft. There, cap verification while preserving a probe edge and leave bypass to the existing guard. High-confidence candidates can still use the original tree budget. The controller never selects or substitutes a token. Sampled proposal and Leviathan rejection code are unchanged.
* Count survival through each tested depth, using a running mean then a 1/8 EWMA. A short verify never counts as a failure beyond its horizon. Use the maximum active tree depth as the observed horizon and path length minus the anchor as accepted depth. Reset with the cost model. Full successes reopen the budget, except for short successes with evidence of poor continuation. Reprobe on the 32nd limited driver decision. Copy matches can bypass this wait.
* Price a HYDRA curve in microseconds from live T(1), draft time and the existing per-width verify estimator. Its fallback uses calibrated expert union and token cost. Measured widths already include pressure. Only callers that publish route counts can supply measured unions. Compare each prefix to the best prefix so far by cross multiplying ΔC × T > ΔT × C. This allows one multi-edge extension to amortize launch cost. Width includes the anchor, so this engine's 16-lane tree limit permits k=0 through 15. Existing smaller model and context limits still apply.
* The 256-round deterministic test alternates one and two accepted drafts, charges 0.2 plain steps per launch and interpolates T(M) from 1 to 3.5 at M=8. It includes startup and probes. The warm trace accepts all seven drafts for 100 rounds. These tests bound the specified traces only. Exploration can lose on other traces, particularly continuous misses.

## PHOTON-2

The first block runs in full. Compare its output (the remaining trunk's input) against the last evaluated anchor by relative L2. Nonfinite or zero-energy probes cannot hit. Ideogram keeps the sampler's positive middle-step threshold, L1 check and real scheduler knots. Two full observations permit a first-order forecast with a capped time ratio. Longer history retains the existing quadratic predictor. The sampler excludes the final two steps, so its four-step schedule has no reuse window.

Packed Klein uses request-local residual reuse at 0.03 for fast or 0.09 for turbo for 4–32 steps. These are provisional thresholds borrowed from existing image modes. Three-step turbo retains its existing opt-in. A hit consumes the prediction buffer by ownership exchange, forcing a full refresh. The two-buffer cap stays at 2 × 4608 × 3072 FP32 values. The last step always runs in full. Strict requests have no temporal state. Rebinding weights discards activations.

The synthetic Klein cache test uses 1,048,576 values and 19 neighbour multiply-add layers per trunk, with a peak of 2 for latent PSNR. FLOPs count skipped layer arithmetic only, two per multiply-add. Timings include cache overhead. Strict matches the uncached trace bit for bit.

| Steps | Skips | Avoided FLOPs | Relative L2 | PSNR dB | Plain ms | Fast ms | Turbo ms |
|---|---|---|---|---|---|---|---|
| 4 | 1 | 39,845,888 | 0.000036 | 94.44 | 18.42 | 15.46 | 16.22 |
| 8 | 3 | 119,537,664 | 0.000109 | 84.67 | 28.67 | 27.68 | 27.76 |

Times are medians of five runs. Short memory-bound traces can be slower with caching. Image quality and end-to-end generation speed require model-backed tests.

### Restore and PNG handoff

Use the stage pool for row bands, retaining the pinned image library's sigma-8 Gaussian. Include 26 rows of blur context outside 60 rows of Chamfer context on either side. Every unit of vertical travel costs at least one and the distance saturates at 60. Preserve the serial shade reduction order. A 256-entry linear table and inverse rounding cut points replace per-pixel transfer powers. The continuous CIELAB cube root remains exact. Times are medians of three runs. The serial reference uses the original conversions and full-frame sweeps.

| Synthetic mask | Serial ms | Eight workers ms | Maximum channel difference |
|---|---|---|---|
| 2048 × 1080 | 697.24 | 238.26 | 0 |
| 3840 × 2160 | 2583.01 | 822.43 | 0 |

Local single-image callers can use `Job::run_png` to take ownership of the PNG buffer directly. The JSON path moves encoded strings into the response and borrows unescaped base64 on input. The wire format still incurs base64 encoding and decoding.

## BF16 census

GGML type 30 uses independent pages of at most 32,768 little-endian words. Store the eight exponent bits as one byte stream through the existing 32-lane rANS codec and concatenate raw sign/fraction bytes. No floating point conversion occurs. The directory bounds string metadata by file extent and an aggregate 4,194,304-string budget.

The synthetic 32,761-word fixture (LCG seed 19, exponents 118–133) produced 49,314 bytes from 65,522, saving 24.7367% before file metadata. The reported 28.82% Qwen4 DFlash2 saving is prior evidence supplied with the task and has not been reproduced here. Check the BF16 subtotal separately from the whole-file row. Uniform exponents may fall back to raw coding and incur framing overhead.

## Verification and reproduction

* Run `cargo fmt --check`, `cargo clippy --locked -p image-flow -p image-dit -p model -p oxez --all-targets -- -D warnings`, `cargo test --locked -p gguf --test env_documented` and `python3 -I tools/ci/scan_tree.py`. No new environment switches.
* Run `cargo test --locked -p oxez -p hydra` for the codec and forest suites. Test every 16-bit pattern, the compressed odd lane tail, SHA-256 and byte equality, truncation, metadata bounds and mixed-page streams. For a model run `cargo run --release --locked -p oxez --bin oxez-census -- MODEL.gguf 8`.
* Run `cargo test --locked -p model --lib hydra_policy` for marginal pricing, probes, censoring, warm and prose traces, and expert overlap. The two simulated prose rates were 104.23 and 66.86 tok/s respectively (534 commits each). These are simulated rates.
* Run `cargo test --locked -p image-flow --lib images::` for image requests, the raw PNG hop and mask parity. For timings set Cargo release LTO off and codegen units to 16. Run `cargo test --locked --release -p image-flow --lib restore_benchmark -- --ignored --nocapture` and `cargo test --locked --release -p image-dit --lib temporal_benchmark -- --ignored --nocapture`.
* Native full model and image suites require ARM kernels. The initial x86-64 full-suite attempt encountered stub failures and exhausted temporary storage. After moving scratch to disk, targeted AArch64 Linux tests under QEMU passed (18 model, 18 image-dit, 8 image-flow). They include DSpark plain/greedy and rewind parity, DFlash2 strict greedy and sampled Leviathan parity, strict projection parity, temporal isolation and mask tests. Native image request tests passed (33), as did both environment checks. Timing tests were run separately. No GPU fixture was run.
* Before hardware qualification, run same-backend plain versus speculative strict streams on both target families, including warm edits, KV replay and strict after relaxed requests. Capture per-width wall time, survival and route union with the same prompt schedule. Check full vocabulary logits and KL against independent FP32 and llama.cpp Metal references before any resident backend promotion. For image quality compare paired seeds, final latents and decoded pixels across real schedules. No physical device qualification is implied.
