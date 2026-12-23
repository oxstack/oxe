# W5-3 MiniCPM5 draft bindings on Apple M4 Pro

This is an engineering measurement against `912940c3`. The 1.8 ms draft, 200 GB/s routed and 10 ms plain decode goals remain open. The GPU interval alone exceeded 1.8 ms for the observed draft mix.

## Binding lifetime

The model and target session share a pair of leases. Their shared lock covers the synchronous submission. Either drop clears the native views. Changing the static vocabulary invalidates the model lease before replacing the allocation. Draft KV stays with the sidecar across target slot changes and rewinds. The feature input uses the matching target taps or bounded scratch.

The first eligible round creates 37 matrix views, two draft KV views and 22 immutable norm buffers. Subsequent rounds create no Metal views and copy no norms. The hardware test alternates owner drop order and rejects a misaligned final matrix. Device allocation returned to the initial byte count after each attempt.

## Measurements

Apple M4 Pro, macOS arm64, Rust 1.100.1, release with LTO disabled and eight codegen units, eight workers, MiniCPM5-15B-A2.5B Q4_K_M, DSpark, FP16 KV, 4,352 positions, 16 verify lanes. Each ABBA arm used loaded weights and a fresh engine. The local packed cache was byte-checked against a fresh repack. The strict greedy workloads were the prose and linear code cases in `mini_decode`. Time includes synchronization and the complete last burst through at least 64 generated tokens. Loading and prefill are excluded.

The binding-only comparison used the original shaders. A temporary probe sampled native draft wall time through synchronous readback and separately captured all 16,384 logits and 64 shortlist pairs per draft row after the timer. Both arms used the same instrumentation. Across two runs per arm, excluding the first draft of each run, 46 calls per arm had median wall times of 6.595 and 4.167 ms. Median GPU intervals were 3.968 and 3.954 ms. Linear decode averaged 14.37 and 13.32 ms per committed token. The cached arm had zero bytes of device allocation growth across the measured steps. The draft mix included three and seven rows with one to six pending positions.

The routed probe includes routing, gate/up, down and combine. Effective GB/s counts packed weights once per distinct expert, divided by the median GPU duration across six samples per arm. Each comparison checks the output digest and individual row replay. The 12-byte header was already aligned for 16-bit loads. Aligned three-word loads and four-header vector loads were both slower. The retained code uses 16-bit pairs and two SIMD groups per threadgroup. It keeps the nibble mask and FP32 reduction order.

| L12 rows | Unique experts | Base GB/s | Candidate GB/s |
| ---: | ---: | ---: | ---: |
| 1 | 16 | 138.8 | 140.3 |
| 4 | 52 | 160.0 | 161.6 |
| 8 | 73 | 153.0 | 155.2 |
| 16 | 96 | 124.7 | 125.8 |

The second ABBA kept persistent bindings on both arms and changed the routed kernels. Both engines collected hidden taps. Plain prose averaged 13.395 to 13.154 ms/token and linear code averaged 13.162 to 13.044 ms/token. The candidate's median draft time was 4.000 ms. The two experiments used separate controls. Some measurements overlapped builds or tests. A repeat with builds and tests idle measured 13.489 to 13.358 ms/token for plain prose and 13.029 to 12.979 for linear code. Median draft time in this repeat was 4.141 ms. Treat small deltas as provisional.

All timed MiniCPM5 variants matched the base on greedy IDs, the FP32 bits of all 130,560 logits per row for 16 fixed input tokens, and the complete draft logit and top-64 capture. The logit checks compare the same backend. They cover these inputs only.

The stock driver passed same-backend 64-token checks for linear code and tree code, prose and warm edit. It also passed widths 1–16 with bitwise logits, taps and KV, tree restore, partial commit and 255-token prefix continuation. CPU and Metal generated different sequences starting at zero-based indices 12 for prose and 29 for warm edit, including plain decode. This test makes no cross-backend accuracy claim.

## Experiments left out

The synthetic `mini_width` gate/up probe with 64 threads and one live row measured 183.4–183.5 GB/s with packed integer masks. Unpacking into FP32 or FP16 vectors before the token loop gave 140.7–141.2 GB/s. These uniform panels exclude routing and combine.

On MiniCPM5, signaling a persistent shared event after final normalization let the CPU copy taps and hidden rows during the head. Prose cost rose from 13.73 to 13.83 ms/token and linear changed from 13.31 to 13.28. A direct register fragment draft tile increased median draft time to 5.34 ms.

On Qwen4-35B-A3B UD-Q4_K_S with resident R4 experts, a single submission waited on a persistent shared event after layer zero while the CPU gathered PLE rows. The control submitted layer zero separately. With a 2,048-position context, eight warmup tokens and a 23-token prompt followed by 64 strict greedy tokens, server decode time was 26.80, 29.68, 29.67 and 26.85 ms/token in ABBA order. Separate eight- and sixteen-token requests produced identical full decode logit bytes. Server compilation overlapped this experiment. Neither shared-event path qualified for promotion.

## Reproduction

Build the base and candidate separately. Use the same target and sidecar files for both. Use `OXE_METAL_RESIDENT_PROFILE=wall` for draft timing and allocation diagnostics only. The hardware test runs independently of the checkpoints.

```sh
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=false
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_PROFILE_RELEASE_DEBUG=0
export OXE_MINI_METAL_DECODE=on OXE_MINI_METAL_VERIFY=on OXE_MINI_METAL_DSPARK=on
cargo build --locked --release -p oxe-metal --example mini_decode --example metal_moe
cargo test --locked --release -p oxe-metal --lib -- --ignored --test-threads=1
target/release/examples/mini_decode "$MODEL" "$DRAFT"
for t in 1 4 8 16; do target/release/examples/metal_moe "$MODEL" 12 "$t"; done
```
