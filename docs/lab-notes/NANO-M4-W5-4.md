# W5-4 · Resident Nano FFN on Apple M4 Pro

The 40-layer fixture cut median M=1 latency by 7.2% at width 2688 and 6.7% at width 3072. Both used one synchronous command buffer per layer. All measured arms had **0 B** change in Metal device allocation after warmup. The device ran macOS 27.3. No local Nano-95B checkpoint was found, so these results cover generated inputs only.

## Measurements

[Raw ABBA runs](NANO-M4-W5-4.csv) are in execution order. A uses the existing placement from `d8693e46` with the same new scratch pool as B. B uses the experimental schedule. Sharing scratch isolates scheduling gains. Each arm ran once to warm up, followed by three ABBA rounds. The table gives the median of six passes per arm. CB counts are measured commits over 40 layers. All these submissions join synchronously.

| Width | M | A ms/layer | B ms/layer | A GB/s | B GB/s | A → B CBs | Time saved |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2688 | 1 | 1.8097 | 1.6797 | 45.19 | 48.69 | 80 → 40 | 7.2% |
| 2688 | 4 | 2.4923 | 2.3537 | 65.00 | 68.83 | 80 → 80 | 5.6% |
| 2688 | 5 | 4.4261 | 2.8102 | 42.64 | 67.16 | 80 → 120 | 36.5% |
| 2688 | 6 | 4.9851 | 3.0648 | 43.22 | 70.31 | 80 → 120 | 38.5% |
| 2688 | 7 | 5.6618 | 3.3400 | 42.81 | 72.52 | 80 → 120 | 41.0% |
| 2688 | 8 | 3.8102 | 3.5456 | 70.62 | 75.88 | 80 → 80 | 6.9% |
| 3072 | 1 | 1.8630 | 1.7382 | 50.03 | 53.61 | 80 → 40 | 6.7% |
| 3072 | 4 | 2.6624 | 2.5126 | 72.66 | 77.00 | 80 → 80 | 5.6% |
| 3072 | 5 | 4.7091 | 3.0625 | 48.19 | 74.08 | 80 → 120 | 35.0% |
| 3072 | 6 | 5.3614 | 3.3487 | 48.55 | 77.73 | 80 → 120 | 37.5% |
| 3072 | 7 | 6.1968 | 3.6771 | 47.41 | 79.89 | 80 → 120 | 40.7% |
| 3072 | 8 | 4.4366 | 3.9752 | 73.75 | 82.30 | 80 → 80 | 10.4% |

Width 2688 uses latent 1024, 128 experts and top-6. The repository shape uses width 3072, latent 768, 512 experts and top-10. Both use 4096 intermediate channels. Each layer has distinct BF16 matrices. The benchmark reuses an MXFP4 expert bank and fixed input rows across layers. It counts logical weight bytes once per projection and once per selected route, including repeated expert IDs. GB/s is this byte count divided by timed wall time. It does not measure physical DRAM traffic.

The measured region includes latent down, routed experts, shared FFN, CPU activation and RMSNorm, latent up, residual add, staging and joins. The fixture precomputes router probabilities and reference ranks. At M=5–7 B also computes GPU ranks and checks them against the reference. Both arms use identical expert IDs and uniform route weights. The benchmark excludes attention, router logits, recurrent mixing, three-stream HyperConnection updates, token generation and model loading.

The test compares every latent and merged FP32 output by bit pattern across all 40 layers and checks exact rank IDs including ties. It asserts stable device allocation and no scratch growth calls after warmup. The separate completion test covers cancellation, scratch reuse and failed submission. Host vectors, command objects, first registrations and unregistered weight staging fall outside the steady-state scratch claim.

A separate scratch-only comparison linked the native backend from `d8693e46` and the trial against the same shader source. A registered 4096 × 3072 BF16 projection ran 100 times per arm with one warmup round and five ABBA rounds. Median synchronous µs/call fell from 286.82 to 265.87 at M=1, 303.13 to 272.93 at M=4 and 621.50 to 577.14 at M=8. Outputs matched exactly.

## Placement decisions

- The synchronous resident path encodes experts and shared up together. The experimental schedule keeps CPU latent down at M=1, 4 and 8. GPU timings for those projections exceeded the CPU timings. At M=1 both output projections stay on the CPU.
- At M=4–8 a serial command buffer holds shared down, latent up and residual addition. M=5–7 also move latent down and top-k to Metal. This costs one additional join relative to A and saves time overall. The CPU still computes sigmoid and biased score keys to preserve ordering. The GPU breaks ties by ascending expert ID.
- One exploratory native M=1 ABBA pair regressed from 2.38 to 2.78 ms/layer with large baseline variation. In the repeated run every B sample was faster than every A sample. Keep the placement experimental pending live-model tests.
- The CPU retains ordered RMSNorm, saturated tanh and HyperConnections. The existing asynchronous mixer schedule keeps its separate shared projection. Scratch leases survive command completion and copy-out. Up to three idle workspaces are retained with a 64 MiB cap each.

## Metal 4 probe

The Apple M4 Pro reports Apple10 unavailable. Production routing returned fallback with the opt-out unset and with `OXE_NO_DIRECT_QGEMM=1`. An isolated test build compiled both Metal 4 variants and exercised the MPP implementation without the family check. The 35 × 128 × 512 FP64 probe passed for both formats, including the partial tile. The production gate still requires Apple10, macOS 26 or later, both pipelines and both probes.

A per-tile SIMD reduction regressed, so the retained version computes each activation sum once for all N tiles. An isolated MPP microbenchmark used M=128, N=2048, K=2048, constant input bytes 0x34, eight dispatch sequences per command buffer, one warmup round and five ABBA rounds. The serial comparison used the original reduction with the tensor element qualifiers corrected for compilation. Mean GPU time including the new prepass went from 406.42 to 405.07 µs for U4 and 394.99 to 387.77 µs for U8. Outputs matched bitwise on that fixture. Native Apple10 speed and a 16–32× reduction speedup remain unverified.

## Reproduce the Nano measurements

Run on an idle Apple GPU with sufficient unified memory for the fixture.

```sh
export CARGO_INCREMENTAL=0
OXE_NEMO_METAL=experimental cargo test --locked -p nemoexp --lib resident_abba -- --ignored --nocapture
OXE_NEMO_METAL=on cargo test --locked -p nemoexp --lib scoped_completion -- --ignored --nocapture
cargo test --locked -p oxe-metal --lib nax_direct -- --nocapture
OXE_NO_DIRECT_QGEMM=1 cargo test --locked -p oxe-metal --lib nax_direct -- --nocapture
```
