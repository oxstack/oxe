# v0.8.0 Track 2 on Apple M2 Linux

Keep both paths experimental. **35/35 speculative runs matched plain Vulkan** across five workloads and K=1–7. All 40 runs including plain matched both [PR #215 digests](V080-M2-VULKAN-RESIDENT-SPEC.json) for their workload. Wider row sharing helped K=7 verification on every workload. Single-token decode changed little. Neither the CPU server comparison nor the ANE experiment supports a default change.

## Resident Vulkan

Apple M2 G14G B0, 16 GiB unified memory, Linux aarch64. Nanbeige4.3-3B Q6_K, 44 target layers, 212-byte packed blocks, FP32 prompt projections, 2,560 context, 440 MiB FP16 KV. Four performance cores ran DFlash2 Q4_K_M with a static hot vocabulary and request-local SAM. The GPU verified all proposals.

| Workload | New / reused / out | CPU PP / TG | #215 plain TG | New plain TG | #215 K=7 TG | New K=7 TG | New K=7 PP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Summary | 2414 / 0 / 64 | 52.58 / 8.57 | 6.06 | 6.05 | 5.71 | 6.55 | 72.66 |
| Prose | 54 / 0 / 128 | 38.61 / 12.52 | 9.06 | 8.99 | 7.21 | 8.61 | 42.97 |
| Code | 65 / 0 / 160 | 36.05 / 10.84 | 9.00 | 9.00 | 6.43 | 7.53 | 86.01 |
| Cold edit | 1066 / 0 / 192 | 61.39 / 19.29 | 7.41 | 7.40 | 10.35 | 11.78 | 84.68 |
| Warm edit | 0 / 1066 / 192 | — / 32.12 | 7.41 | 7.41 | 11.39 | 13.12 | — |

PP and TG are whole-prompt prefill and sustained decode in tok/s. New measurements are single observations per configuration. The [PR #215 Vulkan](V080-M2-VULKAN-RESIDENT-SPEC.md) and [v0.7.2 CPU server](V072-APPLE-M2-LINUX-FINAL.md) columns are historical three-pass medians. The CPU server used 16,384 context and different timers. GPU audit timings include full-logit readback and hashing. This was a live desktop with no thermal normalization. Some compilation and lint checks ran at low priority on efficiency cores during the sweep. Small timing differences are inconclusive.

| TG by proposal cap | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Summary | 8.14 | 9.03 | 8.57 | 8.73 | 7.86 | 7.19 | 6.55 |
| Prose | 11.72 | 12.23 | 12.26 | 11.43 | 10.87 | 9.55 | 8.61 |
| Code | 10.80 | 12.03 | 10.73 | 10.04 | 9.45 | 8.45 | 7.53 |
| Cold edit | 10.83 | 13.63 | 13.80 | 14.27 | 13.50 | 12.77 | 11.78 |
| Warm edit | 10.87 | 14.10 | 14.59 | 15.63 | 14.69 | 13.60 | 13.12 |

K=2 led on summary and code, K=3 on prose and K=4 on both edits. Selecting winners after the sweep overstates what a fixed deployment can deliver. The verifier pays for every proposed row, even when the first mismatch ends the block early.

### GPU timestamps in milliseconds

Single profiled calls after 256 input IDs. The layer column is the median of 44 intervals ending at FFN down. Stage columns sum across all layers. See the JSON for all intervals and remaining stages.

| Path | Rows | Dispatches | Layer | QKV | Attention | Gate/up | Down | Head | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed baseline | 1 | 449 | 2.681 | 24.091 | 7.587 | 42.441 | 25.223 | 9.091 | 129.816 |
| Fused | 1 | 444 | 2.690 | 24.199 | 6.797 | 42.445 | 24.888 | 9.039 | 129.611 |
| Packed baseline | 8 | 449 | 8.055 | 59.794 | 12.996 | 148.989 | 82.084 | 25.666 | 381.837 |
| Fused | 8 | 444 | 6.980 | 60.468 | 12.289 | 118.235 | 69.798 | 20.580 | 329.945 |

The 8-row interval shrank 13.6%. Gate/up and down account for 43.0 ms of the 51.9 ms reduction. Standalone taps cost only 0.22 ms before fusion. The final fused probe ran with the Khronos validation layer active and no validation errors. The sweep without validation measured 128.93 and 330.31 ms. The driver reported Vulkan 1.4.363, Borealis 26.2.99, Mesa 26.3.0-devel (git-2ca4e495d9), derived from Honeykrisp.

## H14 with the strict CPU verifier

The `ane_decode` example uses the same target and draft on a separate 25-token Fibonacci coding prompt, 512 context, four performance cores, eight verification lanes and a proposal limit of seven. SAM, trees and two-block drafting were disabled. Plain ran once, then three alternating pairs with CPU and H14 drafting. Each speculative run matched the plain CPU SHA-256 for both IDs and full logits of all 65 predictions, including prefill. **6/6 matched, including 3/3 with H14.** This establishes 0-ULP committed greedy replay for that workload only. It says nothing about cross-backend equality, sampled decoding or equality of proposal logits.

| Draft | Mean ms/step, median run | Accepted / proposed, pooled | Decode tok/s | Request wall s | Max VmHWM GiB |
|---|---:|---:|---:|---:|---:|
| None | — | — | 7.000 | 9.867 | 3.04 |
| CPU | 49.200 | 147 / 241 (61.0%) | 16.876 | 4.563 | 4.12 |
| H14 | 121.584 | 146 / 245 (59.6%) | 11.652 | 6.147 | 5.53 |

Rates and wall time are independent medians. Wall time includes prefill, decoding and digest work, excluding model load. TG divides 64 by the elapsed step calls, charging surplus final-block work and excluding digest calculation. The driver adapts the number proposed. One H14 run also took a plain step. The request-local draft counter includes CPU work around the accelerator. Each H14 run recorded 16 drafts and 2,160 EXECs, confirmed by driver job deltas. Median synchronous EXEC time alone was 62.59 ms per draft. That already exceeds the entire CPU draft step. Staging another 471,961,600 bytes of weights per draft and CPU conversions add cost. No promotion.

### Allocation and safety

An initial 4,096-output panel attempt hit ENOMEM before any accelerator job and fell back to CPU. A load-only test of the narrower QKV layout with 21 fixed FFN buffers per layer still exhausted the available pool on layer four. Both configurations are excluded. The final layout mapped 1,028,688,960 bytes and staged 471,961,600 bytes across five layers. The driver BO total stayed at 2,672,820,224 bytes across the final series. This retained pool overlaps process mappings and can outlive them. The final three H14 runs had no allocation errors, CPU fallbacks due to failures, firmware restarts or quarantines. Firmware generation stayed at one.

All reported model processes ran under MemorySwapMax=0. Each benchmark scope recorded **0 B peak swap and zero OOM events**. The Vulkan sweep reached 6.19 GiB scope peak. With validation the probe reached 6.79 GiB. Scope charges exclude some already resident pages. The host already had about 4.8 GiB in zram at the initial check and its usage varied during testing. Host-wide zero swap was unavailable. The MiniCPM5 Q4_K_M target alone was 8.5 GiB, above available RAM before loading its 823 MiB DSpark sidecar or H14 buffers. No MiniCPM5 end-to-end run was attempted.

The separate eight-row synthetic test measured 0.646 ms for one-EXEC DSpark QKV (0.0291% relative L2), 3.834 ms for its eight-graph FFN and 11.341 ms for the staged 21-graph DFlash2 FFN. Both FFNs reproduced the first one, seven and eight rows on repeated calls. The DFlash2 FFN relative L2 was 0.828% against the FP32 CPU calculation with widened FP16 weights.

## What changed

The [PR #215 implementation](https://github.com/oxstack/oxe/blob/bb231eac06c5288866885d1ec178a8d53371f797/crates/gpu/src/resident.rs) already resets and records one reusable command buffer per packed target forward. It binds cached descriptor sets, pushes the token position, head skip and KV offset, and selects row counts through dispatch dimensions and cached shader variants. Compute barriers separate dependencies, with Q/K/V sharing the input barrier. A host barrier and one queue submission and fence wait precede readback. The sweep asserts a submission delta of one per greedy block. Streamed expert uploads are outside this experiment.

The existing SPIR-V emitter also pairs gate/up with SiLU and multiplication, adds residuals inside RMSNorm and appends rotated K and unrotated V inside RoPE. The new `packed-fused` option stores each draft tap directly from the residual sum inside the next RMSNorm, including the inter-loop boundary. This saves five dispatches and barriers and avoids rereading X and R for those taps. Across 1–8 verification rows, a subgroup now unpacks each four-strip weight group once for the whole block. The original schedule reused strips across at most four rows and used one row for odd widths. Each row retains its own ordered FP32 dot, scale and subgroup reduction. No target quantization, prompt schedule or KV format change.

The Linux draft experiment runs only on transient proposals. DFlash2 uses the output of the dynamic convolution as input to both projections. DSpark uses the normalized rows. Worker zero runs the graphs, then the team synchronizes before consuming outputs or replaying on CPU. Weight conversion, program creation and scratch allocation occur at load. The five layers load together with a memory preflight. A failed execution disables that layer. The flag leaves feature injection, persisted draft KV projections, target prefill, verification and acceptance untouched.

The one-EXEC 2,048 × 4,608 QKV geometry belongs to MiniCPM5 DSpark. Nanbeige DFlash2 has 3,072 inputs and 6,144 + 1,024 + 1,024 outputs. Its concatenated projection needs two input tiles and three output panels (3,072, 3,072 and 2,048), hence six EXECs. Its 10,752-wide FFN needs 21 graphs of 512 channels. Each graph stages the input and chains gate/SiLU, up, product and down through SRAM. The host sums panel outputs in FP32. Eleven panels per layer have fixed weights. Ten more reuse one buffer per layer with synchronous weight uploads. This gives 135 EXECs per full five-layer DFlash2 draft. The small synthetic one-thread comparisons do not predict speed against the production four-thread quantized drafter.

## Reproduction

Use the paired GGUFs identified in the [JSON receipt](V080-M2-ANE-AND-VULKAN-FUSION.json). Use a Linux M2 with the Aurora DRM device, the Vulkan driver and Khronos validation layer installed, and Rust 1.100.1. Leave other accelerator and speculative overrides unset. Set `TARGET` and `DRAFT` to the respective files. Check free RAM before each process. The host had existing zram usage. Run every benchmark in its own no-swap scope and read the scope counters before exit.

```sh
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_INCREMENTAL=0
git show v0.5.18:crates/server/src/workspace_sam.rs > wave-source.rs
cargo build --release --locked -p model --features resident,ane-profile --example resident --example ane_decode
bin=target/release/examples
run_scope() {
    grep MemAvailable /proc/meminfo
    systemd-run --user --quiet --scope -p MemorySwapMax=0 bash -ec '
        cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
        test "$(cat "$cg/memory.swap.max")" = 0
        cat /sys/class/accel/accel0/device/ane_stats
        "$@"
        cat /sys/class/accel/accel0/device/ane_stats
        cat "$cg/memory.peak" "$cg/memory.swap.peak" "$cg/memory.events"
    ' benchmark "$@"
}
run_scope "$bin/resident" "$TARGET" packed-fused "$DRAFT" wave-source.rs sweep
run_scope "$bin/resident" "$TARGET" packed-spec "$DRAFT" wave-source.rs probe-only
run_scope env VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LOADER_DEBUG=layer \
    "$bin/resident" "$TARGET" packed-fused "$DRAFT" wave-source.rs probe-only
run_scope "$bin/ane_decode" "$TARGET"
for pass in 1 2 3; do
    for use in 0 1; do
        run_scope env OXE_WEIGHTS=file OXE_M2_ANE_DRAFT=$use "$bin/ane_decode" "$TARGET" "$DRAFT"
    done
done
run_scope cargo test --locked --release -p oxe-ane --test h14_track2 -- --ignored --nocapture
```

Read `fw_memory` from the ANE accelerator's debugfs directory before and after the ANE series. Check the restarts, firmware generation and quarantine counts. Check for fallback diagnostics and reconcile the change in `ane_stats` jobs with the harness EXEC counter.

The sweep used the resident-only build before adding per-layer reporting and the forced-tap assertion. The final smoke probes include those diagnostics. The first probe uses 256 numeric IDs and compares each width 2–8 with the one-row oracle. It also changes the final input to detect a causal leak. GPU timestamp intervals include instrumentation and synchronization. Wall-clock rates exclude these probes. For the full sweep, see the [Wave 5 framing, original hashes and timer boundaries](V080-M2-VULKAN-RESIDENT-SPEC.md). Plain runs once per case followed by proposal caps 7 down to 1. Cold cases reset the prefix and recompute prefill. Warm edit reuses the 1,066-token prompt and first prediction. SAM may supply fewer proposals than the cap. Each digest covers emitted little-endian u32 IDs or every committed 166,144-element little-endian FP32 logit row, including the first prediction. Only identical backend, schedule and workload pairs are compared for exactness.

## Checks

Rust 1.100.1 passed formatting and all-target Clippy with warnings denied for `oxe-ane`, `oxe-gpu` and `model`, both with default features and with `resident,ane-profile`. The default package tests passed 332 with 18 ignored. The separate GPU JIT run with `--include-ignored` passed all ten tests including SPIR-V validation and live device cases. Both environment documentation tests passed. The combined `npu-prefill,resident` model check passed and the tree scan reported zero findings.
