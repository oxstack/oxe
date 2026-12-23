# Qwen4 single-buffer verification on Apple M4 Pro

The default stays unchanged. The hybrid schedule reduced explicit barriers
at M=4 from 691 to 120 but took longer to verify a step.

## Schedule and synchronization

Each normal full-head step submits one command buffer. Its 41 serial compute
passes surround 40 concurrent MoE passes. Tracked buffers order accesses
across passes. Serial dispatch orders dependent attention, recurrence and
hyperconnection work implicitly, including projections that could otherwise
overlap. The 80 encoder transitions and this implicit ordering are real
costs outside the explicit barrier counter.

The new router dispatch uses a final SIMD group for shared scaling and
reuses each weight across up to four input rows. It runs beside shared
gate/up with fused SwiGLU on Q8. Compact routing at M=4 needs three
explicit joins per layer on the measured model.

1. Route selection consumes the scores.
2. Routed gate/up consumes the tiles and indirect grid. Shared down
   consumes the activated product and writes a disjoint buffer.
3. Routed down consumes the expert activations.

The next serial pass combines expert outputs and updates the residual and
stream RMS norms with the fused kernel from #676. The first layer retains
the intervening PLE update. Single-row Q5 down already updates the residual
so the third join is a pass boundary. Non-Q8 shared projections and wider
routing can need extra barriers. Early-head replay and asynchronous state
advance remain separate work.

## Physical ABBA

Apple M4 Pro, 48 GiB, Qwen4-35B-A3B UD-Q4_K_S, R4 sidecar with 256
resident expert slots per layer, context 21,504. Each process started
fresh with a warm file cache. Reasoning and idle reprefill were off.
Only the warm edit reused KV, covering all 985 input tokens. A used
95342531 and B used the hybrid schedule with attention tiling off.
The throughput trial preceded the optional panel and digest additions.
Host timing was enabled in both arms. M=1 disabled speculation. M=4
used native MTP capped at three drafts. Token rates include narrower
steps. The JSON case requested an array and capped generation at 128
tokens without enforcing a grammar.

| M | Workload | In / out | A1 tok/s | B1 | B2 | A2 | Paired change |
|---|---|---|---|---|---|---|---|
| 1 | prose | 44 / 128 | 35.51 | 33.06 | 23.53 | 34.11 | -18.96% |
| 1 | code | 53 / 160 | 37.91 | 35.44 | 24.38 | 37.28 | -20.56% |
| 1 | edit | 985 / 192 | 32.94 | 30.72 | 22.12 | 32.24 | -19.06% |
| 1 | warm | 985 / 192 | 32.79 | 30.59 | 22.30 | 32.32 | -18.84% |
| 1 | json | 42 / 128 | 36.99 | 34.56 | 23.83 | 35.70 | -19.91% |
| 4 | prose | 44 / 128 | 52.12 | 42.84 | 52.21 | 53.44 | -10.05% |

The following values are means of the two process medians over live
steps of the specified width. Effective GB/s divides mapped dense and
routed slot bytes by GPU span. It excludes activation and KV traffic.

| M | Arm | CBs | Barriers | Dispatches | GPU ms | Wall ms | Effective GB/s |
|---|---|---|---|---|---|---|---|
| 1 | A | 2 | 621 | 875 | 19.66 | 20.34 | 153.73 |
| 1 | B | 1 | 80 | 835 | 20.50 | 21.77 | 147.42 |
| 4 | A | 2 | 691 | 945 | 28.21 | 28.85 | 136.44 |
| 4 | B | 1 | 120 | 866 | 29.72 | 30.85 | 131.18 |

Each M=1 arm matched all 800 greedy IDs and target-score receipts. Each
M=4 arm matched the 128-token reference and its receipt. Live M=1 counts
varied with step position. Of 790 steps, 199 used 651 barriers and 905
dispatches on A, versus 80 and 865 on B. The second B process was much
slower despite similar median step times. This single block cannot
attribute the entire token-rate change to GPU execution.

## Initialization and shader identity

An audit of the OXIL #51 re-entry pattern found the following paths.

- The Qwen4 sampled top-k reporting flag wraps a single diagnostic print.
  The step pipeline static obtains the step library first. Library
  construction reads configuration and compiles source without requesting
  the pipeline static.
- The resident policy lock in the Metal crate reads two environment
  values and calls a pure mode parser. The separate MiniCPM5 program in
  `moe.mm` does not encode Qwen4 steps.
- The Nemo native initialization comment refers to a Rust lock in
  `nemoexp/src/metal.rs`. Its initializer reads configuration and calls
  the native device, queue and pipeline setup without a backend callback.
- The image-flow crate contains no matching once primitive. No
  `dispatch_once` call was found in the four requested scopes.

No recursive initializer needed a fix. The Qwen4 build watches the native
source directory and embeds the step source. Metal compiles that source
with the selected macros and precise math. The process-local pipeline
table resolves the new `step_router_scale_v2` and `step_vec4_v1_*`
names. There is no separate persisted pipeline key in this path.

## Aligned panels

The resident Q4_Kx8 strip has the same scale and code interleave as
the existing eight-row transform in oxw. The optional converter checks
the round trip for each strip and writes directly to shared Metal storage.
Temporary storage covers two copies of one strip. The engine caps the
additional panel payload at 64 MiB and reserves 768 MiB of working-set
headroom. Subsequent steps bind the same buffers without a host copy.
The FITQ FQ6 head and routed R4 expert arena retain their original formats.

The local UD-Q4_K_S model uses Q8 and BF16 for the dense projections.
Its Q4_K tensors are routed experts. Both aligned trial processes reported
zero panel bytes. The harness now rejects a panel comparison without
eligible weights. No live bandwidth gain can be inferred.

The isolated test uses identical synthetic Q4_K weights with 12,288
outputs and 8,192 inputs. Each timed command buffer dispatches the
projection 16 times over 54 MiB of weights. The table reports effective
weight bytes per GPU second after warmup, excluding packing. All output
bits matched. The aligned layout lost at all three widths.

| M | x8 A1 GB/s | Aligned B1 | Aligned B2 | x8 A2 |
|---|---|---|---|---|
| 1 | 109.92 | 96.71 | 96.70 | 109.89 |
| 4 | 44.65 | 43.39 | 43.45 | 44.68 |
| 8 | 20.22 | 19.97 | 19.94 | 20.20 |

## Logit and allocation checks

The separate digest runs used the instrumented binary in both arms.
At M=1 all 127 full-head hashes matched on 128 output tokens. At M=4
the 128-token adaptive run matched the first 43 step hashes. At position
140 it chose three rows on A and four on B. A later four-row digest at
position 168 differed after the schedules diverged. The 32-token rerun
matched all 11 step hashes, including eight live four-row steps.

Device allocation is the Metal device's current allocated size, sampled
after completion. The M=1 prose median was 22,264,987,648 bytes on both
schedules and M=4 was 22,327,902,208 bytes on both. This measures a
zero-byte difference at matched widths. The longer M=1 suite reached
22,703,554,560 bytes after the edit prompt. The samples cannot rule out
transient allocations or establish zero growth across workloads.

The deterministic resident test used context 512, prompt IDs 42 through
195 and verification IDs 196 through 220. It covered all widths 1–25,
partial commits, rewind, replay and tree compaction. All three schedules
matched the plain Metal reference and one another. The maximum logit
difference was 0 ULP. All 129 complete step hashes covering 771 rows
and all 129 corresponding allocation readings matched. Both eight-row
steps measured 22,323,773,440 bytes per schedule. All three schedules
used zero panel bytes with this model.

The SHA-256 of the ordered `metal_step_digest` lines including their LF
terminators was `d6cab4b24c519b05b2da2dcfdae7a38ff80e3ac071ceba6307447038d4978828`.

## Reproduction

Use the v0.5.18 fixture tag, the production archives and Rust 1.100.1.
Build both release servers with incremental compilation disabled,
release LTO off and eight codegen units. Use the baseline and trial
executables for ABBA and the instrumented trial for both digest arms.

```sh
export CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --locked --release -p server --features flash --bin oxe-server
for width in 1 4
do
    python3 tools/lab/m4-night/step_schedule.py "$BASE" "$TRIAL" "$MODEL" "$OUT" \
        --width "$width" --schedule hybrid --tiles 0
    tokens=128
    if test "$width" = 4; then tokens=32; fi
    python3 tools/lab/m4-night/step_schedule.py "$TRIAL" "$TRIAL" "$MODEL" "$OUT/digest" \
        --width "$width" --schedule hybrid --tiles 0 --digest --digest-tokens "$tokens"
done
bash crates/qwen4exp/tests/metal_step.sh --vec4
for mode in default hybrid hybrid-vec4
do
    OXE_MODEL_QWEN4="$MODEL" OXE_METAL_STEP_PROFILE=digest OXE_METAL_STEP_SCHEDULE="$mode" \
        cargo test --locked -p server --features flash --lib \
        native_metal_window_rejection_replays_full_logits -- --ignored --nocapture
done
```
