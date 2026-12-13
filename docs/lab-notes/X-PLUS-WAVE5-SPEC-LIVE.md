# Wave 5 and strict speculative decoding on Snapdragon X Plus 8c

Silicon only, preview measurements on snapdragon-x-plus, Lenovo IdeaCentre Mini
01Q8X10, device tree `qcom,x1p42100`, eight Oryon cores, Linux aarch64.
Base `8c3be3f394c305cda62397e31cccff061e668379` plus the changes here.
All runs used user scopes with `MemorySwapMax=0`. No emulator or replay
throughput appears below.

**Decision.** Enable horizon automatically only for short strict greedy
edits with substantial prefix reuse. MiniCPM5 warm-edit throughput rose
from 72.14 to 83.40 HTTP tok/s across the edit-policy trials. The
seven-draft Qwen4 candidate reached 72.57 from 52.75 on edits, but
lost 1.43% on prose and 0.20% on fresh Rust. Keep the existing cold
scheduler on both engines. The Qwen4 figures include automatic horizon
on the preceding cold requests and cannot predict the exact gain after
the final cache gate.

## Wave 5

All 36 comparisons on enabled paths beat the reference. The
[44 timings and individual runs](X-PLUS-WAVE5-KERNELS.csv) include eight
forced archive comparisons to show the cost of bypassing dispatch.
Seven of those lost. Resident GEMV retains packed weights for patterns
0, 2 and 4. Pattern 1 uses a structured bit plane and pattern 3 has
seven silent rows per eight. These synthetic patterns measure CPU kernels.

| Operation | Reference ns | Wave 5 ns | Speedup |
| --- | ---: | ---: | ---: |
| Residual + RMSNorm + Q8_K, width 2048, four rows | 4954.7 | 3576.7 | 1.385× |
| Same, eight rows | 10748.9 | 7111.0 | 1.512× |
| GDN 64 | 1784.2 | 1006.8 | 1.772× |
| GDN 128 | 4554.5 | 2834.1 | 1.607× |
| Q4_K pattern 1, 32768 rows | 1379738.0 | 1271352.7 | 1.085× |
| Q6_K pattern 3, 32768 rows | 2603573.3 | 723540.7 | 3.598× |

The first four-row residual run took 8808.4 ns against 4955.0 ns.
Keeping the four pointer pairs in registers and zipping independent
rows into FP64 pairs preserves column order within each row. Large
structured Q4_K initially took 1552862.7 ns against 1386040.0 ns.
The revised loop visits 16 rows per batch and widens the adjacent
scale and minimum together. Each dot still uses eight ordered FMAs.

CPU 7, release, three suite runs, median per side of nine-sample
alternating medians. Timing uses the in-process reference in the on
build, including Wave 4 where available. Separate off/on builds produced
identical 3,296,000-byte reference snapshots, SHA-256
`eb64e2cf7fd47b6c7eab78cafd5e22b0890998f248050405d18bcc8453d5cc1a`.
The on suite checks assembly outputs against the reference bit patterns
including recurrent state, residuals, packed blocks and dots. All 11
tests passed. Zero ULP applies to the exercised cases.

## Strict HTTP comparison

Each arm starts its own CPU server on loopback port 18385, context 1024,
eight threads, draft depth seven, batch size one, WorkspaceSam enabled,
triple lookahead and idle reprefill disabled. Each request uses temperature
zero and ignores EOS for 65 tokens. Prose, fresh Rust and JSON use cold
prefixes. The warm edit follows the Rust request in the same process.
JSON is a continuation prompt without grammar forcing.

The [driver](../../tools/lab/wave5_spec.py) separates audit passes 0 and 1
from timed passes starting at 2 in repeating off/on/on/off order. SHA-256 covers all returned
little-endian u32 token IDs on every pass. Audit requests also hash every
full FP32 logit row in little-endian order. An argmax-only timed request
cannot supply that second digest. The server counts verified drafts,
including work past the output cut. Accepted per round divides
`draft_n_accepted` by diagnostic decode engine calls including plain
fallbacks. HTTP throughput includes prefill and response transfer.

MiniCPM5-15B-A2.5B Q4_K_M used DSpark (runtime Q8_0). Qwen4-35B-A3B
UD-IQ2_M used DFlash2 BF16 (runtime Q4_K), with all 256 experts per
layer warmed in a 15.50 GiB CPU cache. The Qwen4 server used predecessor
route repair under horizon except when explicitly disabled. Its built-in 528 KiB allowance is unchanged.
The switches enable periodic fallback and failed-edge filtering. A prompt
does not necessarily trigger each fallback.

### Forced horizon

The [forced comparison](X-PLUS-WAVE5-SPEC.csv) records every request,
hash, counter and time. Rates below use 130 tokens divided by total
elapsed time for the two timed requests per arm. The baseline adapts
to measured cost, so its draft counts vary even for identical tokens.

| Model | Prompt | Decode tok/s off → on | HTTP tok/s off → on |
| --- | --- | ---: | ---: |
| MiniCPM5 | Prose | 59.20 → 49.41 | 52.62 → 44.83 |
| MiniCPM5 | Fresh Rust | 85.79 → 77.56 | 30.67 → 35.29 |
| MiniCPM5 | Warm edit | 84.61 → 80.38 | 76.08 → 65.92 |
| MiniCPM5 | JSON | 87.37 → 80.71 | 68.47 → 64.22 |
| Qwen4 | Prose | 38.38 → 39.66 | 33.15 → 33.70 |
| Qwen4 | Fresh Rust | 46.33 → 48.75 | 21.45 → 19.86 |
| Qwen4 | Warm edit | 56.45 → 74.56 | 49.49 → 63.46 |
| Qwen4 | JSON | 58.76 → 53.96 | 44.97 → 40.82 |

MiniCPM5 prose accepted 21/50 drafts in 43 rounds with horizon.
Baseline accepted 7/13 and 7/18 in 57 rounds each. The extra draft work
outweighed the reduction in rounds. Qwen4 warm edits accepted 57 drafts
in nine rounds either way. Horizon reduced proposals from 140 and 132
to 119 both times. Both models lost JSON throughput.

### Intermediate warm-edit policy

The first auto build evaluated a cache gate after prefill on both models.
The final policy keeps this gate on both engines. It requires at least
256 tokens of prefix reuse and 1–32 new prompt tokens, with strict
greedy unadjusted sampling, depth seven, eight threads, SAM, tree drafting
and automatic episodic memory. These conservative bounds cover the
measured edits (324 cached + 13 new on MiniCPM5 and 376 + 15 on Qwen4).
The exact boundaries have unit coverage. No speedup at every intermediate
length is implied. Automatic proposals are scoped to the decode slice.
Explicit `0` and `1` bypass the automatic gate.

[Automatic and unset trials](X-PLUS-WAVE5-AUTO.csv) include the first
explicit auto block (`tuned`), two blocks with the variable absent
(`default`) and three additional Qwen4 blocks with it absent (`repeat`).
Each series begins with a separate off/candidate audit pair. The repeat
also records server CPU seconds from process ticks. Every timed block
uses off/candidate/candidate/off. Each row below pools counts across
timed requests and takes the median individual throughput per arm.
The complete sequence rate is the median of 260 tokens divided by
the sum of four HTTP durations per process. No timed passes were dropped.

| Model and prompt | Accepted / drafted off → auto | Rounds off → auto | Accepted/round off → auto | Decode tok/s off → auto | HTTP tok/s off → auto |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5 prose | 35/77 → 16/44 | 349 → 368 | 0.1003 → 0.0435 | 60.16 → 59.98 | 53.50 → 53.56 |
| MiniCPM5 fresh Rust | 336/612 → 329/543 | 60 → 55 | 5.6000 → 5.9818 | 84.25 → 96.56 | 36.88 → 38.92 |
| MiniCPM5 warm edit | 368/802 → 372/642 | 48 → 48 | 7.6667 → 7.7500 | 77.88 → 94.12 | 70.43 → 83.39 |
| MiniCPM5 JSON | 294/531 → 299/538 | 102 → 97 | 2.8824 → 3.0825 | 87.24 → 89.13 | 67.75 → 69.66 |
| Qwen4 prose | 493/1261 → 495/1264 | 287 → 284 | 1.7178 → 1.7430 | 40.99 → 36.76 | 34.84 → 31.42 |
| Qwen4 fresh Rust | 601/2450 → 600/2488 | 203 → 205 | 2.9606 → 2.9268 | 46.77 → 47.15 | 21.54 → 21.00 |
| Qwen4 warm edit | 684/1616 → 684/1512 | 108 → 108 | 6.3333 → 6.3333 | 59.75 → 74.78 | 52.70 → 63.53 |
| Qwen4 JSON | 708/1288 → 707/1243 | 132 → 132 | 5.3636 → 5.3561 | 58.82 → 57.92 | 44.69 → 44.85 |

The edit-only policy raised MiniCPM5 sequence throughput from 53.20 to
56.41 HTTP tok/s (+6.0%). It left the cold scheduler unchanged. Qwen4
warm edits improved 20.6%, but the full sequence slipped from 34.40
to 33.22 tok/s. One Qwen4 fresh prefill alone took 4007 ms. Another
baseline MiniCPM5 run dropped to 20.97 HTTP tok/s on JSON. Differences
on the unchanged cold paths show the variability of this shared host.
These measurements motivated a separate Qwen4 policy.

### Qwen4 cutoff trials

[Qwen4 trial details](X-PLUS-WAVE5-CUTS.csv) compare explicit horizon
against off under the same flags per series. `single` disabled both route
repair and the second block for two timed blocks. `chain` disabled route
repair and left chaining at its default for one timed block. `routed`
enabled repair with chaining off for one timed block. All series include
the audit pair. No separate speedup is attributed to route repair.

| Series | Prose HTTP tok/s off → on | Rust | Warm edit | JSON |
| --- | ---: | ---: | ---: | ---: |
| single | 34.68 → 37.60 | 21.86 → 21.61 | 50.79 → 72.11 | 49.33 → 50.34 |
| chain | 41.36 → 37.84 | 24.05 → 23.47 | 59.39 → 56.92 | 48.01 → 45.64 |
| routed | 40.43 → 41.25 | 23.78 → 21.20 | 63.59 → 77.52 | 43.08 → 50.76 |

With one block, warm edits accepted 61/89 drafts in seven rounds.
Chaining accepted 57/119 in nine. Fresh Rust still verified 219 drafts
for 50 acceptances in the single-block arm. That is the reason to
test shorter speculative copies on frequently diverging sources.

### Seven-draft trial

The [seven-draft trial](X-PLUS-WAVE5-CAP7.csv) ran with the horizon and
route switches unset against horizon off. It used one timed block on
MiniCPM5 and two on Qwen4. MiniCPM5 retained its edit gate. Qwen4 used
one neural block with route repair and applied a per-source cutoff to
live and workspace copies. After two observations, an estimated per-token
continuation rate below 0.80 limited these copies to seven proposals.
Each subsequent verified path updates the estimate, allowing long copies to resume.
The cap never enlarges the existing depth or context budget.

Qwen4 fresh Rust still accepted 50 drafts in 17 calls, now from 139
proposals. Median HTTP tok/s moved from 22.91 to 22.89 and decode from
50.54 to 49.40. The full sequence rose from 35.62 to 38.10 HTTP tok/s.
The remaining fresh decode loss motivated the four-draft trial.
MiniCPM5 sequence medians were 54.20 and 54.48 HTTP tok/s in this block.

### Four-draft trial and decision

The [four-draft comparison](X-PLUS-WAVE5-CAP4.csv) changed only the
weak Qwen4 copy cap. It preserved all 50 fresh Rust draft acceptances
per automatic request with 109 proposals, but the median sequence
improvement fell to 0.28%. Median HTTP throughput changed from 35.54
to 34.86 on prose and 21.88 to 21.65 on fresh Rust. Seven drafts won
the sequence comparison (+6.97%), including 33.84 → 36.22 on prose,
53.25 → 74.17 on warm edits and 47.21 → 50.51 on JSON.
Fresh Rust was within 0.05% on HTTP throughput (just below baseline)
and 2.25% slower on decode in the seven-draft trial.

I retained seven for the automatic warm-edit policy. Explicit horizon keeps the
original selection and chaining behavior. Automatic Qwen4 requires the same short edit as DSpark, a
full expert allocation, eight threads, SAM, tree mode, depth seven and
no positive confidence override. It uses the strict greedy path with
route repair unless disabled and requires explicit opt-in for a second
neural pass. MiniCPM5 retains the edit-only gate. Neither automatic
path runs during prompt prefill, adjusted sampling, sampled generation,
schema-constrained generation or relaxed decode.

### Selection evidence before the final Qwen4 cache gate

The table pools the MiniCPM5 edit policy and the Qwen4 seven-draft candidate.
MiniCPM5 uses the three edit-only blocks and the three later blocks in
the seven- and four-draft trials. The Qwen4-only cutoff change has no
effect on DSpark. Qwen4 uses both seven-draft blocks and a separate
[confirmation block](X-PLUS-WAVE5-CONFIRM.csv) with the same release
binary. The comparison uses medians as above. Counts are pooled
totals. See the CSV files for per-request acceptance, elapsed seconds,
token hashes and full logit hashes on audit passes.

| Model and prompt | Accepted / drafted off → auto | Rounds off → auto | Accepted/round off → auto | Decode tok/s off → auto | HTTP tok/s off → auto | HTTP change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5 prose | 58/133 → 40/98 | 710 → 728 | 0.0817 → 0.0549 | 59.97 → 60.14 | 53.22 → 53.66 | +0.84% |
| MiniCPM5 fresh Rust | 670/1217 → 650/1139 | 127 → 121 | 5.2756 → 5.3719 | 84.22 → 93.89 | 37.06 → 37.90 | +2.28% |
| MiniCPM5 warm edit | 735/1572 → 739/1276 | 97 → 95 | 7.5773 → 7.7789 | 79.79 → 94.12 | 72.14 → 83.40 | +15.61% |
| MiniCPM5 JSON | 587/1049 → 598/1058 | 205 → 194 | 2.8634 → 3.0825 | 87.63 → 89.04 | 67.98 → 69.37 | +2.05% |
| MiniCPM5 sequence | — | — | — | 75.88 → 80.59 | 53.30 → 55.64 | +4.39% |
| Qwen4 prose | 251/610 → 282/660 | 139 → 102 | 1.8058 → 2.7647 | 41.39 → 42.64 | 36.02 → 35.50 | -1.43% |
| Qwen4 fresh Rust | 306/1209 → 300/834 | 98 → 102 | 3.1224 → 2.9412 | 48.14 → 47.46 | 22.09 → 22.04 | -0.20% |
| Qwen4 warm edit | 342/801 → 366/534 | 54 → 42 | 6.3333 → 8.7143 | 60.35 → 86.04 | 52.75 → 72.57 | +37.56% |
| Qwen4 JSON | 354/631 → 354/600 | 66 → 66 | 5.3636 → 5.3636 | 59.13 → 64.61 | 45.57 → 50.11 | +9.96% |
| Qwen4 sequence | — | — | — | 51.45 → 55.14 | 34.61 → 36.39 | +5.16% |

The cold losses rule out unconditional promotion. The final server
requires 256 or more cached tokens plus 1–32 new input tokens on both
engines. Thus the prose, fresh Rust and JSON requests retain the
original scheduler. The broader Qwen4 sequence gain of 5.16% is a
tuning observation. A separate sustained sequence gain for the final
Qwen4 gate remains unverified.

Across the comparison series above, each model/prompt combination had exactly
one token digest and one full-logit digest. The 488 requests include 120
full-logit audits. Both models matched strict baseline at every measured
output position. These are paired greedy results on four fixed prompts,
with wall-clock noise and tuning on the same inputs. They do not prove
performance on other models, prompts, sampling settings or hosts.

The reproduction commands exercise forced and shipping settings.
The earlier policy and cutoff series are development measurements
preserved for comparison. The Qwen4 cutoff trials used the same driver
with `--repair 0` for single and chain and `--repair 1` for routed.
Single and routed also set `OXE_SPEC_2BLOCK=0`.

## Reproduce on the Mini

Start a shell with `systemd-run --user --scope -p MemorySwapMax=0 bash`.
Keep other benchmarks and builds idle during measurements. Use a fresh
directory on the model volume for the Qwen4 shards because opening a model
can replace its expert sidecar. The example hard-links only the GGUFs.
Allow space for a separate 15.50 GiB sidecar. The first build needs the
local production ggml archive and FastRPC headers.

```bash
set -euo pipefail
out=$(mktemp -d /mnt/data/wave5.XXXXXX)
export CARGO_TARGET_DIR="$out/target"
export OXF_GGML_PROD=/home/user/src/oxe/target/ggml-prod
export FASTRPC_INC=/tmp/oxe-fastrpc-inc/inc
for asm in off on; do
    export OXE_ASM_KERNELS=$asm
    cargo test --locked --release -p kernels-sys --test wave5 --no-run \
        --message-format=json >"$out/$asm.jsonl"
    exe=$(python3 -c 'import json,sys
for line in sys.stdin:
    x = json.loads(line)
    if x.get("executable") and x["target"]["name"] == "wave5":
        print(x["executable"])' <"$out/$asm.jsonl")
    WAVE5_SNAPSHOT="$out/$asm.bin" taskset -c 7 "$exe" --ignored cross_build --nocapture
done
cmp "$out/off.bin" "$out/on.bin"
sha256sum "$out/"*.bin
for i in 1 2 3; do
    taskset -c 7 "$exe" --include-ignored --test-threads=1 --nocapture
done

cargo build --locked --release -p server --features flash-npu-device
models="$out/models"
q=Qwen4-35B-A3B-GGUF/UD-IQ2_M
mkdir -p "$models/$q"
ln /mnt/data/models/"$q"/*.gguf "$models/$q/"
ln -s /mnt/data/models/{MiniCPM5-15B-A2.5B-GGUF,Qwen4-35B-A3B-DFlash2-GGUF} "$models/"
for mode in 1 unset; do
    for model in mini qwen; do
        blocks=1
        if [ "$mode" = unset ]; then blocks=2; fi
        python3 tools/lab/wave5_spec.py "$model" "$out/$mode" --models "$models" \
            --server "$CARGO_TARGET_DIR/release/oxe-server" --candidate "$mode" --blocks "$blocks"
    done
done
```
