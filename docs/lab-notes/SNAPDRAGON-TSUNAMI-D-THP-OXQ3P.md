# MiniCPM5 expert layouts on Snapdragon X Plus

Both experiments stay **off by default**. The THP arena preserved every tested
logit but nearly doubled process RSS. OXQ3P reduced time per projection at
two or more lanes, with lower draft acceptance and mixed end-to-end results.

[Implementation and benchmark sources](https://github.com/oxstack/oxe/tree/8eb775308d6daaff7a46bf5f1e01445cb2e2912d)
based on [main](https://github.com/oxstack/oxe/commit/f6279461fa8a0c0e86dffb85a9781fa40c270153).
These are experimental CPU results on Linux ARM64, Snapdragon X Plus,
32 GiB, GCC 16.1.1, Rust 1.100.1, seven workers on cores 4, 1, 5, 2, 6, 3, 7, with
`MemorySwapMax=0`. Each ABBA sweep used four fresh processes, a reusable
repacked cache, MiniCPM5-15B-A2.5B-Q4_K_M and MiniCPM5-15B-A2.5B-DSpark,
F16 KV, 1,280 context slots and up to 16 verification lanes. Each row
reports decode tok/s for 64 tokens after the prompt seed, charging the
entire last speculative block. Means use the two observations per setting.
The differences include scheduling variability and changes in speculative
acceptance. One sweep cannot establish repeatability.

The 32-token prompt pads the Rust question. Prose and Rust prompts each
use 25 tokens. The 983-token prompt requests a variable rename in Python.
Warm edit restores the same 983-token target prefix and rewinds the draft
for a second decode. Timing excludes prompt processing and restoration.

## Strict arena

Each of 4,320 slots starts on a 2 MiB boundary. Gate and up alternate
in 256-row panels before down. Q444 occupies 1,769,472 bytes and Q446
occupies 2,039,808. The extra anonymous mapping reserves 8.44 GiB plus
alignment space. The original cache remains available for prefill.
The singleton gate/up and all down projections use standalone assembly.
Wider gate/up calls use the existing Wave 10 C++ dispatcher with inline
SMMLA assembly. The Linux THP policy was `madvise`. Process-wide AnonHugePages averaged
0.65 GiB off and 3.23 GiB on. A slot fits one huge page, but Linux
only backed part of the mapping with huge pages. No TLB or DRAM counters
were collected.

| Workload | Off A1 | On B1 | On B2 | Off A2 | Off mean | On mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain 32 | 55.732 | 59.285 | 56.999 | 57.445 | 56.588 | 58.142 | +2.7% |
| Plain 983 | 55.981 | 56.774 | 56.146 | 56.312 | 56.147 | 56.460 | +0.6% |
| DSpark prose | 52.294 | 54.347 | 53.215 | 51.569 | 51.931 | 53.781 | +3.6% |
| DSpark Rust | 74.828 | 82.145 | 73.468 | 72.431 | 73.630 | 77.806 | +5.7% |
| DSpark first edit | 56.087 | 53.386 | 57.036 | 55.209 | 55.648 | 55.211 | −0.8% |
| DSpark warm edit | 66.421 | 64.903 | 66.793 | 61.330 | 63.876 | 65.848 | +3.1% |
| Peak RSS (GiB) | 9.261 | 17.256 | 17.264 | 9.271 | 9.266 | 17.260 | +86.3% |

All 16 strict speculative completions matched their plain token streams.
The separate parity run restored a shared prompt snapshot before each
width from 1 through 16. Across 136 lane outputs, all 17,756,160 FP32
logits were finite and byte-identical (0 ULP). Both 71,024,640-byte
streams had SHA-256
`15ab929c7a42190dfe4699663ba78bbf0d3b5d5bf1c00e1feb4ed02e3062c307`.

## OXQ3P projections

A superblock has 64 low-plane bytes, 32 sign bytes, four signed 64-weight
scales and one FP16 multiplier. This totals **102 bytes per 256 weights
(3.1875 bpw)**. Eight rows form an 816-byte panel. The native leaves use
CMTST and bit insertion for sign extension, SDOT for one lane and SMMLA
for pairs, sharing the unpack across four or eight lanes. There is no
rotation, table lookup or minimum correction. The scalar oracle checks
both projection orientations and all widths 1 through 16. The assembly
also cross-assembled to a Mach-O ARM64 object. No macOS runtime
measurements were made.

The seven-thread conversion took **14.161 s** and produced 5,414,584,448
bytes including the header (5.04 GiB). Weight SQNR was **14.89 dB**
against dequantized GGUF expert weights, aggregated by signal and error
energy. A four-thread conversion took 20.513 s and matched every byte.
The sidecar covers routed experts only. At full routing its
logical payload per token is 516.375 MiB before reuse across lanes.

Each cell gives **µs per 2048 × 512 down projection / effective GB/s**.
The single-core benchmark on core 4 streams 64 synthetic matrices per
pass, taking the median of ten passes. GB/s divides actual packed
weight bytes by elapsed time. These are isolated projections, excluding
gate, up, activation packing and routing.

| Lanes | Q4_K | Q6_K | OXQ3P |
|---:|---:|---:|---:|
| 1 | 21.571 / 27.344 | 34.403 / 25.002 | 24.425 / 17.105 |
| 2 | 26.289 / 22.436 | 35.385 / 24.308 | 25.315 / 16.504 |
| 4 | 47.419 / 12.438 | 60.342 / 14.255 | 36.136 / 11.562 |
| 8 | 78.166 / 7.546 | 85.103 / 10.107 | 58.375 / 7.157 |

OXQ3P missed the requested performance gate. At one lane it took 13.2%
longer than Q4_K. Its effective bandwidth fell below both baselines
at every width.

## Fast decode with strict prefill

The arena was off. Both sides used the engine fast preset for decode.
Only the B runs mapped OXQ3P. Fast speculation can change the token
stream, so the measurements include different generated continuations.

| Workload | Off A1 | On B1 | On B2 | Off A2 | Off mean | On mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain 32 | 65.154 | 73.689 | 71.088 | 69.320 | 67.237 | 72.388 | +7.7% |
| Plain 983 | 66.017 | 64.658 | 71.099 | 64.051 | 65.034 | 67.879 | +4.4% |
| DSpark prose | 58.788 | 64.996 | 64.971 | 65.333 | 62.060 | 64.983 | +4.7% |
| DSpark Rust | 83.384 | 90.548 | 76.906 | 90.609 | 86.996 | 83.727 | −3.8% |
| DSpark first edit | 52.419 | 47.823 | 57.400 | 55.837 | 54.128 | 52.611 | −2.8% |
| DSpark warm edit | 66.712 | 76.055 | 65.389 | 62.402 | 64.557 | 70.722 | +9.5% |
| Peak RSS (GiB) | 9.237 | 13.515 | 13.545 | 9.238 | 9.237 | 13.530 | +46.5% |

Counts pool both observations per setting. Accepted tokens exclude the
target bonus token. Passes count driver steps including plain steps.

| DSpark | Off accepted/drafted | On accepted/drafted | Passes off/on | Accepted per pass off/on |
|---|---:|---:|---:|---:|
| Prose | 46/120 (38.3%) | 41/120 (34.2%) | 50 / 58 | 0.92 / 0.71 |
| Rust | 98/151 (64.9%) | 87/158 (55.1%) | 32 / 38 | 3.06 / 2.29 |
| First edit | 66/140 (47.1%) | 66/150 (44.0%) | 45 / 48 | 1.47 / 1.38 |
| Warm edit | 85/142 (59.9%) | 77/159 (48.4%) | 40 / 41 | 2.12 / 1.88 |

### Output and replay checks

The timed 64-token outputs often ended during reasoning. Three separate
plain fast probes used a closed thinking prefix and a 256-token cap.
Both settings gave a relevant sunset explanation. Neither produced
compilable Rust. The baseline ran out of tokens and OXQ3P passed a
reference to `checked_add` where a value was required. Both missed the
requested one-line rename. These probes give no basis for a quality
equivalence claim.

For each probe, switching through turbo back to strict deactivated the
sidecar. Restoring the strict prompt snapshot and recomputing the first
step reproduced the original full logits bit for bit. This measures
engine replay. Server cache reuse and persistence still rely on the
existing fast suffix boundary.

### Reproduction

Build the release examples `minicpm5_wave2` and `oxq3p` and the converter
`cpm5-oxq3p-pack`. Run the projection example pinned to core 4.
Use a fresh output name for each conversion. Keep the file immutable
while mapped. For a sweep, run each command inside a fresh user scope
with `MemorySwapMax=0`, first A then B twice then A. Leave the other
experiment disabled.

```sh
cargo build --release -p model --example minicpm5_wave2 --bin cpm5-oxq3p-pack
cargo build --release -p kernels-sys --example oxq3p
taskset -c 4 target/release/examples/oxq3p
bench=target/release/examples/minicpm5_wave2
OXE_EXPERT_THP_ARENA=off "$bench" "$target" "$draft" 7 strict
OXE_EXPERT_THP_ARENA=on "$bench" "$target" "$draft" 7 strict
OXE_EXPERT_THP_ARENA=off "$bench" "$target" logits.off 7 parity
OXE_EXPERT_THP_ARENA=on "$bench" "$target" logits.on 7 parity
cmp logits.off logits.on
target/release/cpm5-oxq3p-pack "$target" "$sidecar" 7
"$bench" "$target" "$draft" 7 fast
OXE_CPM5_OXQ3P_PATH="$sidecar" "$bench" "$target" "$draft" 7 fast
"$bench" "$target" "$draft" 7 quality
OXE_CPM5_OXQ3P_PATH="$sidecar" "$bench" "$target" "$draft" 7 quality
```
