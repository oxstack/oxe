# Wave 9 Apple M4 Pro qualification

Development measurements for `V011-WAVE9-APPLE-M4-INFERRAX-SLRU-DFLASH-LUTH-MEGA-1`.
Apple M4 Pro, 48 GiB unified memory, macOS arm64, Metal. The host supports
SME2. No isolated SME2 speed claim follows from these tests. The starting
point was `3e2c70a0`, integrating `227ef5a3` and `940a257b`. All release builds
used eight codegen units, LTO off and incremental compilation off.

## Dense FITQ projection

The Fq3p5 payload uses 112 bytes per 16 × 16 tile (3.500 bits per
weight before scales and signs). At M=1 and 4 a SIMD lane decodes four
output channels, reuses each packed activation vector across them and
accumulates four signed products per short component. The worst absolute
component is 21,504. Horizontal reduction widens to 32 bits. For M=8
and 16 each SIMD group shares the activation panels across four 8-row
fragments. The integer dot fits exactly in FP32 using half inputs.
The original scaling and output FWHT-128 order are preserved. Other
widths, T3p5 and greedy reduction use the existing path.

Run the ignored release library tests `linear_bandwidth` in `oxe-metal`
and `metal_fitq_35` in `qwen4exp` in A B B A order. K=2048, N=65536,
synthetic constant Q4_K and Q6_K weights versus seeded Fq3p5. The
different formats represent different weights. The checks compare each
format with its own reference. Fq3p5 matched the CPU projection bit for
bit at all four widths, including finite outputs and the separate greedy
top-two checks. No bank-conflict counter was collected.

Each cell gives median **GPU / wall µs** per dispatch. Each trial submits
18 dispatches together. Discard three warmups and retain five trials per
width. Each A run visits Q4, Q6, Q6, Q4 and pools ten observations per
format. Wall time includes submission and completion. The Fq3p5 wrapper
also copies activations and output once per trial. Input preparation,
model loading and top-two reduction are excluded.

| M | Control | A1 | Fq3p5 B1 | Fq3p5 B2 | A2 |
|---:|---|---:|---:|---:|---:|
| 1 | Q4_K | 419.02 / 429.07 | 333.42 / 344.69 | 330.76 / 338.80 | 418.67 / 428.06 |
| 1 | Q6_K | 444.66 / 454.91 | 333.42 / 344.69 | 330.76 / 338.80 | 445.77 / 455.39 |
| 4 | Q4_K | 659.96 / 669.19 | 896.03 / 908.44 | 894.12 / 904.27 | 660.13 / 669.50 |
| 4 | Q6_K | 750.48 / 759.88 | 896.03 / 908.44 | 894.12 / 904.27 | 750.14 / 759.97 |
| 8 | Q4_K | 1208.67 / 1217.98 | 1050.13 / 1064.22 | 1048.02 / 1061.05 | 1208.66 / 1217.90 |
| 8 | Q6_K | 1604.20 / 1613.53 | 1050.13 / 1064.22 | 1048.02 / 1061.05 | 1599.93 / 1611.06 |
| 16 | Q4_K | 2210.45 / 2220.37 | 1496.70 / 1511.97 | 1496.12 / 1512.85 | 2210.06 / 2219.42 |
| 16 | Q6_K | 1976.49 / 1986.16 | 1496.70 / 1511.97 | 1496.12 / 1512.85 | 1978.28 / 1987.79 |

The B runs are shared across controls. Fq3p5 beat both on wall time
at M=1, 8 and 16. M=4 missed both targets even after the register path
improved on the padded eight-row matrix path.

## Strict target checks and draft cost

Each draft arm starts a fresh process. The ignored `server` library tests with
feature `flash` use `metal_plain_320` and `metal_spec_320`. Set
`OXE_TEST_MODEL` to the target, `OXE_TEST_DRAFT` to the matching draft
and, for Qwen4, `OXE_MODEL_QWEN4` to the first target shard. Use
`OXE_METAL=auto`, `OXE_PREWARM=1` and the default strict greedy controls.
The five prompt lengths are 16, 24, 591, 4096, 24 for MiniCPM5 and
15, 21, 730, 4096, 24 for Qwen4. Case 3 restores a 512-token anchor
after a different suffix. Each case restores the prompt snapshot before
decode. Save each test log locally. Run
`python3 -I tools/lab/m4-night/wave9_abba.py plain A1 B1 B2 A2` with
the five log filenames for one model. It checks draft bindings, prompt
lengths, actual speculation and the token digest. The digest covers
the first 64 post-seed token IDs per prompt as
little-endian u32. Timing includes the last speculative call even if it
produced extra tokens. The denominator is 320 retained IDs.

Both Fq3p5 runs and both control runs matched the plain target on **320/320**
IDs for each model. The SHA-256 digests were

- MiniCPM5-15B-A2.5B Q4_K_M and DSpark — `828db09cd0f279b5cb60b5f63d326a212c1cb1c766817c275008824797e6cb95`
- Qwen4-35B-A3B UD-Q4_K_S and BF16 DFlash2 — `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`

These are exact token checks. They do not establish zero ULP on target
logits, sampled-distribution parity or cross-backend numerical quality.
No target verification or acceptance rule changed.

Each cell gives total decode **ms / tok/s**. A uses `OXE_DRAFT_QUANT=off`.
B uses `fq3p5` for the five attention output matrices. They are packed
on open, outside the timer. K=4096 for DSpark and 2048 for DFlash2.
N=2048 for both. The CPU fallback is retained. The draft tests ran after
the final projection build completed.

| Model and draft | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| MiniCPM5 DSpark | 3695.77 / 86.59 | 4322.18 / 74.04 | 4203.99 / 76.12 | 3774.57 / 84.78 |
| Qwen4 DFlash2 | 4634.12 / 69.05 | 4941.10 / 64.76 | 4564.05 / 70.11 | 4729.68 / 67.66 |

The plain runs measured 72.25 and 50.65 tok/s respectively. Switching
MiniCPM5 away from the fused Q4 draft graph costs throughput. Qwen4 won one pair and lost the other. These results do not establish a
draft speedup. Keep the option off by default. No caches were flushed between
arms. The SLRU runs below overlapped local compilation.

## Bounded Qwen4 Metal experts

Repeat `metal_plain_320` on the same Qwen4 target without a draft file.
A uses `OXE_METAL_SLRU_MB=0`, B uses `8192`. Every arm produced the
same 320-token Qwen4 digest above.

| Measure | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Decode ms | 6279.72 | 17531.26 | 14198.85 | 6351.06 |
| Retained tok/s | 50.96 | 18.25 | 22.54 | 50.39 |
| Decode slab hits | full | 89194/102400 | 89194/102400 | full |
| Hit rate | full | 87.10% | 87.10% | full |

The graph still requires admission of the direct 18.06 GiB R4 mapping.
The cap applies to Metal expert buffers per context. File cache, host
pages, dense weights, KV and scratch are separate. The fixed decode
allocation including overflow was 8,062,500,864 B. One more layer
window is reserved for prefill. Wide prompt bands stage one full layer
at a time with GPU release and host publication events. There were no
decode spills. A cold slab enters probation. Hits promote to the protected
segment, capped at three quarters of each layer. The route union is pinned
before eviction.

The exact Metal router runs after attention. A separate shared FFN
submission can overlap host copies from the mapped sidecar. Page faults
may require SSD reads. Physical SSD bytes and overlap duration were not
instrumented. The same layer's attention is a dependency of routing.
Per-layer synchronization and copies make this path slower.

In a separate run, device allocated bytes rose from 10,744,283,136 at
step 16 to 11,908,120,576 after exercising longer prompts. The
`metal_warm_replay` test therefore repeats all five shapes in the same
context. Both passes matched the plain digest. At step entries 321–640
Metal reported 11,908,120,576 B at the start, peak and end, **0 B growth**
across the sampled warm replay. Weak references found **0/41** decode
expert buffers still live after context destruction. This check excludes
transient peaks inside commands and does not constitute a process-wide
leak audit.

## OXEZ-LUTH on a complete Q6_K head

Build `luth_q6.mm` from `crates/oxez/bench` using the command in its
header. Pipe the output of `cargo run --locked --release -p oxez --example
luth_fixture -- "$GGUF"` into the executable from the shader directory.
The fixture locates MiniCPM5's 130560 × 2048 Q6_K output tensor by name
and size. Omitting the argument selects the smaller repeated synthetic tile.

Each thread decodes one stream. A 256-thread group caches a 10-bit
two-symbol table. Two vector loads cover eight codes even at the
longest code length and maximum start shift. The harness checks all
219,340,800 reconstructed bytes after every dispatch. **Zero differing
bits** across the raw, scalar and paired runs.

One warmup process preceded the measured process. Each arm drops five
dispatches and takes the median of seven. Rates count raw decimal GB
per GPU second. The order is raw, scalar, paired, paired, scalar, raw.

| Kernel | First ms | First GB/s | Second ms | Second GB/s |
|---|---:|---:|---:|---:|
| Raw copy | 6.78842 | 32.3110 | 4.01708 | 54.6020 |
| Scalar lookup | 11.56837 | 18.9604 | 11.57496 | 18.9496 |
| Paired lookup | 4.19725 | 52.2582 | 4.19996 | 52.2245 |

The paired decoder reached about 2.75× scalar throughput. Streams used
255,165,472 B plus a 261,120 B index, 16.45% larger than raw before the
table. The raw control varied substantially. [Wave 4](V011-WAVE4-APPLE-M4-MEGA-1.md)
reported 44.84 GB/s raw and 18.16 GB/s sequential rANS for a fused dot
product measured through wall-clock completion. This decoder writes
unpacked bytes and omits the dot, so those historical rates cannot serve
as a matched speedup baseline. No runtime compression default changes.

## Local verification

The formatting check, both environment documentation tests, CLI
environment scrubbing, the startup registry uniqueness test, record_step,
25 FITQ unit tests, six ignored Metal FITQ tests and the standalone C++
SLRU policy test passed. Targeted Clippy completed with warnings. The
tracked-tree scan reported zero findings. These are local checks on
Apple Silicon. No release or new default model qualification is implied.
