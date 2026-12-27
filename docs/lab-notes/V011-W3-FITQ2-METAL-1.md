# W3.3 · Resident FITQ 2.0 on Apple M4 Pro

Base `08c517e0`, macOS arm64, 48 GiB unified memory. **Experimental.**
The four-row kernel fell from 798.676 to 577.520 µs (27.7% less GPU
time, mean of the two arm medians). In the Q4_K pair FITQ took 578.159 µs
versus 660.099 µs. Both FITQ pairs cleared 630 µs.
Synchronous projection dispatch was slower than CPU on the small fixture.
Keep `OXE_FITQ2` off by default. Use `auto` for admission with CPU fallback
or `on` to require admission. `OXE_METAL=off` forces CPU.

## Isolated projection

GPU / amortized wall µs, K=2048, N=65536. Each FITQ trial includes one host
panel preparation, submit, wait and readback per 18 dispatches. The GGUF
control preloads input and times submission through completion. Each
FITQ cell is the median of five trials after three warmups. The two comparisons ran
nested in the order old, new, Q4_K, new, new, Q4_K, new, old. The Q4_K
probe pools its two repetitions. M=25 sums 16 and 9 in each trial.

| Arm | M=1 | M=4 | M=8 | M=25 |
|---|---:|---:|---:|---:|
| old | 335.039/344.157 | 797.340/810.553 | 1050.546/1062.898 | 4737.694/4765.370 |
| new | 334.215/342.282 | 577.359/588.194 | 1052.056/1064.780 | 2981.019/3007.505 |
| Q4_K | 418.624/427.683 | 660.419/668.695 | 1209.171/1218.352 | 4342.850/4373.671 |
| new | 336.139/345.426 | 577.644/588.132 | 1053.310/1064.442 | 2984.190/3011.470 |
| new | 335.808/346.282 | 578.674/590.819 | 1053.535/1065.738 | 2981.093/3011.928 |
| Q4_K | 418.414/429.849 | 659.778/670.106 | 1210.051/1220.450 | 4338.463/4358.490 |
| new | 336.278/346.532 | 577.681/588.400 | 1053.562/1066.745 | 2984.454/3011.789 |
| old | 335.882/346.403 | 800.012/812.144 | 1051.174/1064.303 | 4742.657/4770.262 |

Build the test executable with
`cargo test --release --locked -p oxe-metal --lib --no-run`.
Pass its path to `python3 -I tools/lab/m4-night/fitq2_abba.py` from the
checkout root. The harness compiles each revision's native bridge in a
temporary directory. Release tests used LTO off and eight codegen units.

The old and new FITQ probes called the respective `oxe_fitq_head` bridges
on identical seeded synthetic weights and A8 inputs. Output checksums
agreed. Q4_K used the separate `linear_bandwidth` synthetic control.
Four SIMD groups now share a 128-channel tile, each decoding a different
K block once for all four rows. Each group folds one row in CPU block
order. Padding to eight rows cost about 1052 µs. Extra unrolling also lost.
Splitting K alone took about 751 µs. The quad path now sign-extends each
A8 byte once on the host and appends the original FP32 scales. This uses
2,064 bytes per block in the existing 2,176-byte scratch allowance and
removes repeated byte conversion from the GPU inner loop. For 9–15 rows
the second matrix panel duplicates the last valid row internally and
suppresses extra stores.

## Strict session

The signed testkit checkpoint has four layers, hidden and FFN width 128,
two active experts and 128 vocabulary entries. Release `metal_fitq_end_to_end`
ran CPU, Metal, Metal, CPU on warm mappings with fresh sessions. Each
arm took the median of five runs after two warmups. These are means of
the two arm medians. Decode includes full logits. Verify includes recursive
drafting and target verification, with rewind and replay checked separately.

| Work | ARM64 CPU | Resident Metal | CPU time / Metal time |
|---|---:|---:|---:|
| Prefill 25 | 2.503 ms | 14.993 ms | 0.167× |
| Decode 8 | 1.802 ms | 52.961 ms | 0.034× |
| MTP-3 step | 0.877 ms | 19.318 ms | 0.045× |

Over eight decode steps CPU averaged 4,441 tok/s and Metal 151 tok/s.
Peak observed Metal allocation was 7,061,504 bytes (6.73 MiB) versus
737,280 bytes with the queue initialized in the CPU arm. Samples of
`currentAllocatedSize` after binding and after each run exclude any
unsampled transient peak. Packed trunk, expert and output weights stay
mapped. Activation preparation, exact tensors, routing, nonlinearities,
KV and recurrence remain on CPU. Each projection waits for completion.
The next performance test should batch independent gate and up submissions.
No native 35B FITQ2 checkpoint was available and temporary storage was
insufficient for conversion. These timings apply only to the fixture.

## Checks

- Release `qwen4exp` ignored `metal_fitq` tests checked finite bitwise logits
  and top two against ARM64 across the six mixed codes, widths 1–16 and
  25, rotation on and off, and 400-channel unrotated tails. Quad tests
  also alternated layouts with signed extremes across 1–64 K blocks.
  A fresh process reused the same 220,288-byte pipeline archive. A
  deliberately corrupted temporary archive was rebuilt on the next run.
- The server `fitq-testkit` test `metal_fitq_materialized_state` compared committed
  bytes with CPU, restored FITQ2ST2, rewound speculation and checked replay.
- GGUF Qwen4 35B A3B Q4_K_S `metal_plain_320`, five strict prompts with
  64 output tokens each, matched the [prior digest](V011-ROUND9-APPLE-M4-FINAL.md)
  `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`.
  A separate old/new/new/old GGUF sweep at M=1, 4, 8 and 16 saw at
  most 0.1% higher mean GPU time for Q4_K and Q6_K. At M=4 Q4_K took
  659.283 versus 659.562 µs and Q6_K took 751.441 versus 750.466 µs.
- Formatting and workspace Clippy used CI Rust 1.100.1. Linux x86_64
  cross-check passed. ARM64 Linux linking needs ELF ggml archives.
  The available production archives were Mach-O.
