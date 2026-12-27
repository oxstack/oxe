# W3.3 · Resident FITQ 2.0 on Apple M4 Pro

Base `08c517e0`, macOS arm64, 48 GiB unified memory. **Experimental.**
The four-row kernel improved by 5.9% but missed 630 µs and Q4_K.
Synchronous projection dispatch was slower than CPU on the small fixture.
Keep `OXE_FITQ2` off by default. Use `auto` for admission with CPU fallback
or `on` to require admission. `OXE_METAL=off` forces CPU.

## Isolated projection

GPU µs, K=2048, N=65536. Each cell is the median of five warm trials
after three warmups, 18 dispatches per trial. The two comparisons ran
nested in the order old, new, Q4_K, new, new, Q4_K, new, old. The Q4_K
probe pools its two repetitions. M=25 sums 16 and 9 in each trial.

| M | Old A1 | New B1 | New B2 | Old A2 | Q4_K A1 | New B1 | New B2 | Q4_K A2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 332.637 | 336.062 | 335.845 | 336.810 | 417.915 | 335.817 | 335.956 | 419.135 |
| 4 | 796.993 | 750.623 | 751.028 | 798.993 | 660.366 | 750.616 | 750.704 | 660.382 |
| 8 | 1048.854 | 1052.572 | 1052.692 | 1048.775 | 1209.113 | 1052.630 | 1052.197 | 1209.216 |
| 25 | 4736.630 | 2984.500 | 2983.759 | 4739.984 | 4337.342 | 2985.350 | 2986.174 | 4338.743 |

The old and new FITQ probes called the respective `oxe_fitq_head` bridges
on identical seeded synthetic weights and A8 inputs. Output checksums
agreed. Q4_K used the separate `linear_bandwidth` synthetic control.
Four SIMD groups now share a 128-channel tile, each decoding a different
K block once for all four rows. Each group folds one row in CPU block
order. Padding to eight rows cost about 1052 µs. More unrolling increased
register demand without a timing win. For 9–15 rows the second matrix
panel duplicates the last valid row internally and suppresses extra stores.

## Strict session

The signed testkit checkpoint has four layers, hidden and FFN width 128,
two active experts and 128 vocabulary entries. Release `metal_fitq_end_to_end`
ran CPU, Metal, Metal, CPU on warm mappings with fresh sessions. Each
arm took the median of five runs after two warmups. These are means of
the two arm medians. Decode includes full logits. Verify includes recursive
drafting and target verification, with rewind and replay checked separately.

| Work | ARM64 CPU | Resident Metal | CPU time / Metal time |
|---|---:|---:|---:|
| Prefill 25 | 2.482 ms | 15.045 ms | 0.165× |
| Decode 8 | 1.747 ms | 54.004 ms | 0.032× |
| MTP-3 step | 0.872 ms | 19.407 ms | 0.045× |

Peak observed Metal allocation was 7,061,504 bytes (6.73 MiB) versus
737,280 bytes with the queue initialized on CPU. Samples of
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
  25, rotation on and off, and 400-channel unrotated tails. The server
  `fitq-testkit` test `metal_fitq_materialized_state` compared committed
  bytes with CPU, restored FITQ2ST2, rewound speculation and checked replay.
- GGUF Qwen4 35B A3B Q4_K_S `metal_plain_320`, five strict prompts with
  64 output tokens each, matched the [prior digest](V011-ROUND9-APPLE-M4-FINAL.md)
  `73f0b7ef9520605ede9f85261fff2b5aebd8daf4ceb1ba0680d9ca3f50063902`.
  This checks token regression. It does not establish full-model FITQ speed.
- Formatting and workspace Clippy used CI Rust 1.100.1. Linux x86_64
  cross-check passed. ARM64 Linux linking needs ELF ggml archives.
  The available production archives were Mach-O.
