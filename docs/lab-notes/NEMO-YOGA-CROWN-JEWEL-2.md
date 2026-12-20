# Nano 95B on Yoga with resident MTP drafts and a cold-miss gate

**Keep both controls opt-in.** K=4 eliminated block 40 demand misses. It gave the highest greedy decode rate in this run, 5.106 tok/s over four equal outputs. Its sampled decode rate fell to 4.115 tok/s against 4.294 for all-off MTP. Across all eight requests its wall throughput was essentially tied with MTP. This is one pass per configuration, with adaptive drafting and no uncertainty estimate.

The two-miss gate hurt long copies. On the greedy warm edit it turned eight verification rounds into 79 and cut decode from 8.673 to 3.921 tok/s. The gate omitted 8,793 distinct first-layer cold keys over eight requests, yet total trunk misses rose from 97,274 to 101,895. A lane dropped now may need verification again in a later round. The combined arm also lost throughput against MTP.

K=4 with renormalization accepted 58/87 neural proposals (66.7%). Original weights accepted 121/209 (57.9%). Keep renormalization when filtering. The adaptive controller chose different proposal counts, so this comparison measures the policy in use and cannot isolate a causal effect on identical proposals.

## Test setup

- Lenovo Yoga, Snapdragon X Elite X1E80100, 12 CPU cores, Linux aarch64, 30.7 GiB RAM. CPU only. No DSP or STQ pack used.
- NemoChonk-Nano-95B-A7B-Preview, four local safetensors shards, default BF16 dense path, MXFP4 routed experts. The cache is writable, so the run used a private copy of the 49,627,721,728-byte `nemochonk-95b-v2.pack` on encrypted Btrfs. The ext4 original stayed untouched. Do not compare absolute I/O times to runs on that filesystem.
- Based on `286dcf78a70ce9694d582d2ee81cc35cfd3caf94`. One final `cargo build --locked --release -p server --bin oxe-server -j 6` binary across all tables, SHA-256 `da1c0a7081894b8d2a6ed2f49814c58bd737b611e1e896b7a494a756d18e5fbd`. Preliminary runs were discarded after finding the server hardcoded sampled speculation off for Nano and the first edit did not reuse a prefix. The corrected binary honors explicit `--mtp-sampled` on Nano. Its default remains off.
- Each arm started a new server in a fresh systemd user scope with `MemoryMax=23G` and `MemorySwapMax=0`. A private NEMOLF02 hotset with zero counts preloaded block 40 IDs 0 through 191 and no trunk experts. No cache flush between requests. An empty block 40 partition will stay empty under resident-only drafting without a warm source.
- Server arguments included `--engine nemochonk --ctx-size 2048 --spec-type mtp --spec-draft-n-max 23 --mtp-sampled --echo off --no-idle-reprefill` and the private `--flash-hotset`. Set `OXE_NEMO_MTP_MAX_DEPTH=3`, `OXE_NEMO_SAM_MAX_DRAFT=23`, and `OXE_NEMO_PACK_CACHE` to the copy.
- Loopback `/completion`, strict, 128 output IDs each, `return_tokens`, `ignore_eos` and `cache_prompt` true, seed 42. Greedy first with `exactness=true`, then T=0.7, in table order. Plain uses request `spec_draft_n_max=0` with identical arena and teacher state. Other arms use 3 for prose, Rust and reasoning (31, 47 and 44 prompt tokens), 23 for Edit. Prime Edit with the first 160 IDs from `/tokenize` with special tokens enabled and one output token. Every timed edit reused 160 IDs and prefilled 15. Each ungated speculative edit had four width-24 SAM passes. The gate shortened all width-24 attempts.
- MTP has all new switches unset. K0 and K4 use `OXE_NEMO_DRAFT_RESIDENT_K=0` and `4`. Gate uses `OXE_NEMO_MISS_GATE=on` with the default per-lane budget of two. Both combines K4 with Gate. Raw adds `OXE_NEMO_DRAFT_RAW=1` to K4 alone.
- Wall rate divides 128 by monotonic HTTP request time including prefill, excluding startup and the edit prime. Decode uses server `predicted_per_second`. Aggregate rates use total tokens divided by total time. Draft ms sums timed neural attempts including the head. Verify ms sums trunk, prefix restoration on gate truncation, head and winner comparisons. Accepted per round shows server `draft_n_accepted` divided by verify bursts, including SAM. For sampling it counts greedy matches before sampler rewind. Neural totals sum depth counters after gating. Saved counts unique cold keys omitted at block 3, without extrapolating to later layers or physical SSD reads.
- RSS is the process high-water mark through the request. Sampled `VmHWM` and `VmSwap` every 100 ms. CMA figures use the kernel reserved pool’s available, allocated and released page counters. Each server received SIGTERM and was awaited through exit 0.

## Exactness

All 48 speculative requests executed verification. All 6,144 IDs matched the corresponding Plain arrays element by element. All 24 greedy receipts matched Plain bit for bit, including the FP32 top score. Sampling draws from each verified target row in serial RNG order and rewinds unused proposals on divergence. These receipts cover the listed prompts and seed. They do not measure every vocabulary logit. Miniature checkpoint tests separately compare all logit bits, GDP, DSA KV, hidden state and rewind against serial decoding.

## Greedy results

| Arm | Prompt | Wall tok/s | Decode tok/s | Draft ms | Verify ms | Accepted per round | MTP misses | Decode misses | Saved | RSS KiB |
|---|---|---|---|---|---|---|---|---|---|---|
| Plain | Prose | 4.504 | 5.43 | 0.000 | 0.000 | — | 0 | 5638 | 0 | 20759268 |
| Plain | Rust | 3.128 | 3.594 | 0.000 | 0.000 | — | 0 | 12409 | 0 | 20809180 |
| Plain | Reasoning | 2.716 | 3.0 | 0.000 | 0.000 | — | 0 | 13892 | 0 | 20814460 |
| Plain | Edit | 3.644 | 3.882 | 0.000 | 0.000 | — | 0 | 10010 | 0 | 20918944 |
| MTP | Prose | 4.597 | 5.505 | 142.491 | 22862.807 | 0/126 | 69 | 5681 | 0 | 20780072 |
| MTP | Rust | 3.479 | 4.024 | 175.581 | 31356.475 | 6/120 | 84 | 12615 | 0 | 20839468 |
| MTP | Reasoning | 3.237 | 3.686 | 248.431 | 34127.895 | 17/109 | 95 | 15282 | 0 | 20846580 |
| MTP | Edit | 7.677 | 8.673 | 10.309 | 14440.285 | 119/8 | 4 | 8273 | 0 | 20993584 |
| K0 | Prose | 4.381 | 5.085 | 86.494 | 24829.122 | 0/126 | 0 | 5657 | 0 | 20780400 |
| K0 | Rust | 3.437 | 3.958 | 61.999 | 32008.896 | 3/123 | 0 | 12594 | 0 | 20844116 |
| K0 | Reasoning | 3.272 | 3.724 | 56.567 | 33967.990 | 8/118 | 0 | 14653 | 0 | 20867688 |
| K0 | Edit | 7.778 | 8.913 | 4.015 | 13990.551 | 119/8 | 0 | 8250 | 0 | 20982548 |
| K4 | Prose | 4.677 | 5.586 | 62.383 | 22618.387 | 0/126 | 0 | 5655 | 0 | 20780588 |
| K4 | Rust | 3.47 | 4.002 | 80.662 | 31625.075 | 3/123 | 0 | 12543 | 0 | 20839572 |
| K4 | Reasoning | 3.456 | 3.971 | 294.902 | 31612.279 | 37/89 | 0 | 15039 | 0 | 20866344 |
| K4 | Edit | 8.483 | 9.738 | 4.074 | 12952.327 | 119/8 | 0 | 7503 | 0 | 20995028 |
| Gate | Prose | 4.142 | 4.803 | 622.263 | 25785.305 | 8/118 | 255 | 5696 | 166 | 20802560 |
| Gate | Rust | 3.355 | 3.843 | 1404.909 | 31668.178 | 19/107 | 467 | 12608 | 554 | 20839508 |
| Gate | Reasoning | 3.014 | 3.394 | 373.119 | 36913.188 | 1/125 | 145 | 14874 | 298 | 20869168 |
| Gate | Edit | 3.702 | 3.921 | 8.442 | 32060.212 | 47/79 | 3 | 12920 | 2996 | 20987748 |
| Both | Prose | 4.538 | 5.415 | 113.181 | 23297.991 | 0/126 | 0 | 5651 | 57 | 20785376 |
| Both | Rust | 3.454 | 3.974 | 547.557 | 31435.263 | 8/118 | 0 | 12370 | 278 | 20844560 |
| Both | Reasoning | 3.225 | 3.697 | 200.392 | 34059.727 | 3/123 | 0 | 14315 | 292 | 20851524 |
| Both | Edit | 4.485 | 4.807 | 4.104 | 26219.375 | 70/56 | 0 | 10651 | 1723 | 20988608 |
| Raw | Prose | 4.273 | 4.944 | 70.250 | 25582.808 | 0/126 | 0 | 5653 | 0 | 20779604 |
| Raw | Rust | 3.388 | 3.926 | 89.403 | 32207.281 | 3/123 | 0 | 12537 | 0 | 20843368 |
| Raw | Reasoning | 3.386 | 3.862 | 613.737 | 32366.397 | 67/60 | 0 | 16863 | 0 | 20873120 |
| Raw | Edit | 7.932 | 8.991 | 6.466 | 13829.876 | 119/8 | 0 | 8394 | 0 | 21002440 |

## Sampled results

| Arm | Prompt | Wall tok/s | Decode tok/s | Draft ms | Verify ms | Accepted per round | MTP misses | Decode misses | Saved | RSS KiB |
|---|---|---|---|---|---|---|---|---|---|---|
| Plain | Prose | 3.234 | 4.31 | 0.000 | 0.000 | — | 0 | 10529 | 0 | 20948848 |
| Plain | Rust | 3.566 | 4.091 | 0.000 | 0.000 | — | 0 | 11380 | 0 | 20948848 |
| Plain | Reasoning | 3.32 | 3.771 | 0.000 | 0.000 | — | 0 | 13495 | 0 | 20948848 |
| Plain | Edit | 4.834 | 5.206 | 0.000 | 0.000 | — | 0 | 7134 | 0 | 20948848 |
| MTP | Prose | 3.346 | 3.728 | 294.917 | 33726.334 | 10/116 | 138 | 14263 | 0 | 20993584 |
| MTP | Rust | 3.049 | 3.482 | 452.249 | 35914.478 | 26/100 | 179 | 17049 | 0 | 20993584 |
| MTP | Reasoning | 3.165 | 3.603 | 625.282 | 34068.884 | 36/91 | 237 | 16581 | 0 | 20993584 |
| MTP | Edit | 8.645 | 10.146 | 19.767 | 12555.162 | 119/8 | 5 | 7530 | 0 | 20993584 |
| K0 | Prose | 3.294 | 3.638 | 69.824 | 34790.451 | 0/126 | 0 | 14447 | 0 | 20982548 |
| K0 | Rust | 2.68 | 2.998 | 152.237 | 42191.899 | 10/116 | 0 | 17557 | 0 | 20982548 |
| K0 | Reasoning | 2.891 | 3.238 | 60.475 | 39083.654 | 4/122 | 0 | 17423 | 0 | 20982548 |
| K0 | Edit | 8.265 | 9.729 | 3.888 | 13108.541 | 119/8 | 0 | 7459 | 0 | 20982548 |
| K4 | Prose | 2.912 | 3.157 | 112.199 | 40097.748 | 2/124 | 0 | 13001 | 0 | 20995028 |
| K4 | Rust | 3.197 | 3.692 | 60.921 | 34271.127 | 6/120 | 0 | 14673 | 0 | 20995028 |
| K4 | Reasoning | 3.092 | 3.466 | 323.707 | 34767.381 | 28/98 | 0 | 15392 | 0 | 20995028 |
| K4 | Edit | 9.013 | 10.425 | 4.615 | 12232.916 | 119/8 | 0 | 6642 | 0 | 20995028 |
| Gate | Prose | 3.175 | 3.499 | 1392.547 | 34934.911 | 0/126 | 584 | 13749 | 881 | 20987748 |
| Gate | Rust | 3.011 | 3.413 | 437.417 | 36744.897 | 1/125 | 133 | 14531 | 276 | 20987748 |
| Gate | Reasoning | 2.658 | 2.962 | 1610.605 | 41304.045 | 4/122 | 567 | 16831 | 1163 | 20987748 |
| Gate | Edit | 4.314 | 4.61 | 9.143 | 27455.148 | 53/73 | 3 | 10686 | 2459 | 20987748 |
| Both | Prose | 3.464 | 3.847 | 976.866 | 32049.738 | 1/125 | 0 | 11964 | 1024 | 20988608 |
| Both | Rust | 3.374 | 3.867 | 247.509 | 32560.658 | 2/124 | 0 | 12719 | 282 | 20988608 |
| Both | Reasoning | 3.207 | 3.635 | 569.647 | 34359.378 | 6/120 | 0 | 14349 | 631 | 20988608 |
| Both | Edit | 5.629 | 6.212 | 16.343 | 20271.838 | 78/48 | 0 | 8581 | 1226 | 20988608 |
| Raw | Prose | 2.55 | 2.749 | 384.304 | 45005.196 | 23/104 | 0 | 16859 | 0 | 21002440 |
| Raw | Rust | 3.032 | 3.432 | 231.241 | 36684.583 | 28/98 | 0 | 16937 | 0 | 21002440 |
| Raw | Reasoning | 2.879 | 3.224 | 187.635 | 38829.074 | 14/112 | 0 | 18137 | 0 | 21002440 |
| Raw | Edit | 8.113 | 9.251 | 4.234 | 13791.611 | 119/8 | 0 | 7482 | 0 | 21002440 |

## Totals over eight requests per arm

| Arm | Wall tok/s | Decode tok/s | MTP accepted | MTP proposed | Resident hits | Cold skips | Checks | Truncations | Dropped | Saved | MTP misses | Decode misses |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain | 3.506 | 4.026 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 84487 |
| MTP | 3.995 | 4.576 | 75 | 115 | 0 | 0 | 0 | 0 | 0 | 0 | 811 | 97274 |
| K0 | 3.815 | 4.324 | 7 | 33 | 0 | 789 | 0 | 0 | 0 | 0 | 0 | 98040 |
| K4 | 4.0 | 4.557 | 58 | 87 | 648 | 1371 | 0 | 0 | 0 | 0 | 0 | 90448 |
| Gate | 3.338 | 3.719 | 31 | 38 | 0 | 0 | 570 | 544 | 3646 | 8793 | 2157 | 101895 |
| Both | 3.778 | 4.279 | 14 | 19 | 1976 | 4010 | 400 | 388 | 2434 | 5513 | 0 | 90600 |
| Raw | 3.733 | 4.21 | 121 | 209 | 956 | 2114 | 0 | 0 | 0 | 0 | 0 | 102862 |

## Memory and shutdown

| Arm | CMA pages before | After | Alloc Δ | Release Δ | Peak RSS KiB | Swap KiB | Exit |
|---|---|---|---|---|---|---|---|
| Plain | 506640 | 506640 | 0 | 0 | 20948848 | 0 | 0 |
| MTP | 506640 | 506640 | 0 | 0 | 20993584 | 0 | 0 |
| K0 | 506640 | 506640 | 0 | 0 | 20982548 | 0 | 0 |
| K4 | 506640 | 506640 | 0 | 0 | 20995028 | 0 | 0 |
| Gate | 506640 | 506640 | 0 | 0 | 20987748 | 0 | 0 |
| Both | 506640 | 506640 | 0 | 0 | 20988608 | 0 | 0 |
| Raw | 506640 | 506640 | 0 | 0 | 21002440 | 0 | 0 |

## Plain receipts

SHA-256 of 128 little-endian u32 token IDs. Greedy score hashes use the server’s `pos_token_top1_f32` receipt.

| Prompt | T | IDs | Score hash |
|---|---|---|---|
| Prose | 0 | d5d5a0dfd1cb3db8ab45d9d6558e53cc7ac74aedc40e1fb6b0adcf44fcaaedfa | fb310bd303c20291c6744dbc96902311bf56287f102c98e503a9bfc32fba6ac3 |
| Prose | 0.7 | ba8216e700a8e929bbb1082ce13e49c171fb7e619dc032aa0653abb47fd8953a | — |
| Rust | 0 | dedec4fb420a15b4afd63502955922e35d2b6bbe2434aeef02c85591856ddcbc | 0957be589e07496d2d3d501cac81ccdbe2e6d8ea33488e3f0a5579073addf074 |
| Rust | 0.7 | 121dacb1fd871ba46fd920f3e6c79824a8c0f7a09d519fe2da1280299046a79b | — |
| Reasoning | 0 | 680d9a80ed80efd080bdda46e2692e403da6f3fee39e93562edd8821bf07197c | 0b26d9add2ddc09b070272fe647833fae93b280bccda36ddcb895abc2c85bb12 |
| Reasoning | 0.7 | 8395d4d56f0346e54019eba3ecc231341bc40498db25e24448d811f497a0cc89 | — |
| Edit | 0 | 14d514af2a0ac90080454618b03eeba853ae244fead8db06477065e02704b213 | 55216ea00204aa8d0eb7707ecdcd3ab07d7822cf089e74c958af7b46c6741d2c |
| Edit | 0.7 | 14d514af2a0ac90080454618b03eeba853ae244fead8db06477065e02704b213 | — |

## Prompts

### Prose

```text
Chapter One

The last train left Oslo at midnight, carrying a single passenger who had never seen snow. When the conductor asked for her ticket, she
```

### Rust

```text
// Implement an LRU cache in Rust with a HashMap and a VecDeque. Include tests.
use std::collections::{HashMap, VecDeque};

pub struct LruCache<K, V> {
    capacity: usize,
```

### Reasoning

```text
A box contains five blue, seven red and nine white balls. Draw four balls without replacement. Find the probability that all three colors appear. Show each step and verify the result by a second method.

Solution: Let
```

### Edit

```text
Repeat this Rust source verbatim, changing only INDEX_13 to LAST.

pub const INDEX_0: usize = 0;
pub const INDEX_1: usize = 1;
pub const INDEX_2: usize = 2;
pub const INDEX_3: usize = 3;
pub const INDEX_4: usize = 4;
pub const INDEX_5: usize = 5;
pub const INDEX_6: usize = 6;
pub const INDEX_7: usize = 7;
pub const INDEX_8: usize = 8;
pub const INDEX_9: usize = 9;
pub const INDEX_10: usize = 10;
pub const INDEX_11: usize = 11;
pub const INDEX_12: usize = 12;
pub const INDEX_13: usize = 13;

Edited Rust source:
pub
```
