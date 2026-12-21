# OXQ3P002 on Snapdragon X Plus

**Experimental and off by default.** Both formats beat native Q4_K
for isolated down projections. Neither met all three latency targets.
The end-to-end comparisons below use G32. Neither layer protection
alone nor keeping the native gate reliably preserved DSpark acceptance
across the tested prompts.

In the repeat, E kept at least 96% of native draft acceptance on all
four prompts, yet Rust DSpark throughput fell 2.8% and Rust acceptance
fell from 62.42% to 60.54%. C lost 10.0% Rust throughput in the repeat
after gaining 8.4% in the first series. Neither passed the zero Rust
regression gate. Keep both configurations opt-in.

[Implementation and benchmark sources](https://github.com/oxstack/oxe/tree/fe46757225ce6a7d8f91229d65fcc0664e4256db).
The measurements use this revision on top of the head of #577 before
integrating the subsequent main branch changes.

## Format and conversion

`OXE_CPM5_OXQ3P_PATH` opts into an immutable CPU sidecar for MiniCPM5
`:fast` decode. Strict prefill and decode and the turbo preset keep the
native weights. The loader still accepts OXQ3P001. In the 128-byte v2
header, bytes 0–7 identify OXQ3P002, 8–71 contain the ASCII model digest,
72–75 hold the little-endian 27-bit layer mask (bit zero selects block 1),
76 selects gate/up/down in bits 0/1/2, and 77 holds the group size.
The remaining bytes are zero. Up and down must appear together.

Both conversions cover blocks 3–24 and retain native blocks 1, 2, 25,
26 and 27, including the final DSpark tap. C converts gate, up and down.
E keeps every gate native. Each expert balances up rows and down columns
with reciprocal channel factors before quantization. This identity holds
in real arithmetic. FP32 rounding, weight quantization and Q8_K activation
quantization can all change outputs. The scale search uses equal weights,
eight signed starts, four least-squares updates and final rounding against
the stored FP16 scale times the signed multiplier.

| Seven workers | Sidecar bytes including header | Conversion seconds | Weight SQNR |
|---|---:|---:|---:|
| C G32 | 4,584,898,688 | 40.751 | 15.87 dB |
| E G32 | 3,056,599,168 | 29.217 | 15.87 dB |

SQNR pools signal and squared error energy over converted projections
against their folded FP32 values. It does not measure output quality.
Four-worker reruns matched both seven-worker files byte for byte.

## Single-core down projection

Core 4, 2,048 rows by 512 columns. Each run streams 64 synthetic matrices
per pass and reports the median of ten passes. The table takes the median
of three runs in microseconds. Timings include v2 activation interleaving
for paired lanes. Each worker reuses a 16.5 KiB buffer. Four-row tiles keep
all integer and floating accumulators in registers at T=4 and T=8.

| Format | Matrix bytes | T=1 | T=2 | T=4 | T=8 |
|---|---:|---:|---:|---:|---:|
| Q4_K | 589,824 | 21.426 | 26.254 | 47.206 | 78.137 |
| Q6_K | 860,160 | 33.785 | 34.917 | 60.452 | 85.285 |
| OXQ3P001 | 417,792 | 24.442 | 25.359 | 36.141 | 58.160 |
| G32 (848 bytes per panel, 3.3125 bpw) | 434,176 | 21.230 | 22.290 | 29.982 | 53.186 |
| G64 (816 bytes per panel, 3.1875 bpw) | 417,792 | 20.645 | 20.433 | 27.609 | 49.985 |

Both v2 formats beat Q4_K at T=1. Neither reached 17.5 µs at T=1
or 48 µs at T=8. Only G64 cleared 29 µs at T=4. Core 4 reported
a maximum of 2.976 GHz during this experiment.

The selected prefetch distance is **1,632 bytes**. A separate direct SDOT
harness on core 4 streamed 64 matrices initialized with byte 1 per pass.
Each cell reports the median µs per projection over three runs of 20
timed passes, with one untimed pass per run. Some passes at 2,448 bytes
exceeded 75 µs. These medians include all timed passes.

| Distance (bytes) | G32 | G64 |
|---:|---:|---:|
| 1,632 | 21.285 | 20.701 |
| 2,448 | 21.636 | 20.959 |
| 3,264 | 22.157 | 21.409 |
| 4,080 | 21.804 | 21.034 |

## End-to-end fast decode

Linux ARM64, Snapdragon X Plus, 32 GiB, GCC 16.1.1, Rust 1.100.1.
MiniCPM5-15B-A2.5B-Q4_K_M with MiniCPM5-15B-A2.5B-DSpark, native
Q4_K and Q6_K projections, F16 KV, 1,280 context slots, up to 16
verification lanes, seven workers on cores 4, 1, 5, 2, 6, 3 and 7.
Each ABBA comparison starts four fresh processes with `MemorySwapMax=0`
and the THP expert arena off. The repacked cache is reusable. OS page
cache residency is uncontrolled. The padded Rust prompt runs first and
is particularly sensitive to page faults.

Throughput is decode tok/s for 64 tokens after the prompt seed, excluding
strict prefill and charging the full final speculative pass. Prose and Rust
use 25 tokens each. The padded Rust prompt uses 32. Edit uses a 983-token
Python rename prompt. The edit row measures the first decode in that mode. Warm
edit restores the same prompt snapshot and rewinds DSpark for the second
speculative decode. Plain warm edit follows both speculative runs.
Timing and different fast continuations can change the draft counts.
Acceptance pools accepted drafts over proposed drafts, excluding the
target bonus. Retention divides each rate by its paired native rate.
Two samples per side provide limited evidence about sustained speed.

### Native vs C

| Workload | Native 1 | C 1 | C 2 | Native 2 | Native mean | C mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain padded Rust | 36.125 | 18.355 | 59.710 | 59.819 | 47.972 | 39.032 | -18.6% |
| Plain prose | 58.461 | 39.610 | 43.213 | 64.263 | 61.362 | 41.412 | -32.5% |
| DSpark prose | 55.628 | 48.078 | 42.610 | 56.550 | 56.089 | 45.344 | -19.2% |
| Plain Rust | 66.039 | 55.180 | 67.681 | 66.789 | 66.414 | 61.430 | -7.5% |
| DSpark Rust | 79.867 | 64.321 | 74.239 | 74.149 | 77.008 | 69.280 | -10.0% |
| Plain edit | 63.413 | 68.411 | 63.804 | 63.962 | 63.688 | 66.108 | +3.8% |
| DSpark edit | 52.589 | 53.516 | 54.023 | 60.182 | 56.386 | 53.770 | -4.6% |
| DSpark warm edit | 69.715 | 54.333 | 67.574 | 62.796 | 66.255 | 60.953 | -8.0% |
| Plain warm edit | 65.505 | 66.571 | 70.385 | 65.869 | 65.687 | 68.478 | +4.2% |
| Peak RSS (GiB) | 9.208 | 12.892 | 12.864 | 9.221 | 9.214 | 12.878 | +39.8% |

| Workload | Native accepted/drafted | C accepted/drafted | Retention |
|---|---:|---:|---:|
| DSpark prose | 50/130 (38.46%) | 48/99 (48.48%) | 126.06% |
| DSpark Rust | 98/161 (60.87%) | 88/162 (54.32%) | 89.24% |
| DSpark edit | 72/150 (48.00%) | 70/150 (46.67%) | 97.22% |
| DSpark warm edit | 79/140 (56.43%) | 79/140 (56.43%) | 100.00% |

### Native vs E

| Workload | Native 1 | E 1 | E 2 | Native 2 | Native mean | E mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain padded Rust | 66.706 | 20.008 | 41.045 | 63.248 | 64.977 | 30.526 | -53.0% |
| Plain prose | 68.500 | 49.483 | 71.222 | 58.908 | 63.704 | 60.352 | -5.3% |
| DSpark prose | 46.009 | 49.798 | 51.407 | 57.649 | 51.829 | 50.602 | -2.4% |
| Plain Rust | 63.368 | 57.554 | 73.829 | 70.797 | 67.082 | 65.691 | -2.1% |
| DSpark Rust | 74.545 | 70.254 | 86.035 | 86.286 | 80.416 | 78.144 | -2.8% |
| Plain edit | 60.495 | 66.107 | 66.261 | 66.393 | 63.444 | 66.184 | +4.3% |
| DSpark edit | 57.189 | 65.539 | 55.264 | 63.921 | 60.555 | 60.401 | -0.3% |
| DSpark warm edit | 63.762 | 71.124 | 64.038 | 62.114 | 62.938 | 67.581 | +7.4% |
| Plain warm edit | 64.557 | 67.972 | 68.045 | 66.849 | 65.703 | 68.008 | +3.5% |
| Peak RSS (GiB) | 9.215 | 11.681 | 11.675 | 9.221 | 9.218 | 11.678 | +26.7% |

| Workload | Native accepted/drafted | E accepted/drafted | Retention |
|---|---:|---:|---:|
| DSpark prose | 41/151 (27.15%) | 42/119 (35.29%) | 129.99% |
| DSpark Rust | 98/157 (62.42%) | 89/147 (60.54%) | 96.99% |
| DSpark edit | 78/144 (54.17%) | 77/148 (52.03%) | 96.05% |
| DSpark warm edit | 76/154 (49.35%) | 82/168 (48.81%) | 98.90% |

## Earlier ABBA observations

The first series preceded the addition of the final plain warm replay and
the switch to fixed-size Rust slice chunks. It used the same assembly,
sidecars and speculative workload. The tables above use the pinned F2 build before merging main.
Both series are shown because the fast continuations, page residency and
timings varied substantially.

### Earlier native vs C

| Workload | Native 1 | C 1 | C 2 | Native 2 | Native mean | C mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain padded Rust | 29.235 | 16.606 | 50.975 | 30.850 | 30.043 | 33.791 | +12.5% |
| Plain prose | 59.673 | 46.280 | 71.967 | 47.657 | 53.665 | 59.123 | +10.2% |
| DSpark prose | 46.681 | 53.290 | 56.404 | 61.195 | 53.938 | 54.847 | +1.7% |
| Plain Rust | 65.707 | 70.453 | 77.096 | 71.333 | 68.520 | 73.775 | +7.7% |
| DSpark Rust | 75.462 | 81.018 | 78.275 | 71.534 | 73.498 | 79.647 | +8.4% |
| Plain edit | 64.907 | 69.453 | 71.880 | 66.543 | 65.725 | 70.666 | +7.5% |
| DSpark edit | 60.065 | 58.137 | 61.575 | 57.539 | 58.802 | 59.856 | +1.8% |
| DSpark warm edit | 72.732 | 75.293 | 61.929 | 54.937 | 63.834 | 68.611 | +7.5% |
| Peak RSS (GiB) | 9.199 | 12.887 | 12.882 | 9.206 | 9.203 | 12.884 | +40.0% |

| Workload | Native accepted/drafted | C accepted/drafted | Retention |
|---|---:|---:|---:|
| DSpark prose | 46/126 (36.51%) | 45/119 (37.82%) | 103.58% |
| DSpark Rust | 97/157 (61.78%) | 88/168 (52.38%) | 84.78% |
| DSpark edit | 71/150 (47.33%) | 69/141 (48.94%) | 103.39% |
| DSpark warm edit | 78/131 (59.54%) | 77/152 (50.66%) | 85.08% |

### Earlier native vs E

| Workload | Native 1 | E 1 | E 2 | Native 2 | Native mean | E mean | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain padded Rust | 65.476 | 21.699 | 57.205 | 67.713 | 66.594 | 39.452 | -40.8% |
| Plain prose | 67.266 | 62.449 | 70.548 | 70.650 | 68.958 | 66.499 | -3.6% |
| DSpark prose | 61.770 | 47.835 | 57.769 | 61.745 | 61.758 | 52.802 | -14.5% |
| Plain Rust | 70.457 | 64.313 | 73.347 | 69.200 | 69.828 | 68.830 | -1.4% |
| DSpark Rust | 88.242 | 58.640 | 83.058 | 84.002 | 86.122 | 70.849 | -17.7% |
| Plain edit | 64.488 | 64.781 | 69.388 | 66.406 | 65.447 | 67.085 | +2.5% |
| DSpark edit | 59.015 | 58.931 | 64.902 | 60.283 | 59.649 | 61.916 | +3.8% |
| DSpark warm edit | 61.380 | 54.173 | 72.014 | 58.578 | 59.979 | 63.093 | +5.2% |
| Peak RSS (GiB) | 9.219 | 11.648 | 11.836 | 9.216 | 9.218 | 11.742 | +27.4% |

| Workload | Native accepted/drafted | E accepted/drafted | Retention |
|---|---:|---:|---:|
| DSpark prose | 47/110 (42.73%) | 43/121 (35.54%) | 83.17% |
| DSpark Rust | 98/156 (62.82%) | 84/147 (57.14%) | 90.96% |
| DSpark edit | 74/145 (51.03%) | 69/128 (53.91%) | 105.63% |
| DSpark warm edit | 73/147 (49.66%) | 79/142 (55.63%) | 112.03% |

## Correctness and output probes

* Random packed panels matched a scalar decoder bit for bit for both
  v2 group sizes and v1 at K=512 and 2,048, T=1 through 16. The converter
  also checks a known three-byte pattern spanning all eight signed codes.
  The 3,520 up/down pairs in C matched those in E byte for byte.
* With the path unset, set to C, and set to E, strict verification produced
  identical 71,024,640-byte files of finite full-vocabulary logits across
  widths 1–16 on the Rust prefix. Each of three separate prompts per
  setting also reproduced every first-step logit at 0 ULP after fast
  generation, switching through turbo, restoring the strict prompt and
  replaying. This checks engine isolation. It does not test server cache
  persistence or imply lossless fast generation.
* Closed-thinking plain fast probes used a 256-token cap. Each answer
  described sunset colors. The native Rust answer was truncated. C and E
  produced complete functions that compiled and matched the Fibonacci
  sequence for n=0 through 94. All three kept the old argument name on the
  one-line Python rename. Three probes cannot establish quality equivalence.

## Reproduction

Use fresh output names, keep mapped files immutable and run each benchmark
in a fresh user scope with `MemorySwapMax=0`. Repeat the four-run sequence
for each sidecar. For the distance sweep, change `F2_DISTANCE` in the assembly
and rebuild the projection example for each distance.

```sh
cargo build --release -p model --example minicpm5_wave2 --bin cpm5-oxq3p-pack
cargo build --release -p kernels-sys --example oxq3p
taskset -c 4 target/release/examples/oxq3p
export OXE_EXPERT_THP_ARENA=off
unset OXE_CPM5_OXQ3P_PATH
bench=target/release/examples/minicpm5_wave2
run_sample() {
    systemd-run --user --scope -p MemorySwapMax=0 "$bench" "$target" "$draft" 7 "$1"
}
run_sample quality
"$bench" "$target" native.logits 7 parity
for variant in C E; do
    target/release/cpm5-oxq3p-pack "$target" "$variant.oxq" 7 "$variant" 32
    run_sample fast
    export OXE_CPM5_OXQ3P_PATH="$variant.oxq"
    run_sample fast
    run_sample fast
    unset OXE_CPM5_OXQ3P_PATH
    run_sample fast
    OXE_CPM5_OXQ3P_PATH="$variant.oxq" run_sample quality
    OXE_CPM5_OXQ3P_PATH="$variant.oxq" "$bench" "$target" "$variant.logits" 7 parity
    cmp native.logits "$variant.logits"
done
```
