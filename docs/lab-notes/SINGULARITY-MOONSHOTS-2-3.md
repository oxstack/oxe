# Strict cohort attention and integer partial reuse

These are experimental library entry points. Neither changes the engine's
dispatch, sampling, KV reuse, or persistence. There is no new environment
variable. The tests compare arithmetic results. They do not establish a
serving speedup.

## II. One dense prefix for up to eight continuations

`model::cohort_kv::scan` accepts a borrowed binary16 KV head and an array
of private tails, with one independent query per continuation per group
head. Pack queries as [group head, continuation, dimension]. Pass the
existing attention scale. The result has the same layout before gating.
The two shapes are MiniCPM5 (16, 128) and Qwen4 (8, 256). The contract is
the default tiled, half-accumulating FA-off order. Exclude f32 QK,
quantized KV, fused attention, sparse masks and sliding windows.

Only supply the same authorized immutable prefix, including physical page
generation, position, mask, model, adapter, RoPE and precision. Never pool
across users. Strict callers must exclude fast-tainted KV. Schedule ready
lanes only, with no wait for a partner. Fall back on ineligible inputs.
The scanner performs no matching and retains no references after return.

One traversal stages each shared key row and each transposed value row.
Each eight-column NEON dot keeps 16 half vectors live, accumulating stripes
0 and 2 then 1 and 3. Pairwise reduction follows the existing
`oxe_dot_f16_tile`. The softmax is per column. Private values append before
the reduction, even when the fork is inside a 32-element stripe. Scans
with private tails use single-column PV dots over the staged row.
There is no FP subtraction or merge at the fork. Scratch includes up to
24 MiB for scores and half probabilities per concurrent call at 32K.
Budget that separately from KV.

For one KV head with S shared positions and T private positions per lane,
logical source payload falls from 8 × (S + T) × D × 4 to
(S + 8T) × D × 4 bytes. For S=16384 and T=128 that ratio is 7.59.
Only shared source bytes have an 8× ratio. Cache, scratch, repeated
probability reads and CPU work can dominate. Measure DRAM on hardware
before claiming a bandwidth gain. Already-batched attention may win.

The ARM64 QEMU 11.1.3 run passed both shapes against eight separate
scans at 65 shared positions and at 31 plus unequal private tails. The
256-position comparison against the incumbent serial and batched tiles
matched all 32,768 output bit patterns. The integer tests also passed
under QEMU, including extreme ±255 deltas and metadata-only changes.

## III. Exact integer checkpoints

`kernels_sys::exact_delta::Partials` borrows immutable signed weight bytes
[group, output row, 32] and consumes packed `quantize_act` rows. Allocate
privately for a hot matrix only after measuring similarity. The caller's
budget and a 4 MiB hard cap cover the saved activation and i32 partials.
Drop on any request, model, adapter or mode change. The weight layout
costs one byte per weight, so packed Q4 traffic estimates do not apply.

Skip identical groups. For 1 through threshold changes use i16
differences (including ±255) and i32 multiply-adds. Otherwise use full
32-code dots (SDOT on ARM). Each intermediate is an exact dot on mixed
old and new codes, bounded by 524288. Always consume the new scales and
block sums and apply affine corrections in the original FP order. Only
raw integer partials are cached. Do not reuse a rounded output.

### Measured sparsity

The Python harness runs the first five attention layers of pretrained
stories42M on an 80-token story, capturing the zero-based layer 4 FFN
input. It uses 512 signed-byte quantized gate rows and 512 columns. A
second pass changes “red” to “blue” at token index 23. The suffix includes
the changed position. The unchanged prefix is a control. The noise
control adds Gaussian noise with standard deviation 0.0001 times that of
the hidden states. Reference packing uses NumPy float32 and ties-to-even.
The harness compares every C update byte for byte with a fresh C dot and
an independent NumPy integer contraction, and verifies dispatch counts.

On the x86_64 development host, threshold 2, all 478 pairs across the two
formats matched. Percentages below are changed codes, touched groups and
integer multiplies skipped, respectively.

| Trajectory | Pairs per format | Q8_K | Q8_0 |
|---|---:|---:|---:|
| Consecutive | 79 | 98.68 / 100 / 0 | 98.74 / 100 / 0 |
| Edited suffix | 57 | 55.16 / 100 / 0 | 68.83 / 100 / 0 |
| Identical prefix | 23 | 0 / 0 / 100 | 0 / 0 / 100 |
| Synthetic noise | 80 | 0.23 / 6.88 / 99.77 | 0.45 / 13.98 / 99.55 |

No real changed trajectory cleared the reuse threshold here. Prefer
ordinary prefix reuse for unchanged tokens. Keep this path out of default
dispatch. The script reports median warm full and update times including
the Python/C boundary, excluding quantization, initial cache creation,
FP reduction and inference. Timings on the shared build host varied too
much to estimate silicon performance.

## Reproduce

From the repository root, with the Rust toolchain and GCC installed:

```sh
cargo fmt --check
python3 -I tools/ci/scan_tree.py
cargo test --locked -p gguf --test env_documented
cargo test --locked -p model -p kernels-sys --lib -- cohort_kv exact_delta
```

Run `cargo test --locked --workspace --no-fail-fast` on native ARM64.
The unfiltered suite also invokes ARM-only kernels. For example, on
x86_64 the existing image-dit float attention test reaches the
`i8g_fattn_qk_f32` stub and aborts.

For Linux ARM64 QEMU, put an Arm GNU toolchain supporting the repo's
`+nosme` flag and qemu-aarch64 on PATH. Use the toolchain's matching
sysroot. On x86 the engine is a stub, so the portable tests use scalar
half chains and scalar exp. On ARM the eight-lane tests exercise NEON and
the production ggml softmax and compare output bits against eight separate
scans. An additional test compares both serial and batched full tiles.

```sh
export CC_aarch64_unknown_linux_gnu=aarch64-none-linux-gnu-gcc
export CXX_aarch64_unknown_linux_gnu=aarch64-none-linux-gnu-g++
export AR_aarch64_unknown_linux_gnu=aarch64-none-linux-gnu-ar
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=$CC_aarch64_unknown_linux_gnu
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -cpu max -L $(aarch64-none-linux-gnu-gcc -print-sysroot)"
cargo test --locked --target aarch64-unknown-linux-gnu -p model -p kernels-sys --lib -- cohort_kv exact_delta
cargo test --locked --target aarch64-unknown-linux-gnu --workspace --no-fail-fast
```

### Snapdragon X Elite 12c and X Plus 8c

Run the following on each Linux machine on AC power. Record commit,
CPU, kernel, governor, temperature and competing load. Pick an available
performance core from `lscpu -e` (example CPU 0 on both). This isolates
one KV head on one CPU. The ignored benchmark checks every run and
prints median microseconds over seven scans of 16K shared tokens with
no tail, including temporary allocations. Use hardware timings only.

```sh
git rev-parse HEAD
uname -a
lscpu -e
cpu=0
cat /sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_governor
cargo test --locked -p model -p kernels-sys --lib -- cohort_kv exact_delta
taskset -c "$cpu" cargo test --release --locked -p model --lib cohort_kv::tests::bench_cohort -- --ignored --exact --nocapture
```

Use Python 3.12+ and a scratch directory outside the repository. The
script checks both input hashes before mapping weights. Run on the same
core, then repeat with other thresholds to find the local crossover.

```sh
lab=$(mktemp -d)
python3 -m venv "$lab/venv"
"$lab/venv/bin/python" -m pip install numpy==2.5.5 sentencepiece==0.2.3
curl -fL https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin -o "$lab/stories42M.bin"
curl -fL https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.model -o "$lab/tokenizer.model"
for threshold in 0 1 2 4 8; do
  OPENBLAS_NUM_THREADS=1 taskset -c "$cpu" "$lab/venv/bin/python" tools/singularity/bench_moonshots.py \
    "$lab/stories42M.bin" "$lab/tokenizer.model" --threshold "$threshold" --repeats 50
done
```
