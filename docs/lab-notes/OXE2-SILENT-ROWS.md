# OXE2 silent SwiGLU rows

OXE2 v2 is an offline companion compiler and portable scalar runtime prototype.
It leaves the GGUF and the serving path unchanged. The companion packs only
experts whose live gate/up pairs plus map and padding cost less than the raw
pair. Retain the GGUF for the omitted bytes, raw experts and down matrices.

## Run on Snapdragon X Linux

From the checkout, use Python 3.10+, the workspace Rust toolchain and a local
filesystem supporting hard links. Keep all input files immutable during the run.
The driver builds only the portable Rust tool. It needs no Qualcomm SDK, engine
configuration or new environment variables. Give it every shard in order.
Omit `-o` for the same census without writing an image. For compilation, budget
up to the gate/up bank size on disk and use a new output name.

```bash
set -euo pipefail
models=/mnt/data/models
mini="$models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
qdir="$models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S"
qwen=("$qdir"/Qwen4-35B-A3B-UD-Q4_K_S-0000{1,2}-of-00002.gguf)
nan="$models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q6_K.gguf"
out=$(mktemp -d "$models/oxe2.XXXXXXXX")
git rev-parse HEAD
uname -a
rustc -V
python3 -I tools/oxe2/scan_and_compile.py "$mini" -o "$out/mini.oxe2" | tee "$out/mini.log"
python3 -I tools/oxe2/scan_and_compile.py "${qwen[@]}" -o "$out/qwen.oxe2" | tee "$out/qwen.log"
python3 -I tools/oxe2/scan_and_compile.py "$nan" -o "$out/nan.oxe2" | tee "$out/nan.log"
sha256sum "$out"/*.oxe2
python3 -I tools/oxe2/scan_and_compile.py "${qwen[@]}" --verify "$out/qwen.oxe2"
```

Each compilation writes a private temporary file, syncs it, reopens it for
complete verification and publishes it atomically without overwriting an
existing path. Directory sync follows publication. Use only successful runs.
The driver reports elapsed seconds excluding the build. Verification includes
another full-source hash and census.

Read the final summary as **logical bytes for one visit to every FFN expert**,
including dense, shared, routed and any MTP triplets present. `pair_saved`
charges every packed record's page-rounded header and payload. `down_saved`
counts only complete, finite down blocks bypassed by the scalar implementation
on finite intermediate states. `saved_MB` divides their sum by 1,000,000.
`saved_pct` divides the sum by `ffn_bytes` (all three original projections)
and multiplies by 100. `image_bytes` includes the extra 4096-byte superblock
read at admission. All raw fallbacks contribute zero savings. This inventory
does not weight by route frequency, predict tokens/s or measure physical DRAM
traffic. Use measured routes and controller counters for those questions.

## Exactness contract (0 ULP)

The admitted graph is a bias-free pair of independent row dots, SiLU, product
and an ordered down projection. For the scalar oracle, decode to binary32 in
logical GGML order, start each sum at +0, round each multiplication and addition
separately to nearest with ties to even, and preserve subnormals. No fast math.
A pair qualifies exactly when every decoded coefficient of both rows compares
equal to zero. For Q4_K and Q5_K both scale and minimum matter. Two zero
super-scales suffice regardless of code bytes. Otherwise check every coefficient,
including group scales, codes and affine cancellation. One zero row alone does
not qualify since its partner can overflow even for finite input.

For **every finite binary32 input**, each certified product is signed zero.
Adding either sign to +0 gives +0. Induction gives +0 for each dot. SiLU(+0)
and its product with +0 are +0. The packed walk writes that same bit pattern in
the original slot. Live pairs use the original bytes in order. No hidden vector
is shortened or requantized. Each hidden slot selects a strided column of the
down projection. Skip a complete down block only when every slot is
certified and every associated down coefficient is finite. Its products are
signed zeros. A finite running sum starting at +0 cannot acquire -0 by adding
rounded binary32 values in this mode. Exact cancellation yields +0 and a nonzero
sum is at least one subnormal unit in magnitude. Thus removing those additions
preserves the running bits. Partial groups execute unchanged. Nonfinite inputs
are rejected. Nonfinite hidden states or outputs trigger a dense replay. Exceptional
results require bit comparison, since ULP distance is undefined for NaNs.

This proof applies to `Verified::evaluate` on the same platform. It does not
certify GGML integer activation quantization, hardware flush-to-zero, FMA,
reassociation, a different SiLU, adapters, logits or a deployed backend.
Do not substitute the scalar evaluator in server strict mode. A backend must
independently certify its own operations and preserve any intermediate
quantizer and reduction order. On any admission error keep the original GGUF.

## File and input contract

All integers are little-endian. The 4096-byte superblock holds magic `OXE2`,
u32 version 2, u64 file length, u64 packed count, 32-byte source SHA-256,
32-byte SHA-256 of the entire padded body, zero fill and CRC-32/IEEE over the
first 4092 bytes. A single source hashes as-is. Multiple shards hash in order,
each prefixed by its u64 byte length. These digests detect damage and staleness.
Authenticity depends on the caller's trusted GGUF.

Records follow in increasing (layer, kind, expert) order. Kinds 0, 1 and 2
denote dense, routed and shared. Each record starts with `PAIR`, then nine u32
fields (the three IDs, width, rows, silent count, gate/up/down type IDs), u64
record length and zeros to byte 64. Map bit `r % 8` of byte `64 + r / 8` marks
an omitted pair. After zero padding to 4096 bytes, each clear bit contributes
the original gate row then up row, in increasing row order. Zero pad the record
to 4096 bytes. Raw experts have no record. Recovery walks the map, taking
omitted pairs from the source. The verifier rederives IDs, lengths, map,
payload and padding from the GGUF, compares reconstructed rows bytewise,
and checks the entire header and EOF. It never allocates or seeks using
companion-supplied lengths.

The compiler reads GGUF v2/v3 `blk.N.ffn_{gate,up,down}{,_exps,_shexp}.weight`
triplets. It checks shape transposition, block divisibility, source extents,
overlaps and shard order. Fused or biased FFNs are rejected. The scalar decoder
covers F32, F16, BF16, Q4_0/1, Q5_0/1, Q8_0, Q2_K through Q6_K, Q8_K,
IQ4_NL and IQ4_XS. IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S have a
scan-only zero-scale certificate. Other gate/up encodings fail closed.
Unknown-to-the-evaluator down encodings retain all down bytes. The evaluator
refuses any unsupported arithmetic. Limits include 128 shards of at most 1 TiB
each, 32 MiB header per shard, 100,000 tensors total, 65,536 experts per group,
131,072 elements per row and 256 MiB per expert matrix. The compiler holds
one triplet and at most one packed record at a time.

## Checks and local evidence

The portable package builds the same source that `qwen4exp` re-exports.
On x86-64 select the consumer integration test explicitly. The full
`qwen4exp` unit suite includes device-only FFI tests whose stubs abort on
this host. On Snapdragon building the consumer also requires the usual
production ggml archive. The standalone compiler and replay do not.

```bash
cargo test --locked -p gguf --test env_documented
cargo test --locked -p gguf -p oxe2
cargo test --locked -p qwen4exp --test oxe2_sparse
python3 -I tools/oxe2/test_oxe2.py
cargo fmt --check
python3 -I tools/ci/scan_tree.py

# On x86-64 with qemu-aarch64-static installed
rustup target add aarch64-unknown-linux-musl
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER=rust-lld
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER='qemu-aarch64-static -cpu max'
cargo test --locked -p oxe2 --target aarch64-unknown-linux-musl

# Optional offline research inputs, excluded from git
survey=/tmp/astra-singularity/survey
embeddings=/home/oscar/t5a-lab/model.gguf
python3 -I tools/oxe2/test_oxe2.py --survey "$survey"
cargo run --release --locked -p oxe2 --example survey_replay -- "$survey" "$embeddings"
cargo run --release --locked -p oxe2 --target aarch64-unknown-linux-musl --example survey_replay -- "$survey" "$embeddings"
```

The [Qwen3.6-35B-A3B survey source](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/a483e9e6cbd595906af30beda3187c2663a1118c)
provided 24 Q4_K slices, expert IDs 0, 63, 127 and 255 in layers 0, 19 and
39. The replay renumbers them 0–3 per layer and supplies synthetic down
matrices. Layer 0 had 851/2048 silent pairs. Layers 19 and 39 had 0/4096
combined. Four packed records used 2,781,184 hot bytes versus 4,718,592 raw
for those four experts. The gate/up saving was **1,937,408 bytes (41.059%)**. Including the
superblock the image occupied 2,785,280 bytes. No down savings were counted.
A separate full Qwen3-0.6B Q6_K scan (SHA-256
`1c15a88244c9e852516e5ba0e394fc97f2182f1f2757413fb99fe6a9214c033b`)
found no silent pairs in 86,016 rows over 28 layers. These are host checks.
The three Snapdragon model measurements remain to be collected.

The portable unit test compares every hidden and down output bit for 10,032
Q8_0 trials with randomized, RMS-normalized, outlier, basis and extreme inputs.
The separate survey example builds a 256-wide, 32-row fixture from first
Q4_K blocks of expert 0, a test down matrix formed from embedding channels
and 10,032 RMS-normalized Q6_K embedding slices. These slices approximate FFN inputs. No
live activation traces were available. Both checks compare dense and packed
execution within each architecture. On x86-64 Linux and ARM64 Linux under
QEMU, both corpora produced zero bit mismatches. All 10,032 embedding trials
produced nonzero outputs. The Python tests also mutate the image
and recompute its hashes to test semantic validation independently of CRC.
