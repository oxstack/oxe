# FITQ2 Qwen4-35B experiments

These switches are opt-in. Build both examples on Linux ARM64 with the device toolchain.

```sh
cargo build --release -p qwen4exp --features npu-device \
  --example fitq-qwen4 --example fitq-head-export
bench=target/release/examples/fitq-qwen4
```

## Dense prefill

With a v73 device and an F13 or newer skeleton, compare the same prompt with and without `--qfloat-min-n`.

```sh
"$bench" --model "$MODEL" --threads 8 --placement all --npu on \
  --qfloat-min-n 512 --prompt-tokens 1024 --gen-tokens 32 --warmup on
```

The threshold controls the output width of FQ6 dense projections for batches of at least 64 tokens. At 512 the 35B graph sends all 140 attention projections to Hexagon. At 1024 the narrow QSA projections can run on CPU while the wide query projection runs on Hexagon. GDN gates can also overlap. The shared expert stays in the MoE schedule. With the flag omitted, Hybrid keeps dense projections on CPU. The standalone Hexagon executor retains Scaled output.

QFloat rounds differently. The engine tags this prefill state with the selected threshold. Test greedy IDs on each workload before drawing conclusions about agreement with CPU.

## SVD draft proposals

The offline exporter expects an **immutable, previously verified** FITQ2 checkpoint. It uses native A8 basis projections, including both rotations. The builder needs NumPy and about 4 GiB of available RAM. Choose a new sidecar filename.

```sh
OPENBLAS_NUM_THREADS=8 python3 crates/qwen4exp/examples/fitq-head-svd.py "$MODEL" "$HEAD_FILE"
"$bench" --model "$MODEL" --threads 7 --placement quiet --mtp on --draft-k 4 \
  --draft-head "$HEAD_FILE" --prompt-tokens 256 --gen-tokens 32 --warmup on
```

Omit `--draft-head` for the full-head control. The sidecar contains a version tag, the manifest head digest, a SHA-256 payload digest, a 256 × 2048 FP32 basis, FP32 row scales and 248320 × 256 offset-binary Q8 weights. All fields have fixed sizes and use little-endian encoding. The loader checks the manifest identity and payload integrity. Use trusted artifacts.

Only recursive greedy proposals read these factors. Verification, replay, single-step sampling and plain generation use the original full head. Measure acceptance alongside throughput because rejected proposals trigger replay. Timings report milliseconds per input or decoded token. Decode excludes the first token returned by prefill.

For a separate shortlist experiment, add `--draft-rerank on`. The draft scores the first 8192 BPE IDs and 64 additional 128-row blocks selected by peak SVD score with the original projection. This costs 16384 full-width rows per proposal. The repeated counting workload favors this policy because all its winners are in the low-ID set. Report it separately from pure SVD. The proposal timer includes selection. The head stage includes projection work during target verification and rollback replay.

Run the null-reasoning template regression with `python3 crates/qwen4exp/tests/test_fitq_chat.py` using MiniJinja 3.1 Python bindings.
