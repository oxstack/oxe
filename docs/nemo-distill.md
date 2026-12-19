# Train a VTCM drafter in process

Build the native tool and run a small CPU check without downloading a teacher.

```sh
cargo build --release --locked -p nemoexp --bin nemo_distill
bin=${CARGO_TARGET_DIR:-target}/release/nemo_distill
RAYON_NUM_THREADS=8 "$bin" --synthetic-test --steps 30 --out demo.oxvd01
"$bin" --synthetic-test --eval demo.oxvd01
```

The fixture alternates two three-token transitions with small perturbations
of the hidden state. It exercises all ten full-size matrices. Its acceptance
measures learning on this toy rule only.

## Train with Nano

Use the matching 262144-token Tekken JSON and a model path supported by
`NemoSession::open`. Use separate training and held-out prompt files. Each
nonblank line is one UTF-8 prompt, or a JSON object with a string `text` or
`prompt` field for paths ending in `.jsonl`. Lines are limited to 1 MiB.
The tool adds BOS when present and reserves 96 generation positions in a
4096-token context. Set `budget_mib` to the available memory budget for
this process. The tool subtracts 256 MiB before opening the teacher.

```sh
"$bin" --build-shortlist tekken.json train.jsonl map.bin
"$bin" --live tekken.json train.jsonl "$model" "$budget_mib" \
  --shortlist map.bin --steps 1000 --unroll 3 --lr 0.0001 \
  --checkpoint-every 100 --out student.oxvd01
"$bin" --live tekken.json heldout.jsonl "$model" "$budget_mib" \
  --eval student.oxvd01
```

The shortlist reserves special IDs and ranks the remaining tokens by corpus
frequency, breaking ties by lower ID. The output contains 8192 distinct
little-endian u32 IDs or a JSON array for a `.json` path. The pack embeds
the map. No hidden states, logits or training examples are written to disk.
Checkpoints atomically replace the output pack and contain inference weights
only. The FNV-1a checksum covers the payload. The header and ID map are
validated separately.

Each prompt resets the session. Greedy generation supplies the seed, then
the top 32 logits after consuming each seed. The student uses a single
FP16-rounded pre-seed state across a burst. It trains on non-overlapping
complete bursts of one to three edges. Training skips bursts with an
unlisted seed or hard label. Teacher probabilities are normalized over the
shortlist intersection. The objective averages KL and hard-label cross
entropy equally. Use two or three positions for query and key gradients.
AdamW uses global norm clipping at 1, weight decay 0.01, linear warmup
for 10% of updates (1 to 100), then cosine decay. Training stops at the
update limit or corpus EOF. The FP32 weights and Adam moments occupy
78.2 MiB. Activations, token lookup, worker stacks, pack verification,
tokenizer and teacher add memory. The gradient pass reconstructs each row
twice from the same tape to avoid another model-sized buffer.

## Interpret the results

- Student tok/s times successful forward, backward and optimizer steps.
  Effective GFLOP/s uses the conventional six matrix FLOPs per weight
  per token (6,832,128 matrix parameters). Teacher compute, checkpoint
  I/O and evaluation are excluded. This is a training metric.
- Evaluation scores complete three-edge bursts from fresh draft KV.
  Top-1 is first-edge accuracy. Prefix two and three require every earlier
  prediction to match. Missing tokens count as misses. The sum of the three
  rates is mean accepted length. Adding the verified seed gives projected
  tokens per verify. Actual speed also depends on verification cost and KV reuse.
- The host evaluator uses the packed signed INT8 values, per-row scales,
  INT32 dot products, separate hidden and embedding scales, rounded
  activations and FP16 KV. CPU softmax, RMSNorm and reduction order can
  differ from Hexagon HVX. Device agreement and sustained performance need
  a separate hardware run before deployment.
