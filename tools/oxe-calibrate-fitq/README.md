# Offline Qwen4 FITQ2 packing

Use a release build of `oxe` and an immutable Hugging Face checkpoint. The
Python tools need NumPy. They run offline and refuse to overwrite an output.

```sh
python3 tools/oxe-calibrate-fitq/oxh2.py activations --out curvature.oxh
oxe pack-fitq2 checkpoint --out packed --profile resident-32g-3.75 \
    --beam-width 16 --output-rotation --hessian curvature.oxh
python3 tools/oxe-calibrate-fitq/fitq_head.py packed --calib-hidden hidden.f32
```

The input can also be `checkpoint/model.safetensors.index.json`. Each shard
must be a regular file in that folder. The packer validates the index and
shard headers, then maps one shard at a time for global scoring and again
for encoding. It omits vision weights and copies PLE tables in their original
BF16 or F8_E4M3 format. The tables occupy a separate shard group, so allow
disk space for them even when the runtime uses a small PLE cache.

## Choosing a rate

Both high-quality profiles require Fq3p5 or better for every routed matrix.
They enable output rotation on aligned matrices. Fixed linears use Fq6,
including eligible MTP projections on BF16 checkpoints. The FP8 table
schema requires exact BF16 non-expert MTP weights. Norms, routers and
small gates stay exact. Beam width defaults to 4 and accepts 1 through 16.
Wider beams increase offline search time without changing the decoder.

| Profile | Routed candidates | Qwen4-35B routed payload limit |
| --- | --- | ---: |
| `resident-32g-3.5` | Fq3p5, Fq4 | 14,222,635,520 bytes |
| `resident-32g-3.75` | Fq3p5, Fq4, Fq6 | 15,099,494,400 bytes |

The 3.5 stream alone uses all 3.5 bits per weight. The presets reserve at
least the size of an all-Fq3p5 bank with row scales and signs. This costs
about 3.532 bpw on the 35B model. The 3.75 preset spends remaining space on
global upgrades using weighted KL and reconstruction error. For other
models, `--target-bpw 3.0..4.5` sets a strict whole-payload limit.

Inspect `meta.rco` in `fitq_manifest.json`. The fields `nominal_bytes` and
`floor_overhead_bytes` sum to `limit_bytes` for the high-quality profiles.
`budgeted_bytes` and `budgeted_bpw` include routed scales and signs.
`fixed_bytes` includes tables, core and MTP. Shard headers, padding, caches
and workspace also affect disk or RAM requirements. Check admission on the
intended laptop at the intended context length.

## Calibration inputs

Save one floating-point NumPy array of shape `[samples, K]` per linear
input, e.g. `activations/model.language_model.layers.0.mlp.experts.3.up_proj.weight.npy`.
Use original input coordinates and capture only rows routed to the expert.
The generator takes the mean square of each rotated coordinate in blocks
of 128. It maps the arrays one at a time and emits OXH2.

`--hessian` accepts a safetensors dictionary of little-endian F32 vectors
of shape `[K]` in the **rotated input basis**, optionally prefixed with
the four ASCII bytes `OXH2`. Each vector must be finite, nonnegative and
have positive mass. A post-split tensor name overrides a fused key such as
`model.language_model.layers.0.mlp.experts.gate_up_proj`. Omitted matrices
use uniform weights. A width mismatch or no matched matrix fails the pack.
The per-tensor RCO audit records `calibrated`. Omit the first command and
`--hessian` to run without calibration. Legacy flat vectors and MiniCPM5
GGUF OXH1 captures retain their original input conventions.

## Proposal head

`fitq_head.py` reads the signed manifest and verifies the head and input
sign digests. It decodes Fq6 in row blocks, solves the right Gram system,
and writes `packed/lm_head.svd256.fqsv` in FQSV2562 format. It binds the
sidecar to the packed head digest. Use `--out FILE` for a separate path.
Pass concatenated little-endian FP32 hidden rows from
`fitq-qwen4 --export-hidden FILE` for activation weighting or omit
`--calib-hidden` for weight-only SVD. The runtime uses the sidecar for
greedy proposals and still verifies with the packed head.
