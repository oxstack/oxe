# Resident low-rank Qwen4 experts

This experimental CPU path can avoid a demand read for a cold routed expert.
It defaults to **off**. It needs a locally fitted sidecar for the loaded GGUF
shards. Keep the exact R4 sidecar available for all misses and fallbacks.

## Fit and measure

Install NumPy and the Python `gguf` package in a virtual environment. The
native quality board also needs the usual [Flash build prerequisites](../README.md)
on Linux ARM64. Run from the repository root.

```sh
python tools/tsunami7/fit_lowrank_experts.py --self-test
printf '%s\n' '{"4":[3,17,201],"5":[9,20]}' > cold.json
python tools/tsunami7/fit_lowrank_experts.py \
  --shards /models/qwen4-*.gguf --selection cold.json \
  --rank 16 --probes ffn-inputs.npy --board
```

Supply only shards of the same model, in split order. Select candidate IDs
from the target workload's cold misses. The sample JSON lists two layers.
The fitter reads one expert matrix at a time and writes
`<first-shard-stem>.experts-lr.bin` beside the first GGUF. Refit after
replacing or touching a shard. Use trusted, locally generated sidecars.
The digest detects corruption and the shard metadata helps detect stale files.
Neither authenticates the producer.

Provide representative FFN input rows in a floating point NumPy array of shape
`[samples, 2048]` with at most 4096 samples. Omitting the probes uses 32 seeded
Gaussian inputs for diagnostics. Evaluate downstream quality on held-out
prompts before enabling this on a workload. A high-rank model may have zero
eligible experts. Check the board's certified count first.

The fitter uses a full SVD for an independent expert (`--group-size 1`).
For groups it uses eigendecomposition of the two accumulated Gram matrices
to get the leading left and right singular vectors of the corresponding
horizontal and vertical concatenations. Each expert has its own projected
core `C = Uᵀ W V`. The engine evaluates `U (C (Vᵀ x))` for gate, up and down,
with SwiGLU between the input projections and down. Grouping trades
reconstruction quality for memory. Group size defaults to 170 within a layer.
Smaller groups may help if few experts pass. The fitter rejects oversize banks.

The certificate takes the maximum of four relative Frobenius errors measured
after INT8 quantization, one per reconstructed matrix and one for the complete
expert output on the probes. The fast threshold is
`min(0.125, 0.01 / max(error, 1e-30))`. This caps the squared router-weighted
error estimate at 0.0001. These are experimental budgets, with no guarantee
on model logits or generated answers.

The board checks every packed expert with one seeded FP32 input against a
scalar FP32 reference using the same ordered fused multiply-adds and final
matrix scaling. It rejects nonfinite or bit-different outputs. It times 1,000
single-threaded evaluations cycling through bank entries, including SwiGLU.
Compare these times with the **80–250 µs assumed cold-read range** only as a
screening test. The board does not time the SSD, cache eviction, parallel
overlap or end-to-end decoding. The self-test uses two synthetic experts with
shared low-rank structure and one full-rank control at each supported rank.

### Synthetic ARM64 measurements

On a 16 GiB Apple M2 MacBook Air running aarch64 Linux, the native board
matched the scalar reference at 0 ULP for all three synthetic experts at
each rank. Both low-rank experts passed the certificate and the full-rank
control failed. These timings cover warm factors and include the rejected
control for kernel testing. Other builds and tests were running concurrently.

| Rank | CPU 0 median / p95 (µs) | CPU 4 median / p95 (µs) |
| --- | ---: | ---: |
| 16 | 25.67 / 26.13 | 12.13 / 12.29 |
| 32 | 48.46 / 51.00 | 22.92 / 23.08 |

For comparable placement, run the self-test with
`OPENBLAS_NUM_THREADS=1 taskset -c 4 python tools/tsunami7/fit_lowrank_experts.py --self-test`
and repeat with CPU 0. Snapdragon performance and real Qwen4 acceptance
rates remain unmeasured.

## Runtime policy

Set `OXE_LOWRANK_COLD_EXPERTS=auto` before loading the model to try the bank
when the exact expert budget is below full residency. `on` also tries loading
with a full budget if there is spare headroom. `off`, unset and unknown values
disable loading. The loader deducts the bank from the expert budget before
sizing the LFU cache, preserving the exact cache floor. Invalid, stale, missing,
over-budget or entirely uncertified banks leave exact loading in place.

Only the generation loop can enable substitution. Prompt prefill, strict
requests, mapped or pending slots, missing router weights, and batches over
16 tokens use the exact path. For unified streamed decode and verify, both
early FETCH and BATCH check normalized router weights before demand lookup.
An eligible slot must have a finite positive weight and a certificate at or
below **0.20**. Fast requires a weight strictly below the fitted threshold.
Turbo bypasses only the threshold. The engine writes the result to the usual
output slot, without changing router weights or installing substitute bytes
in an exact slot. The existing generation loop marks the fast KV suffix with
`fast_taint_pos` and restores strict mode on return, error or cancellation.
Strict reuse and disk persistence retain their existing taint limits.

## OXELR001 format

All numbers are little-endian. Dimensions are fixed at 40 layers, 256 experts,
2048 embedding channels and 512 expert channels. Rank is 16 or 32.

1. Eight bytes `OXELR001`, then SHA-256 over each shard's byte length (u64)
   and Unix modification time in nanoseconds (u128) in load order.
2. Rank, group count and expert count as u32. Each directory entry has a u32
   key `layer * 256 + expert`, u32 group index, f32 certificate and f32 threshold.
3. Each group stores Vᵀ then U for gate, up and down. Each expert in directory
   order stores three rank-by-rank cores. Each matrix starts with an f32 scale
   followed by signed INT8 values in panels of 16 output rows, column first
   within each panel.
4. SHA-256 of all preceding bytes.

With 40 groups and 6,800 entries, the loader reserves 10.09 MiB at rank 16
and 29.72 MiB at rank 32, including the index and 4 KiB allowance. It checks
the file length before allocation and enforces a total below 128 MiB.
