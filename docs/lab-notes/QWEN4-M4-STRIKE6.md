# Qwen4 Metal short expert projections

Apple M4 Pro (16 GPU cores, 48 GiB). Local Qwen4-35B-A3B UD-Q4_K_S
with the existing 18.06 GiB R4 sidecar and room for all 256 experts per
layer. [Baseline](https://github.com/oxstack/oxe/commit/43e5d08662184566a10fba669eb3ed4a31b544c5)
and [per-process rates, hashes and GPU measurements](QWEN4-M4-STRIKE6.json).

A is the baseline and B is the candidate. The largest improvement
was the single-row expert down projection, from 2.084 to 1.410 ms.
At M=4 the effective packed rate went from 154.3–157.0 to
159.3–162.1 GB/s. The run fell short of 210 GB/s and of 100 tokens/s
on prose and code.

## Changes tested

The step kernel already combines gate, up and SwiGLU. Both Q4_K and
Q5_K channel pairs now unpack their integer codes using the unit spacing
of binary16 at 1024. The largest encoded value is 1055. Every subtraction
is exact and the result widens to FP32 before applying scale and minimum.
The final weight rounding, FP32 dots and SIMD reduction order stay intact.

For one row the fused Q5_K down projection uses 512 groups. Each group
covers four adjacent output channels for eight experts. Each of the
first 16 lanes folds one channel and stream in ranked expert order.
For five and six rows, the four-channel projection now handles up to
six routes to the same expert. Partial tiles repeat the final valid input
and write only live routes. Wider verification uses the existing dispatch.

## Live comparison

Build each revision with Rust 1.100.1 and the pinned ggml production
archives. Use the same shell for both builds and retain each binary.

```sh
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --release --locked -p server --bin oxe-server --features flash
python3 tools/lab/m4-night/strike4.py "$BASE" "$TRIAL" "$LOCAL_SHARD_ONE" "$RESULTS" --blocks 4 --defaults
```

Four ABBA blocks give eight adjacent pairs. The fixture comes from
v0.5.18. Each process uses a fresh home and cache, context 21,504,
strict mode, native MTP depth three, repeat penalty one, reasoning
and idle reprefill disabled. OS file cache stays warm. Only warm edit
reuses KV, covering all 985 prompt tokens. Sampling uses temperature
0.6 and seed 42. Rates are arithmetic means in tokens/s for whole
prompts on 4K and 16K and for generation elsewhere. Changes use
individual trial/baseline ratios within each pair. All 16 logs reported
capacity for 256 experts per layer and nine explicitly reported full
prewarm before the requests. All processes matched 848 emitted IDs,
seven input hashes and six greedy score digests. No runs were excluded.

| Workload | A | B | Mean change | Median change | B wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K prefill | 709.82 | 709.24 | -0.08% | +0.18% | 6/8 |
| 16K prefill | 727.64 | 727.23 | -0.06% | -0.02% | 4/8 |
| Prose | 73.40 | 74.87 | +2.02% | +1.93% | 6/8 |
| Code | 78.94 | 79.91 | +1.23% | +1.07% | 8/8 |
| Cold edit | 118.31 | 120.96 | +2.31% | +1.06% | 5/8 |
| Warm edit | 152.32 | 152.33 | +0.01% | -0.02% | 4/8 |
| Sampled | 79.48 | 77.91 | -1.88% | -1.30% | 4/8 |

### Default decision and sampling uncertainty

The equally weighted mean of the seven paired changes was +0.51%.
The candidate is enabled by default given the gains on prose, code
and cold edit, the nearly flat prefill rates and the broader sampling
check below. The short seed 42 sample remains a regression risk.
It lost four of eight pairs and its mean rate also fell in the
follow-up. These measurements come from one device.

The following checks are separate from the seven-workload mean.
Each comparison uses process means and adjacent trial/baseline
ratios. All requests used zero prompt KV reuse.

- Two more ABBA blocks ran prose and code, then the 44-token
  sampling fixture with seeds 42 through 53 in order, temperature
  0.6 and 48 requested tokens. The 12 seeds produced 11 distinct
  sequences. Each sequence matched across all eight processes.
  Mean throughput rose from 86.59 to 87.49 tokens/s (+1.04%).
  Seed 42 alone fell 1.63%. These requests share process history.
- Two ABBA blocks repeated seed 42 thirteen times per process.
  After the first request, throughput averaged 142.42 and 146.00
  tokens/s (+2.53%). Repeated continuations use wider verification
  steps, so this measures a different workload. The JSON retains
  the initial request as the first entry in each list.
- One ABBA block with `--spec-type none` alternated prose and code
  four times per process. Prose rose from 33.73 to 34.74 tokens/s
  (+2.99%) and code from 34.22 to 35.05 (+2.43%). IDs and greedy
  score digests matched the plain diagnostic reference.

## Correctness

The model-free Metal test compares the four-channel single-token
projection and all four residual streams against separate projection
and post-processing. It checks five- and six-route tiles against
singleton execution.

Diagnostic builds recorded position, tokens, parents, evaluated-row
mask and all 248,320 FP32 logits per evaluated Metal step row.
For fixed MTP both builds used 1.5 ms per draft, 3 ms for planning
and `19 + 3 × width` ms for verification. The diagnostic cost
inputs and capture were absent from the live comparison. The first
token from prefill falls outside the step capture. Same-backend
equality checks the change against the baseline. It does not measure
accuracy against an independent FP32 implementation.

Between revisions, plain decoding matched all 841 rows in 841 calls
and fixed MTP matched all 1,132 rows in 205 calls. Every captured
value was finite and byte-identical (0 ULP). Both modes matched all
IDs and greedy score digests against the corresponding baseline.

For an additional check across modes, following the accepted children
by parent and token matched all 841 post-prefill plain rows byte for
byte on both revisions. The prose and code target score digests differ
between plain and MTP on both revisions. Separate one-token requests
reproduced this difference on the initial prefill prediction, before
the step kernel runs. The winning IDs agree. The JSON includes both
sets of digests. This comparison does not establish cross-mode score
equality for the first token.

## Isolated passes

The step profiler used `OXE_METAL_STEP_PROFILE=isolated`. A Metal
signal and wait separates consecutive passes. Medians exclude invalid
counter samples and the first valid step at each width. Columns are
independent medians in ms and need not sum to the GPU span. M=1 uses
32 prose output tokens with speculation disabled. M=4 uses 128 prose
outputs at default depth. M=6 uses code, cold edit and warm edit with
192 requested outputs each and draft maximum five. The adaptive
schedules can visit different experts and produce different counts.

The packed rate divides each step's distinct expert visits times
4096 times 456 to 464 bytes by the combined gate/up and down time.
These bounds use two IQ4_XS or two Q4_K matrices and one Q5_K
matrix. They estimate useful packed weight throughput. The device
memory bus and cache hits were not measured. The combined median
expert times dropped 15.6%, 1.8% and 9.5% at widths one, four and
six respectively. Wall and gather are host timings. The signed pass
sum less GPU time includes gaps between passes.

A separate Q8_0 experiment loaded the four scales of each packed
QKV block together. Single-row synthetic runs overlapped the baseline
timing range. The production QKV step is unchanged.

| Phase (ms) | M=1 A | B | M=4 A | B | M=6 A | B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Valid steps used | 29 | 29 | 26 | 27 | 8 | 8 |
| wall | 26.770209 | 25.146167 | 35.743209 | 34.633125 | 55.415791 | 52.867354 |
| gpu | 26.042000 | 24.407125 | 35.061729 | 33.925750 | 54.492875 | 51.910625 |
| gather | 0.008000 | 0.008000 | 0.286000 | 0.012000 | 0.013500 | 0.014500 |
| Norm | 1.607677 | 1.464587 | 1.381435 | 1.372328 | 3.652376 | 3.828461 |
| HyperDown | 1.331455 | 1.342627 | 2.378063 | 2.404499 | 4.223707 | 4.202687 |
| HyperRaise | 1.210286 | 1.154245 | 1.652191 | 1.624584 | 2.423606 | 2.414389 |
| Ple | 0.210917 | 0.214333 | 0.383417 | 0.381875 | 0.652041 | 0.657938 |
| GdnQkv | 2.252791 | 2.281625 | 2.442918 | 2.457294 | 3.748187 | 3.739273 |
| Z | 1.233623 | 1.219958 | 1.375104 | 1.379041 | 2.127834 | 2.127562 |
| Conv | 0.515959 | 0.462207 | 0.530335 | 0.518044 | 0.621039 | 0.615169 |
| Gdn | 0.429289 | 0.429916 | 0.503228 | 0.504875 | 0.646562 | 0.645561 |
| Index | 0.153792 | 0.137334 | 0.225271 | 0.220583 | 0.285813 | 0.289062 |
| Query | 0.739000 | 0.748418 | 0.822191 | 0.827083 | 1.231437 | 1.234792 |
| Key | 0.111668 | 0.111748 | 0.228251 | 0.226333 | 0.414062 | 0.418021 |
| Value | 0.111290 | 0.111791 | 0.242686 | 0.232583 | 0.434520 | 0.435522 |
| Rope | 0.337207 | 0.316416 | 0.326167 | 0.320374 | 0.334332 | 0.334041 |
| Attention | 0.525250 | 0.518831 | 0.768917 | 0.803541 | 3.818291 | 3.831647 |
| Output | 1.823579 | 1.816791 | 1.823064 | 1.828583 | 2.987437 | 2.996544 |
| Router | 0.884750 | 0.892999 | 1.032541 | 1.051213 | 1.136772 | 1.148956 |
| GateUp | 2.254294 | 2.250744 | 5.790560 | 5.712624 | 8.900396 | 8.705542 |
| Down | 2.083753 | 1.409710 | 3.576689 | 3.479418 | 6.520666 | 5.274852 |
| Post | 0.000000 | 0.000000 | 0.216438 | 0.211627 | 0.260794 | 0.267767 |
| Shared | 0.892585 | 0.892336 | 1.218145 | 1.223960 | 1.768352 | 1.795415 |
| SharedDown | 0.392290 | 0.323748 | 0.426645 | 0.423168 | 0.662293 | 0.666624 |
| Head | 1.792000 | 1.802708 | 2.451145 | 2.449625 | 3.964625 | 3.964354 |
| Argmax | 0.019083 | 0.015708 | 0.021375 | 0.020583 | 0.027354 | 0.026854 |
| Screen | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| pass_sum_less_gpu | -5.087080 | -4.317172 | -5.163266 | -4.698298 | -3.887049 | -2.935512 |
| expert_sum | 4.336498 | 3.660786 | 9.369558 | 9.197294 | 15.454438 | 13.982625 |

## Prefill

A temporary diagnostic build of the baseline split each dispatch of
the 40-layer chain into its own timestamped pass, with event boundaries
and separate counter buffers every 1,024 passes. All 1,739 passes at
4K and 2,379 passes at 16K returned valid samples. Each prompt was
measured once with two requested output tokens. The figures cover
the GPU chain, excluding CPU work, event gaps and the subsequent
output head. Expansion kernels are grouped by name.

Alternating threadgroup buffers to remove one barrier per K tile
increased the median time for a 4096 by 8192 QKV projection with
K=2048 from 23.50 to 24.22 ms. The Q4_K gate/up microbenchmark
with 128 full route tiles also slowed from 6.35 to 6.56 ms. These
are standalone GPU dispatches with synthetic buffers. Prefill stays
unchanged.

| Prefill GPU phase | 4K ms | 16K ms |
| --- | ---: | ---: |
| `qwen_swiglu4` | 893.755830 | 3483.615625 |
| `panel16_qkv` | 705.689538 | 2819.905164 |
| `qwen_down` | 576.077920 | 2246.719875 |
| `panel16_proj` | 471.604957 | 1879.019835 |
| `gdn_wy` | 321.018877 | 1289.444543 |
| `qsa` | 265.185835 | 1465.707627 |
| `panel16_down` | 254.519958 | 952.630378 |
| `panel16_up` | 239.319253 | 949.278752 |
| `panel16_query` | 234.975958 | 938.343085 |
| `qwen_swiglu23` | 219.931291 | 858.065291 |
| `expert_scores4` | 180.417581 | 726.134880 |
| `panel_pair16_shared` | 118.902376 | 469.735289 |
| `hc_mix` | 97.413250 | 389.277581 |
| `expert_post` | 92.497170 | 371.658032 |
| `step_post_norm` | 72.558794 | 295.148244 |
| `panel16_shared_down` | 59.478755 | 237.285539 |
| `hc_norm` | 53.122082 | 213.863748 |
| `hc_inject` | 52.964582 | 204.358876 |
| `recurrent_gates` | 42.642332 | 169.500376 |
| `recurrent_conv` | 37.436084 | 151.512542 |
| `panel_pair16_KV` | 29.809290 | 117.468917 |
| `qsa_indices` | 28.647585 | 633.331751 |
| `panel17_ple_key` | 24.101459 | 96.201709 |
| `recurrent_norm` | 23.747416 | 95.842831 |
| `expand8` | 18.343613 | 17.966217 |
| `panel17_iq` | 15.533499 | 60.657374 |
| `qsa_cache_V` | 12.175832 | 48.440501 |
| `qsa_cache_K` | 12.163875 | 48.434586 |
| `gdn_gram` | 10.986379 | 45.016665 |
| `qsa_gate` | 7.751833 | 31.719499 |
| `shared_scale` | 7.013583 | 22.094081 |
| `qsa_rope` | 7.006413 | 30.111454 |
| `panel17_ple_value` | 6.058250 | 24.088416 |
| `gate_rows` | 5.304333 | 5.237500 |
| `panel17_ik` | 4.278959 | 15.582665 |
| `shared_act` | 3.165420 | 15.245788 |
| `ple_conv` | 2.108292 | 8.405209 |
| `ple_mix` | 1.916041 | 7.873792 |
| `hc_silu` | 1.515837 | 7.464250 |
| `expert_choose` | 1.479085 | 5.719205 |
| `expand_pair8` | 1.257873 | 1.244625 |
| `hc_init` | 1.006166 | 4.111958 |
| `expert_tiles` | 0.971956 | 3.025079 |
| `expert_assign` | 0.213081 | 0.744583 |
| `expert_reset` | 0.115333 | 0.329997 |
| `recurrent_history` | 0.086583 | 0.098168 |
| `qsa_pool` | 0.076960 | 0.364252 |
| `qsa_pool_store` | 0.037208 | 0.108917 |
| `qsa_tail` | 0.023918 | 0.036332 |
| `ple_history` | 0.003250 | 0.003333 |
| Sum | 5216.411745 | 21458.174936 |
