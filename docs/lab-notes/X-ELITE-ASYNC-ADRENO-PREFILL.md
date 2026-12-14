# Asynchronous dense prefill on Snapdragon X Elite

14 December 2026, X1E80100, 12 Oryon cores, 32 GiB, Adreno X1-85.
**Keep dense offload opt-in.** The shader passed the tested bit comparisons.
At M=2048 it delivered 0.566 effective TOPS for Q4_K and 0.524 for Q6_K,
below the multi-TOPS goal. Median whole-prompt throughput fell 1.2% on MiniCPM5, 3.0% on Nanbeige and 12.0% on Qwen4.
Use the default `OXE_TRIPLE_SILICON=auto` for CPU dense prefill or `off`
to disable all triple-silicon work. Only `on` requests these GPU splits.

Base `0bc20f0`. This is an attended experiment with `--oxe-npu-prefill none`.
No CDSP work ran. The measurements cover CPU and Vulkan only.

## Memory and arithmetic

Turnip Mesa 26.3.1 reported subgroup size 128, accelerated mixed packed
4×8 dot products, 4-byte storage buffer offset alignment and a 128 MiB
maximum storage buffer range. It did not advertise
`VK_EXT_external_memory_host`. Memory flags included device-local,
host-visible coherent types 0x7 and 0xf, the latter also host-cached.

Each eligible engine lazily opens a queue after checking cgroup swap and
memory headroom. It copies each selected packed prefix once on first use.
A 64 MiB arena holds at most 512 panels with no eviction. A hit copies
zero weight bytes. A miss after capacity falls back to ARM. The queue also
reserves up to 9.125 MiB plus 32 bytes for activations and 16 MiB for
cached coherent output. Activation upload and scattering results to
strided model storage still cost bandwidth. The existing small-lane and
expert paths retain their own queue and reduction.

A 128-thread group processes four interleaved tokens per invocation.
The shader reuses the Q8_K 16-element sums for both Q4_K bias and Q6_K
zero-point correction. Each output visits 256-element blocks in order.
Dense Q4_K in `oxe_pf_tiles.inc` forms one integer dot and one integer
bias per block, subtracts the scaled bias, then adds the scaled dot.
The eight fused updates in the routed Q4_K kernel would change these bits.
Dense Q6_K adds one scaled integer dot. GLSL `precise` keeps multiply and
add separate. SPIR-V showed `NoContraction` and a cache-disabled Turnip
disassembly of the unrolled variant contained 512 `dp4acc.mixed.low`
matches. Only the final M × rows floats cross back to the host.

Turnip reports no FP32 denormal preservation. The scheduler rejects
nonzero activation scale magnitudes outside [1e-22, 1e20] and nonfinite
results. It compares the first dispatch of each format against ARM and
disables the queue on mismatch. Audit checks every dispatch.

## Scheduling

The first ticket in a native CPU dense phase reserves a prefix of the
first eligible projection when it leads the phase. It submits once,
drains ordinary work with its peers, waits once and publishes the prefix
before the phase barrier. The split is one eighth rounded down to 64
columns, capped at 256. The other projections stay on the CPU. Streamed
matrices and native NPU plans are excluded. Qwen4 keeps its graph-local
weight lifetime separate from the shared expert queue. Worker zero splits
its own K=2048 strip, rounding half up to 64 columns and capping it at
256. Other workers retain their original ranges. Both paths leave the
last one to three tokens on ARM. Queue errors return ownership to the
CPU. These are fixed experimental splits for M=128–2048. There is no
runtime throughput calibration or guarantee that the fence is hidden.

The first three words of the coherent activation header are an indirect
dispatch command. The grid is ceil(rows / 128) × (M / 4). A fixed
maximum grid launched 8,192 groups even for small prefixes. In two
alternating comparisons of 256 × 2048 panels with M=752, fixed versus
indirect median times over 15 submissions were 2.090 / 1.831 and
2.080 / 1.803 ms for Q4_K, 2.342 / 1.922 and 2.229 / 1.925 ms
for Q6_K. At M=580 the first Q4_K pair went the other way
(1.456 / 1.513 ms). All panel bits matched ARM. These tuning trials
overlapped a release build.

## Isolated GEMM

Synthetic packed 2048 × 2048 weights and quantized Q8_Kx4 inputs.
The live test compares every float with ARM `gemm_raw` using
`to_bits()`. ARM time includes creating and joining 12 threads. GPU time
is the median of three submissions through fence completion, including
activation copy and excluding the one-time weight upload, CPU validation
and scattering. Submit includes copying activations. It does not isolate
the driver call. Effective TOPS count two operations per weight per token.

All 12 cases matched bit for bit. ARM is a single measurement per shape
and has visible noise, especially Q6_K at M=1024. The submit column is
from the middle total-duration trial. The combined host cost often
exceeded 15 µs.

| Format | M | ARM ms | GPU ms | Submit µs | GPU TOPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4K | 64 | 1.601 | 1.419 | 13.9 | 0.378 |
| Q4K | 128 | 1.365 | 2.205 | 63.4 | 0.487 |
| Q4K | 256 | 2.223 | 4.237 | 26.7 | 0.507 |
| Q4K | 512 | 2.469 | 7.777 | 174.7 | 0.552 |
| Q4K | 1024 | 5.064 | 15.554 | 91.0 | 0.552 |
| Q4K | 2048 | 8.069 | 30.354 | 925.8 | 0.566 |
| Q6K | 64 | 0.760 | 1.535 | 49.2 | 0.350 |
| Q6K | 128 | 1.129 | 2.378 | 36.7 | 0.452 |
| Q6K | 256 | 1.594 | 4.726 | 93.3 | 0.454 |
| Q6K | 512 | 2.976 | 8.710 | 48.6 | 0.493 |
| Q6K | 1024 | 16.920 | 16.278 | 84.1 | 0.528 |
| Q6K | 2048 | 12.087 | 32.771 | 168.6 | 0.524 |

In a separate tuning pass, unrolling the sub-block loops decreased M=2048
Q4_K time from 33.19 to 29.26 ms and Q6_K from 42.76 to 31.89 ms.
Those exploratory runs overlapped compilation. They motivated the unroll
choice. The final run above is the comparison to use.

## Strict HTTP comparison

Each model ran off then on with `OXE_TRIPLE_AUDIT=1`. The SHA-256 of
all eight complete FP32 prediction rows, serialized little-endian,
matched within each pair. The shader also passed the per-dispatch ARM bit
comparison. Each timed request produced the same eight greedy token IDs
as its model's audit. These checks cover the tested prompts and generated
rows. They do not establish parity for every prompt or accelerator.

Timing used audit off, fresh processes alternating off, on, off, on,
three requests each. All requests set `cache_prompt=false` and reported
zero reused tokens. The table gives median server `prompt_per_second`
over the second and third requests in both processes per mode. Peak is
the largest process VmHWM among the two timed runs. Peak RSS includes
mapped model pages and can fluctuate independently of GPU allocation.
The [raw measurements and hashes](X-ELITE-ASYNC-ADRENO-PREFILL.json)
include each first request and the isolated GEMM digests.

| Model | Prompt | Off tok/s | On tok/s | Change | Peak KiB off / on |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B UD-IQ2_M | 722 | 226.29 | 199.24 | -12.0% | 18660012 / 18659880 |
| MiniCPM5-15B-A2.5B Q4_K_M | 582 | 454.15 | 448.65 | -1.2% | 9746592 / 9764124 |
| Nanbeige4.3-3B Q6_K | 755 | 176.03 | 170.78 | -3.0% | 4499792 / 4512484 |

Qwen4 UD-IQ2_M admitted 256/256 experts per layer in the 15.50 GiB
R4 cache. Request variation was large. Off samples spanned 117.27 to
316.79 tok/s. The measured change is descriptive, with too few samples
to estimate a stable effect. The switch also controls existing expert and
small-lane paths. These comparisons measure the entire switch.

An earlier run with Qwen4 UD-Q4_K_S matched eight full rows
(`7cd2a5cb501ae6a103f8ee872acd5bd0297c96c8341d112ae5fbe513305c4a79`).
Its large QKV gate matrices were Q8_0. Logs showed GPU expert work
and no asynchronous dense verification. The IQ2_M model above has 30
Q4_K matrices of shape 12288 × 2048 and exercised the new graph path.

## Checkpoint diagnostic

The [Wave 8 data](X-ELITE-HYPERDRIVE-WAVE8-BATCH.json) pair the
5,548-token Qwen4 request at 127.50 ms on `c11cca2` with 57.61 ms on
the installed 0.5.19 release. The **follow-up** measured 119.53 and
14.91 ms respectively. The release's 14.91 ms belongs to a different
request from the 127.50 ms measurement.

A separate live check traced `fdatasync` with strace on three uncached
722-token Qwen4 requests per process, CPU only, plain greedy, with row
audit enabled. The plane-head run recorded one 31.11 ms sync starting
4.25 s into request one. Checkpoint times were 50.66, 64.14 and 134.25 ms.
With `OXE_PLANE_HEAD=off` there was no sync and checkpoint times were
50.41, 76.35 and 138.87 ms. The slow third checkpoint recurred without
plane conversion. The governor was schedutil. A spot reading showed
3.418 GHz on all cores. Neither historical frequency nor a causal governor
effect can be inferred. The current snapshot path allocates and copies
recurrent state. This check did not isolate allocation or page faults.
The diagnostic used a development build during compilation and a shorter
prompt without DFlash2. It cannot establish the historical root cause.

## Reproduction

Build on AArch64 with the production ggml objects and glslang installed.
Run on an attended host with the resident service stopped and restore
the service afterward.

```sh
cargo build --release --locked -p server --features hyperdrive,flash,npu-prefill
systemd-run --user --scope -p MemorySwapMax=0 -p SendSIGKILL=no \
  cargo test --locked -p model --features hyperdrive --lib live_prefill -- --ignored --nocapture
```

Use a fresh process per mode, with no sibling helper. The HTTP runs used
`OXN_ATTENDED=1`, `OXE_BATCH_MAX_SEQS=1`, `OXE_VK_ATTN=0`,
`OXE_VK_VERIFY=0` and the following command inside the same type of
no-swap scope. Set `OXE_TRIPLE_SILICON` and `OXE_TRIPLE_AUDIT` as described
above. For Qwen4 append `--engine qwen4 --flash-threads 12 --flash-threads-batch 12`
and pass the first GGUF shard.

```sh
target/release/oxe-server --port 18371 --model "$model" --ctx-size 4096 \
  --spec-type none --oxe-npu-prefill none --no-idle-reprefill \
  --ubatch-size 2048 --oxe-cpus 0,1,2,3,4,5,6,7,8,9,10,11
```

Send this JSON body to `/completion` after the server is listening.
The following Python constructs the exact prompt and request.

```python
prompt = "".join(f"fn add_{i}(x: i32) -> i32 {{ x + {i} }}\n" for i in range(32)) + "fn add_32("
body = dict(prompt=prompt, temperature=0, n_predict=8, return_tokens=True,
            cache_prompt=False, ignore_eos=True)
```
