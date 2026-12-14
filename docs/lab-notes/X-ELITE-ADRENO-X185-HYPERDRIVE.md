# X Elite Adreno X1-85 Hyperdrive qualification

Yoga, 2026-12-14. Base `c11cca21b6f09d1f6d996491ab26e585fdf1190a`,
Linux 7.3.6-47-omarchy aarch64, 12 Oryon CPUs, Adreno X1-85,
Turnip Mesa 26.3.1-arch1.3 (Vulkan 1.4.363).
The mixed path passed the bitwise checks below. **Keep target offload
experimental.** Even the tuned GPU path lost every isolated tile comparison
to 12 cores. Auto policy is unchanged.

## What ran

Vulkan reported subgroup size 128 (64–128), shader integer dot product,
accelerated packed 4×8 mixed signedness and no accelerated packed signed dot.
Turnip emitted `dp4acc.mixed.low` in the target compute shader (136 matches
with the shader cache disabled). This is a compiler observation, not a count
of instructions executed per tile.

* The GPU test compared every returned integer with scalar decoding, including
  512 × 1, 512 × 8 (K=2048) and 512 × 16 (K=4096) for Q4_K and Q6_K.
* The live model test checked FP32 bits against ARM on synthetic packed data
  for both formats, both head and routed expert sites, 16 rows, K=2048,
  every M from 8 through 16. Expert 1 used reversed activation pointers.
  The 384-row benchmark also checked every output at M=1, 8 and 16.
  Production single-token decode stays on CPU.
* The server ran without the NPU feature, with `--oxe-npu-prefill none`,
  no sibling helper, coherent staging and `MemorySwapMax=0`. The HMX
  partial-expert scheduler was therefore inactive. There is no claim here
  about routed GPU throughput in a live HMX session.

## Tile timings

Microseconds per 384-row tile. Each entry is the median of five runs of
64 warm repetitions in the optimized Cargo test profile. CPU workers each
computed 32 rows. The timed CPU interval included start and end barriers
and excluded thread creation. The GPU interval included staging, queue
submission, fence and ordered ARM reduction. Inputs were reused, so this
is a hot working set. Speedup is CPU time divided by tuned time.

| Format | K | M | CPU 12c | PR #97 | Tuned | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K | 1024 | 1 | 4.34 | 715.71 | 77.43 | 0.056× |
| Q4_K | 1024 | 8 | 8.08 | 2473.50 | 124.58 | 0.065× |
| Q4_K | 1024 | 16 | 9.81 | 4490.28 | 217.36 | 0.045× |
| Q4_K | 2048 | 1 | 4.39 | 1397.85 | 134.56 | 0.033× |
| Q4_K | 2048 | 8 | 12.53 | 4499.87 | 259.94 | 0.048× |
| Q4_K | 2048 | 16 | 18.67 | 8493.17 | 487.92 | 0.038× |
| Q6_K | 1024 | 1 | 5.57 | 347.41 | 103.74 | 0.054× |
| Q6_K | 1024 | 8 | 8.17 | 1843.76 | 193.83 | 0.042× |
| Q6_K | 1024 | 16 | 9.98 | 2700.06 | 343.66 | 0.029× |
| Q6_K | 2048 | 1 | 6.36 | 862.27 | 140.81 | 0.045× |
| Q6_K | 2048 | 8 | 11.48 | 2638.00 | 366.34 | 0.031× |
| Q6_K | 2048 | 16 | 17.40 | 4618.35 | 936.12 | 0.019× |

Turnip lists uncached coherent memory first. Preferring cached coherent
memory for the result binding alone dropped Q4_K 2048 × M8 from 4499.87 to
909.28 µs and Q6_K from 2638.00 to 657.50 µs. The input mappings and suffix
helper keep their original selection. No buffer grew.

With cached readback I also tested 64 and 128 threads per group with 1, 4
and 16 workgroups per activation lane. The groups divide independent K
blocks, leaving the CPU reduction order intact. For example, median Q6_K
K=2048 M8 times before scale reuse were 657.50, 517.45 and 634.72 µs at 64
threads and 583.90, 351.50 and 495.94 µs at 128 threads. The 128-thread
variants leave half a group inactive on the observed 64-row dense panels.
I retained 64 threads and four groups per lane and reused decoded scales
across lanes in groups of eight packed rows (1 KiB of scale scratch).
This combination improved every measured shape over the original path.
There was no universal workgroup winner. The owner still stages weights
and waits for a fence before reducing the tile. Increasing the share sent
to this synchronous path is unsupported by these data.

## Strict HTTP comparison

The release binary built from the code in
`06898ac4ee73715745b29c1cc6773702bb4260b7` had SHA-256
`f27717f5394ea76e7a624daf2f99692fd7fdbe3ab72875347effe8f87b68260e`.
The [harness](../../tools/lab/triple_prod.py) used the 32-function Rust
prompt, 4096 context, 2048 ubatch, CPUs 0–11, one sequence, temperature
zero and 65 generated tokens ignoring EOS. Each depth ran off then on,
a separate audit process per mode followed by five timing requests per
mode. Every request had zero cached prompt tokens. Drafting can reuse
learned matches on repeated prompts. These decode rates describe this
repetitive code workload only. I excluded exploratory runs that overlapped
compilation or unit tests.

MiniCPM5-15B-A2.5B-Q4_K_M used its DSpark draft and 582 prompt tokens.
Nanbeige4.3-3B-Q6_K used Nanbeige4.3-3B-Dflash2-Q4_K_M and 755 prompt
tokens. Both logged verified Q6_K dense prefill (64 rows × 16 lanes).
MiniCPM5 also logged a verified Q6_K head (512 rows × 8 lanes).
Nanbeige's GGUF output.weight is Q8_0 (3072 × 166144) and remained on CPU.
Depth is a draft cap. The log records the first verified tile per site and
format. Only the synthetic differential establishes full M=8…16 coverage.

All rates and times except the first HTTP column are medians of the five
timing requests. HTTP includes prompt and generation. Residual subtracts
server prompt and decode time from the Python client's wall time and includes
queueing. Speedup divides off by on median HTTP time at the same depth.
VmHWM comes from the timing process. Each process accumulated zero CPU
ticks during a five-second idle sample.

| Model | Depth | Mode | Prompt tok/s | Decode tok/s | First HTTP ms | HTTP ms | Speedup | Residual ms | VmHWM KiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5 | 7 | off | 450.73 | 230.93 | 2212.65 | 1603.48 | — | 1.640 | 10,746,316 |
| MiniCPM5 | 7 | on | 470.55 | 216.81 | 2018.94 | 1538.27 | 1.042× | 1.622 | 10,744,912 |
| Nanbeige | 7 | off | 182.01 | 84.08 | 5466.76 | 4923.17 | — | 1.911 | 5,946,748 |
| Nanbeige | 7 | on | 176.77 | 83.22 | 5666.42 | 5136.99 | 0.958× | 1.610 | 5,959,388 |
| MiniCPM5 | 15 | off | 479.93 | 220.68 | 1925.07 | 1639.83 | — | 1.181 | 10,748,900 |
| MiniCPM5 | 15 | on | 436.20 | 207.62 | 2016.27 | 1665.12 | 0.985× | 1.699 | 10,747,384 |
| Nanbeige | 15 | off | 187.19 | 66.67 | 5663.23 | 5104.87 | — | 1.806 | 5,947,152 |
| Nanbeige | 15 | on | 176.48 | 74.82 | 5749.11 | 5177.30 | 0.986× | 1.589 | 5,961,016 |

Each model produced one token digest across all 24 requests (two depths,
two modes, one audit and five timings per combination). Its four audits
also agreed on the SHA-256 of all 65 prediction rows, with 130560 logits
per row for MiniCPM5 and 166144 for Nanbeige. Token hashes cover 65
little-endian u32 IDs. No parity or dispatch failure was logged.

| Model | Token SHA-256 | Prediction rows SHA-256 |
| --- | --- | --- |
| MiniCPM5 | `d4b80341e8c352dca12d06e776f3264b398663b1570577cec36279c068fb11cf` | `ab612e160c8836f1ec7ff3903409b9557d8131681f8f501455f2889a3d73b783` |
| Nanbeige | `21995bd1ee51678cbd0a69e76874aa1362210ee5f40425e2a6086318e6664d89` | `07626d7d5e1aab63977fc4ed550ac05e5062b8f3c5f391c50e4bfc26b649cd45` |

The depth-7 MiniCPM5 wall-time gain reversed at depth 15. Only 512 of
130560 head rows (0.39%) went to the GPU on a verified wide call. The
first dense tile covered just 16 prompt positions and 64 output columns.
Timings varied within each five-request block and off always ran first.
These measurements cannot establish a repeatable end-to-end advantage.
Strict acceptance, prefill mode, KV handling and the automatic device
policy are unchanged.

## Reproduction on Yoga

Use an attended session with Turnip and glslang. The server and device
tests below use zero-swap scopes. Ensure the installed service has
`SendSIGKILL=no` and port 18371 is free.

```bash
set -eu
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/freedreno_icd.json
export OXN_ATTENDED=1 OXE_PREWARM=0
scope() { systemd-run --user --scope -p MemorySwapMax=0 "$@"; }
scope cargo build --release --locked -p server --bin oxe-server --features hyperdrive
scope env IR3_SHADER_DEBUG=cs,disasm,nocache MESA_SHADER_CACHE_DISABLE=true MESA_LOG_LEVEL=info \
  cargo test --locked -p oxe-gpu --features hyperdrive mixed_device_differential -- --ignored --nocapture
scope cargo test --locked -p model --lib --features hyperdrive live_mixed -- \
  --ignored --nocapture --test-threads=1

d=$(mktemp -d)
install -m755 target/release/oxe-server "$d/oxe-server"
restore_service() {
  systemctl --user start oxe.service
  curl --retry 30 --retry-connrefused --retry-delay 1 -fsS -w '%{http_code}\n' http://127.0.0.1:8090/health
}
test "$(systemctl --user show oxe.service -p SendSIGKILL --value)" = no
trap restore_service EXIT
systemctl --user stop oxe.service
for depth in 7 15; do
  for model in mini nan; do
    models=/var/lib/local-ai-models
    if [ "$model" = nan ]; then models="$HOME/.cache/oxe/yoga-tsunami3"; fi
    scope python3 -Bu tools/lab/triple_prod.py "$model" "$d/$model-$depth" \
      --hyperdrive yoga-cpu --depth "$depth" --server "$d/oxe-server" --models "$models"
  done
done
```
