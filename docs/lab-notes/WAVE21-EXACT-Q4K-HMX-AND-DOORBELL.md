# Wave 21 on Snapdragon X Plus · exact Q4_K and a CDSP doorbell

14 December 2026 · preview on X1P42100, eight Oryon cores, 32 GiB,
Linux AArch64, Hexagon v73, 8 MiB VTCM. Base `b9db356`.

**Keep both experiments off for inference.** The eight-lane Q4_K projection
matched the CPU bit for bit but was much slower than FP16 and W8. The queue
cut median echo latency to 0.573 µs. No model workload demonstrated a 3%
critical-path improvement from it. Both switches select ignored live tests
only. Existing inference dispatch, KV reuse and verification stay unchanged.

## What exactness costs

The host unpacks GGUF nibbles into signed byte tiles and decodes all eight
six-bit scale and minimum pairs per 256 weights. Each 32-element HMX dot
uses unsigned activations `a+128`, weights `q-8` and bias
`-128 * sum(q-8)`. HVX restores `8 * sum(a)` and multiplies the resulting
integer by the subgroup scale. It separately accumulates
`minimum * sum(a)`. Scales never enter the HMX weight byte.

The single-dot mode reads three bytes because 32 products can reach +32768.
Its integer result alone cannot reproduce the rounding history of
`ggml_vec_dot_q4_K_q8_K_generic`. The CPU retains eight separate sums for
K indices modulo eight. In exact mode each token uses eight HMX rows with
the other positions masked to signed zero. Four active positions per
subgroup bound the dot magnitude by 4096, so two byte stores suffice.
The eight rows collectively cover all 32 products. HVX keeps the eight
integer results separate. The ARM host reduces integer minimum corrections
and applies the block FP16 scales times Q8_K activation scale with eight
ordered f32 FMA chains, a separate negative minimum FMA and the final
ordered scalar fold. This is a hybrid projection benchmark.

### Projection results

Real expert zero from `blk.1.ffn_gate_exps.weight` of MiniCPM5-15B-A2.5B
Q4_K_M and `blk.10.ffn_gate_exps.weight` of Qwen4-35B-A3B UD-Q4_K_S
(first shard). Both have K=2048 and N=512. Activations use the deterministic
seed 42 generator in [probes.rs](../../crates/oxn/src/device/probes.rs)
and native Q8_K quantization. Every f32 bit pattern from the eight-lane
path matched `kernels_sys::vec_dot_generic(QType::Q4K, ...)` at every M.
The smaller runs reuse prefixes of the 2048-row input. At M=2048 this
covers 1,048,576 outputs per model. The last column counts **single-dot**
mismatches. FP16 and W8 are throughput controls with different arithmetic.

Cells give **DSP pcycles / wall-clock projection rows per second**. A row
represents one token through one expert gate. These rates do not describe
whole-model prefill or generation. FP16 and W8 use the current GEMM op
with dequantized or requantized weights and FP16 activations, M padded
to 32 for M=16, one warmup and the median cycle sample of five calls.
Q4_K uses one timed sweep per mode in chunks of at most 64 tokens. Timing
includes activation tile packing, RPC and host fold. Initial weight packing,
input quantization and CPU reference generation are outside the timer.
The comparison favors the prepacked baselines. DSP cycles alone already
rule out promotion.

| Model | M | FP16 | W8 | Single dot | Exact | Single-dot errors |
|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 16 | 50,876 / 165965 | 67,966 / 145455 | 2,368,385 / 7329.3 | 4,454,468 / 3821.9 | 6,616 |
| MiniCPM5 | 32 | 50,931 / 324567 | 68,190 / 287369 | 2,343,492 / 12349.8 | 8,926,667 / 3857.8 | 13,335 |
| MiniCPM5 | 64 | 55,949 / 631444 | 72,603 / 546136 | 2,358,284 / 18625.5 | 17,871,891 / 3790.3 | 27,025 |
| MiniCPM5 | 256 | 108,316 / 1750427 | 116,281 / 1685597 | 9,438,688 / 18628.0 | 71,655,417 / 3779.2 | 108,797 |
| MiniCPM5 | 2048 | 754,177 / 3370328 | 766,942 / 3363409 | 75,227,827 / 18514.6 | 572,759,249 / 3762.9 | 868,847 |
| Qwen4 | 16 | 50,865 / 168606 | 68,198 / 147126 | 2,373,245 / 7303.2 | 4,451,534 / 3834.3 | 6,651 |
| Qwen4 | 32 | 50,894 / 326115 | 67,718 / 287910 | 2,352,768 / 12379.6 | 8,926,039 / 3851.3 | 13,410 |
| Qwen4 | 64 | 55,897 / 636025 | 72,682 / 548570 | 2,352,350 / 18683.2 | 17,830,912 / 3732.4 | 27,041 |
| Qwen4 | 256 | 107,408 / 1793219 | 115,547 / 1759825 | 9,403,574 / 18694.8 | 71,481,200 / 3757.2 | 108,979 |
| Qwen4 | 2048 | 753,931 / 3347373 | 765,801 / 3349656 | 75,115,180 / 18687.2 | 572,389,613 / 3725.4 | 872,040 |

### VTCM and HVX

The probe reserves 100,352 bytes of VTCM. Each 64×32×256 physical tile
copies 18,432 activation bytes and 11,264 weight bytes in and 16,384
integer result bytes out. The 49,152-byte readout area holds eight
three-plane tiles, with the third plane unused in exact mode. T0 issues
eight separate HMX calls per physical tile. The worker pool unpacks,
corrects and scales after all eight finish. Transfers are synchronous.
Exact mode at M=2048 processes 32,768 physical tiles and returns 512 MiB
of partial sums in 16 MiB chunks. This cost persists even with no 10-bit
weight multiply. The HVX interval includes dispatch and join. The residual
includes DMA and driver overhead and is not a pure bandwidth measurement.

| Model | M | Exact HMX cycles | HVX cycles | Remaining cycles |
|---|---:|---:|---:|---:|
| MiniCPM5 | 16 | 1,785,173 | 1,947,632 | 721,663 |
| MiniCPM5 | 32 | 3,578,997 | 3,865,603 | 1,482,067 |
| MiniCPM5 | 64 | 7,149,951 | 7,745,016 | 2,976,924 |
| MiniCPM5 | 256 | 28,605,048 | 31,058,347 | 11,992,022 |
| MiniCPM5 | 2048 | 228,835,263 | 248,039,319 | 95,884,667 |
| Qwen4 | 16 | 1,790,273 | 1,941,543 | 719,718 |
| Qwen4 | 32 | 3,577,452 | 3,879,245 | 1,469,342 |
| Qwen4 | 64 | 7,152,907 | 7,740,294 | 2,937,711 |
| Qwen4 | 256 | 28,619,310 | 30,983,368 | 11,878,522 |
| Qwen4 | 2048 | 228,898,556 | 248,073,752 | 95,417,305 |

## Persistent echo queue

A single blocking RPC holds the session mutex while the DSP consumes up
to 65,536 sequence numbers. The 16 KiB rpcmem ring has 64 slots. Request
and acknowledgement each own 128 bytes. The producer allows one outstanding
echo, uses ARM `dc civac` and `dsb sy`, and checks every acknowledgement.
The DSP uses `dccleaninva` and `syncht`. Acknowledging UINT32_MAX stops the
loop. The host joins the invoking thread before closing the session. The
19.2 MHz timer bounds idle polling to 50 ms and total duration to two
seconds. This probe accepts no arbitrary command pointers.

Nearest-rank µs per operation. For groups of 64 these are percentiles of
whole-call elapsed time divided by 64. A batch includes command DMA,
validation and resource acquisition. The in-call loop writes a volatile
echo sequence. Empty uses method 3 with zero input and output buffers.

| Path | Calls or exchanges | Median | p95 | p99 |
|---|---:|---:|---:|---:|
| Empty FastRPC | 4096 | 47.762 | 50.314 | 57.084 |
| Standalone ECHO | 4096 | 59.949 | 62.085 | 64.532 |
| BATCH × 1 | 4096 | 64.792 | 67.397 | 70.522 |
| BATCH × 64 | 4096 | 1.3534 | 1.3884 | 1.4356 |
| In-call loop × 64 | 4096 | 0.9416 | 0.9790 | 1.0238 |
| Shared ring | 8192 | 0.573 | 0.781 | 0.782 |

The ring includes cache maintenance. Its RPC setup is amortized and stop
is outside the samples. The active producer polls. A separate unattended
queue returned after 50.45435 ms. The open host process then used zero
user plus system scheduler ticks over two seconds (0.000% at that
resolution). This does not measure DSP power. A separate test raised
SIGTERM after acknowledgement 128, observed the stop acknowledgement,
joined, closed and exited successfully. No persistent thread runs in
the resident server. The allocator returned to 490,336 available pages
after both tests, 100% of the starting count. CmaFree was 1,961,344 KiB
before and after the final group.

## Regression checks on the open image

Native Clang 24.0.0git at `a5871cf9003edf4c738f8741a61ac33e64717f0a`,
LLVM MC and lld produced SHA-256
`6bcf795909b2333ab34c03c02b1115aef0aceeebdc1d61e7fe676b1a5c12bff0`
in the standalone setup, temporary install and package smoke test.
The linked audit checked 99 T0 symbols, zero HVX hits, seven clears,
13 activation/weight pairs, seven retained byte stores, six final byte
stores, one halfword store and two FP16 stores. This audit covers the
named drivers. The new worker runs under pool ownership.

The installed v0.6.0 server SHA-256 was
`1042d272be1f582e1063ae7cedc3097bcced08d73834dad56dfc80be164b2472`.
Used the [Wave 20 protocol](X-PLUS-WAVE20-DSP-PINGPONG.md) and
[open-image reference digests](ZERO-SDK-OPEN-LLVM-HEXAGON.json) under
MemorySwapMax=0 with the temporary DSP path. Each nine-token greedy
request used strict mode, no prompt cache, EOS ignored, depth seven,
8192 context and full-logit audit. These five checks cover existing
inference ops. Both nine-token ID and full little-endian prediction-row
hashes matched for every request. Audit throughput includes hashing and
some concurrent build activity. It is not a release benchmark.

| Workload | Input | Audit prefill tok/s | Full prediction SHA-256 |
|---|---:|---:|---|
| Nanbeige W8 | 2414 | 298.53 | `51933cd155fb5d3a42d69140e2e915ef9b98d09bc11e01285897a33378a78427` |
| Nanbeige W8A8 | 2414 | 292.78 | `25beb99901224cb673cd8b84b0092e07269b6758185743fa108abfa47f10cf4c` |
| MiniCPM5 W4A8 | 2129 | 784.64 | `118565aec13f4ae16151a79ec18b3610d5c5d1f359295fc1a6c02a2c2f05261a` |
| MiniCPM5 W4A8 | 4064 | 495.96 | `3f3f732e6c66a5f6d121dc2bb90010b51c59e15eabde4fe8fef76e9c0247dad8` |
| Qwen4 W8 | 5548 | 163.64 | `6dfc54898533b4a3d98991205ad55d385971b38ff345499b102a921950b41c22` |

Each server received SIGTERM and exited zero. CMA availability returned
to baseline each time. The user service returned HTTP 200 after restart. With no model loaded,
its systemd CPUUsageNSec increased by zero across five idle seconds.
The installed user skeleton stayed at SHA-256
`d260ad9b53043d0c0d41c4bd3bd2d608ca6f6860463b608b6505c5ae13c5c99a`.

## Reproduce the attended probes

Use the [native toolchain](../HEXAGON-NPU.md) and open FastRPC headers.
Set GGUF to one of the files above. Run each test in its own process.

```bash
set -eu
tools/setup-hexagon-npu.sh --open-llvm --build-only --out /tmp/oxn-w21
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export DSP_LIBRARY_PATH='/tmp/oxn-w21;/usr/share/qcom/hexagon/v73'
export OXN_ATTENDED=1 OXN_DOORBELL=on OXN_Q4K_HMX=on
export GGUF=/path/to/model.gguf
trap 'systemctl --user start oxe.service' EXIT
systemctl --user stop oxe.service
for test in doorbell ring_term q4k; do
  cargo test --release --locked -p oxn --features device --lib "device::probes::$test" \
    -- --ignored --exact --nocapture --test-threads=1
done
```
