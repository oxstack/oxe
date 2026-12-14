# Hyperdrive in-process Adreno target tiles

**Experimental, off in auto.** Build the server with `hyperdrive` and select
`OXE_TRIPLE_SILICON=on` for an attended test. The default build has no
new shader compiler requirement. Auto retains the established suffix helper
policy. Off bypasses both paths. The [5.35× result](ADRENO-DP4ACC-TRIPLE-PROD.md)
measured suffix scoring and voting on X Elite. No target speedup or Snapdragon
parity result is claimed here.

## Which work runs where

At `fb27b13` the mixed-dot implementation lived in `crates/triple`. The
shared [Vulkan queue](../../crates/gpu/src/lib.rs) now serves that helper and
the [packed target shader](../../crates/gpu/src/mixed.comp). Vulkan attention
in `model/src/vk_attn.rs` and QSA in `qwen4exp/src/vk_qsa.rs` have separate
formats and capability checks. No new Adreno environment switches are needed.

The [model scheduler](../../crates/model/src/hyperdrive.rs) borrows one
existing worker per submission. Its peers keep running Oryon kernels. A
single engine-owned queue uses a nonblocking lock after lazy setup. The
owner waits for the fence before publishing its output at the usual phase
barrier. No background polling, new worker or speculative KV writer is added.

| Site | Adreno share | Other work |
| --- | --- | --- |
| Partial HMX MoE prefill | First down-projection unit of each CPU subset, up to 512 columns and the first 8–16 routed pairs, Q4_K or Q6_K | HMX retains its original waves. CPU handles gate/up, activation, remaining pairs, other units and combine. |
| CPU dense prefill including FFN | First column unit of a Q6_K projection, up to 16 rows in complete groups of four | CPU processes remaining rows, residual and other units. HMX-owned projections stay intact. |
| Wide LM head | First 512 aligned rows or less of worker zero's first chunk, 8–16 active lanes, Q4_K or Q6_K | Oryon covers the remaining vocabulary and performs logits, top two and candidate handling in the existing order. |

All paths require packed groups of eight rows and K divisible by 256 up
to 4096. Small subsets, incompatible formats, dense Q4_K (different GEMM
order), trace or draft heads and single-token decode keep their existing
kernels. This covers the `model` engine. [Qwen4 mixed tiles](HYPERDRIVE-QWEN4-TRIPLE-SILICON.md) use the same dispatcher. Qwen4's separate streamed
`qwen4exp` planner and its residency quotas are unchanged. The CPU tail is
selected by the existing HMX planner, independently of Vulkan availability.
Scheduling permits overlap. Host submissions alone do not establish
simultaneous kernel occupancy.

## Exactness and fallback

The shader reads ggml's interleaved Q4_Kx8 or Q6_Kx8 weights and existing
signed Q8_K activations. For Q6_K it subtracts the dot of unsigned 32 with
the same activation from the unsigned raw code dot. The signed scaled
block sum is bounded by 2^27. For Q4_K it returns eight scaled integer dots
and one minimum correction. Oryon applies FP32 scales in block order, with
separate multiply and add for Q6_K and eight fused updates followed by a
separate multiply and subtract for Q4_K. The shader has no float reduction.

The existing Wave 6 arithmetic probe must confirm separate multiply and
add/subtract in the compiled ARM kernels. Builds without that probe fall back.
The first tile per site and quantization must match the wide CPU kernel
bit for bit. `OXE_TRIPLE_AUDIT=1` repeats this check on every tile.
Nonfinite outputs fall back before publication. A dispatch failure or
mismatch drops the queue and leaves the entire tile to CPU. Busy or absent
queues return zero completed rows. All modes use identical tile math.
Prefill mode, acceptance, sampling, prefix reuse and taint boundaries stay
under existing engine control.

Setup requires `OXN_ATTENDED=1`, the existing zero-swap and memory headroom
checks, Vulkan 1.3, integer dot, accelerated packed mixed signedness and no
accelerated packed signed dot. The three storage buffers total about
6.22 MiB per active engine plus driver overhead. Dense unpack scratch is
at most 73 KiB and result and reference scratch are each at most 32 KiB.
There is no full projection cache.

With `npu-device`, a 76 KiB FastRPC system-heap allocation backs the
activation binding. The server gathers Q8_K rows into that mapping under
DMA-BUF write sync. Vulkan imports a duplicate fd with foreign ownership
barriers and reads those bytes directly. Import failure retries coherent
staging. This avoids a second Vulkan upload. The CDSP consumes separate
FP16 HMX staging for different experts. It does not read this Q8_K tile,
and there is no direct HMX-output-to-Adreno handoff. The suffix helper
continues sharing its sealed index between both devices.

## Live qualification

Use an attended Linux Snapdragon X session with glslang, Turnip, the
open-source FastRPC headers and a compatible separately installed skeleton.
Run from the repository root. Select `host=yoga` on X Elite X1-85 and
`host=mini` on snapdragon-x-plus X Plus X1-45. Set the models directory to the
parent of `MiniCPM5-15B-A2.5B-GGUF` containing the Q4_K_M and DSpark files.

```bash
set -eu
host=yoga
models=/var/lib/local-ai-models
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/freedreno_icd.json
export OXN_ATTENDED=1 OXE_PREWARM=0
cargo build --release --locked -p server --bin oxe-server --features npu-device,hyperdrive
d=$(mktemp -d)
install -m755 target/release/oxe-server "$d/oxe-server"
systemd-run --user --scope -p MemorySwapMax=0 python3 -B tools/lab/triple_prod.py \
  mini "$d/logs" --hyperdrive "$host" --server "$d/oxe-server" --models "$models"
```

The isolated server has no suffix helper. Port 18371 must be free.
Off, default auto and on each run an audit then a separate timing process
with five uncached requests. The harness fixes the HMX target at 75% of
routed pairs, requests 65 greedy tokens with draft depth seven, checks all
token hashes and compares full prediction-row SHA-256 across audits.
It requires HMX expert calls and verified GPU head and expert dispatch in
on. Inspect the DMA flag separately. Record first and subsequent prompt
and decode rates, wall time, residual HTTP time, idle ticks over five seconds
and VmHWM. The HTTP residual includes queueing and client work. Keep auto
disabled until both hosts pass parity and show repeatable end-to-end gains
within memory, latency and idle budgets. Confirm Turnip instruction selection
in a separate run with `IR3_SHADER_DEBUG=cs,disasm,nocache` and
`MESA_SHADER_CACHE_DISABLE=true MESA_LOG_LEVEL=info`.

```bash
cargo test --locked -p model --features hyperdrive hyperdrive
cargo test --locked -p oxe-gpu --features hyperdrive,suffix
cargo test --locked -p oxe-gpu --features hyperdrive mixed_device_differential -- --ignored
```

The last command permits any Vulkan 1.3 integer-dot driver in the unit-test
binary. It compares every integer output with scalar decoding, including
maximum tiles. Production retains the mixed acceleration gate.

## Development checks

On the x86_64 build host the Vulkan test passed against the scalar decoder
for both formats, including 512 × 16 outputs with K = 4096. SPIR-V validation
passed for Vulkan 1.3 and disassembly contained packed `OpSUDot`. A separate
empty-driver test verified clean setup failure. These checks do not cover
the Turnip compiler or DMA-BUF import.

Under QEMU AArch64 with GNU 14.3, the same scalar decoder supplied the
integer results for the model differential test. The FP32 reduction matched
the linked ARM wide kernels bitwise for every M from 8 through 16, both
Q4_K and Q6_K, 16 output rows, K = 2048. The mock tests also exercised
contention, failed dispatch, queue release and the CPU remainder boundary.
These tests make no throughput claim.
