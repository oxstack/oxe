# Qwen4 mixed-dot overflow and split vocabulary

Experimental on Linux aarch64. Build with `flash,flash-npu-device,hyperdrive`
and set `OXN_ATTENDED=1 OXE_TRIPLE_SILICON=on`. The default `auto` leaves
these target tiles on Oryon. `off` also disables the separate suffix helper.
No Snapdragon speedup or end-to-end parity measurement is claimed here.

## Work ownership

* The HMX planner in [qwen4_experts.rs](../../crates/qwen4exp/src/qwen4_experts.rs)
  retains ownership of its original experts and slots. A worker stealing
  a ready CPU slice while HMX runs can submit the 512-row gate projection
  for packed Q4_K or Q6_K, K=2048. It computes up, SwiGLU and down on
  Oryon. Other workers continue processing their own slices. This also
  works for CPU waves after collection. Resident counts alone do not
  predict GPU work. The routed pairs, quantization and wave schedule matter.
  LUT4, raw, Q5_K and R4 layouts stay on their existing paths.
* In [flash_graph.cpp](../../crates/qwen4exp/csrc/flash_graph.cpp), worker
  zero offers up to 512 rows from the first strip of the 248,320-row
  packed Q4_K/Q6_K output, K=2048. It submits at most 16 active lanes
  per wave. Peers retain their packed or plane ranges. The owner finishes
  its strip on CPU before the original top-two scan, watched logits and
  two-wave decisions. Full-logit calls write directly to the original
  lane stride. Interleaved prefill GEMM stays on CPU.
* Graphs share one weakly registered queue. The last graph and in-flight
  borrow release the queue. No polling thread, KV pointer, new HMX slot
  or change to fast-mode acceptance is involved. Overlap is possible
  when peers have work. Confirm simultaneous execution with device traces.

The [shared dispatcher](../../crates/model/src/hyperdrive.rs) requires
the existing cgroup and CMA headroom checks, zero swap allowance and the
packed mixed-dot capability. Its [shader](../../crates/gpu/src/mixed.comp)
produces integer terms. Oryon applies the original FP32 scale and reduction
order. The first tile per site, type and lane count is compared bitwise
with the CPU kernel. `OXE_TRIPLE_AUDIT=1` checks every tile. An unavailable
or busy queue returns the slice to CPU. An error or parity failure drops
the queue. A late failure in a multi-dispatch gate causes a full CPU retry
before any output is consumed.

The activation binding imports a dedicated 76 KiB FastRPC DMA-BUF when
available. Each dispatch packs existing Q8_K lanes into that mapping,
with no additional driver upload of the activation buffer. HMX uses its
own activation format. The import does not alias a live HMX buffer.
Weights are staged per tile. The existing coherent Vulkan fallback logs
`activation_dma=false`. Only `activation_dma=true` confirms import.

## What the differential tests cover

The Vulkan test compares every shader integer against an independent
scalar decoder for M=1, 8, 16 and 64, with 64 split into four dispatches.
It permits other Vulkan 1.3 integer-dot devices in the GPU unit test only.
The model mock feeds those scalar terms to the production FP32 reducer.
On aarch64 the test compares float bits with linked Oryon kernels,
including random scales for every lane count from 1 to 16. Busy and lost
queues must leave the CPU range available. The Qwen4 test simulates the
vocabulary merge for padded strips and the full 248,320-row stride.
These tests do not exercise FastRPC import or simultaneous CDSP execution.

## Reproduce

Use the production ggml archives, open FastRPC ABI headers and glslang
described in the [engine notes](HYPERDRIVE-TRIPLE-SILICON-ENGINE.md).
Run on both a 32 GiB Snapdragon X Elite and X Plus with an attended CDSP
installation. Set `MODEL` to the first Qwen4-35B-A3B UD-Q4_K_S shard.

```sh
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/freedreno_icd.json
cargo test --locked -p qwen4exp --features hyperdrive --lib triple::
cargo test --locked -p model --features hyperdrive --lib hyperdrive
cargo test --locked -p oxe-gpu --features hyperdrive mixed_device_differential -- --ignored
cargo build --locked --release -p server --features flash,flash-npu-device,hyperdrive

run_qwen() {
  systemd-run --user --scope -p MemorySwapMax=0 env OXN_ATTENDED=1 \
    OXE_TRIPLE_SILICON="$1" OXE_TRIPLE_AUDIT="$2" \
    target/release/oxe-server --engine qwen4 --model "$MODEL" --alias qwen4 \
    --host 127.0.0.1 --port 8098 --oxe-npu-prefill device --ubatch-size 2048
}
run_qwen on 1
```

In a second terminal, use the same fixed prompt for each fresh process.

```sh
jq -n --rawfile prompt prompt.txt \
  '{model:"qwen4",prompt:$prompt,temperature:0,max_tokens:256,stream:false}' |
  curl -fsS -H 'Content-Type: application/json' --data-binary @- \
    http://127.0.0.1:8098/v1/completions | tee result.json | jq '.usage, .timings'
jq -j '.choices[0].text' result.json | sha256sum
```

Check for verified Expert and Head log entries and compare strict outputs
with `run_qwen off 1`. A text hash alone cannot prove logit parity.
Stop each process gracefully and let CDSP drain before restarting.
Time `run_qwen off 0` and `run_qwen on 0` separately, with identical
cold cache state and CPU placement. Record actual prompt and output token
counts, whole-prompt prefill, sustained decode, streaming TTFT, peak
VmHWM, idle CPU, driver version, import status and HMX residency. Keep
audit runs separate from throughput measurements.
