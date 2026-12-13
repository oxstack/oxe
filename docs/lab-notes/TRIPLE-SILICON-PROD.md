# Strict triple-silicon lookahead in oxe-server

The [T5-E experiment](TRIPLE-SILICON-EXECUTION.md) demonstrated concurrent
hardware execution. Its single-token baseline differs from the production
baseline here, which already has SAM and a companion neural drafter.

## What runs

The default `OXE_TRIPLE_SILICON=auto` policy checks the last 256 prompt
tokens for a repeated eight-token suffix with matching first halves and
conflicting second halves. It measures an ordinary speculative cycle first.
A 16-token commit keeps the CPU path. Otherwise an eligible follow-up can
start the helper. Auto stops on a short commit or if verification time per
committed token fails to improve. That decision excludes cold setup.
`on` skips the conflict and speed tests but still requires a matching
suffix and target anchor. `off` bypasses the scheduler.

The path needs plain strict greedy decoding, speculation at the normal
depth, at least 32 requested outputs and room for a full 16-lane block.
Short prompts, adjusted logits, schemas, sampling and relaxed modes keep
their existing paths. The request owns the index and pending proposal.
Only one helper can hold a lease per server process. Missing devices,
insufficient headroom, a busy lease, failed IPC or a response timeout
leave the target available. Admission checks MemAvailable and each
finite cgroup v2 memory.max and memory.high for 1 GiB of headroom,
and an effective memory.swap.max of zero. Below 112 MiB CmaFree the
headroom requirement doubles. On this host the helper still placed the
index and ran with as little as 1,408 KiB CmaFree while the Qwen4 cache
was resident. The bounded 48 MiB DMA budget and successful device calls
are required before a proposal can be used.

The optional sibling executable `oxe-triple` uses the T5-E HMX suffix
projection and Vulkan suffix ensemble. Only token IDs travel over the
pipes. The server checks the returned IDs against the prompt index and
vocabulary. It submits the tentative block's final eight tokens before
CPU verification. Reuse requires the predicted position and suffix, plus
the next CPU winner. The existing MiniCPM DSpark/DFlash2 and Qwen4 graph
verifiers own all target arithmetic, commits, rewind and KV. Closing the
pipe joins the two workers in the helper and releases FastRPC.
No SDK headers are needed to build the server.

## Reproduction

Use a private directory outside the checkout for the device build.
The current helper requires glslang, the open-source FastRPC headers, an attended session
and a compatible separately built DSP skeleton. Install the helper beside
the server before startup. Keep the normal service running on its own port.
The harness starts a separate loopback server on port 18371 for each mode.
See [Adreno mixed dot and DMA-BUF](ADRENO-DP4ACC-TRIPLE-PROD.md) for the
X Elite 10+2 build and comparison against the original FP16 helper.

```bash
set -eu
cargo build --release --locked -p server --features flash
FASTRPC_INC=/usr/include/fastrpc cargo build --release --locked --manifest-path crates/triple/Cargo.toml
install -m755 crates/triple/target/release/triple target/release/oxe-triple
d=$(mktemp -d)
bash npu/oxn/dsp/build.sh --sdk "$HOME/.local/opt/qualcomm/Hexagon_SDK/6.7.0.0" --out "$d"
export FASTRPC_LIB=/usr/lib/libcdsprpc.so OXN_ATTENDED=1 DSP_LIBRARY_PATH="$d;/usr/lib/dsp"
export OXE_VK_ATTN=0 OXE_VK_VERIFY=0 OXE_VK_ZEROCOPY=0 OXE_VK_QSA=0 OXE_PREWARM=0
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/freedreno_icd.json
for model in mini qwen; do
    systemd-run --user --scope -p MemorySwapMax=0 python3 tools/lab/triple_prod.py "$model" "$d"
done
```

[The harness](../../tools/lab/triple_prod.py) sends six requests to each
server. MiniCPM receives prose, fresh code, a warm edit, a late conflict
after a longer match, the T5-E conflict and a simple repeat. Qwen4 receives
the last three first to exercise admission before diverse inputs fill
the expert cache. The order stays fixed across modes within each model.
The MiniCPM edit changes a signature. The Qwen4 edit changes the function
body at the recurrent state checkpoint. Each request asks for 65 tokens
at temperature zero with EOS stopping disabled.

The first three processes use `OXE_TRIPLE_AUDIT=1` to hash full prediction
rows in generation order, including the prefill winner row. The next three
use the ordinary argmax path for timing. Each pass runs off, default
(variable unset), then on. Token hashes cover little-endian u32 IDs and
logit hashes cover little-endian f32 bits. The harness checks every token
digest against off and compares both sets of full rows with the off audit.
It requires multi-job device execution in each enabled audit and prefix
reuse in every warm edit.

## Reading the measurements

The harness output gives run, case, evaluated
tokens, cached tokens, end-to-end tok/s, predicted tok/s, wall ms, reaped
child CPU ticks and token SHA-256. A logits line gives vocabulary size and
row SHA-256. HTTP wall time includes prompt evaluation, any helper startup
on the critical path and response transfer. It excludes model loading.
Child ticks are sampled 150 ms after the response. They indicate helper
activity, not accepted tokens. The helper records the summed intersection
of NPU and GPU worker call intervals. This does not measure kernel occupancy
or the duration of simultaneous execution with CPU verification.

Each timing is one observation. Cache state, clock rates and memory
pressure can vary between processes. Deltas include those effects.
A request bypassing the helper pays no device setup or IPC. Eligible
requests still check suffixes and can pay for a trial before auto stops.
