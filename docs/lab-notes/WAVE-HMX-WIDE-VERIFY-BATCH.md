# Packed verification on Snapdragon X Elite

## Experiment

Linux aarch64, X1E80100, 12 Oryon cores, 32 GiB, 2 GiB CMA, v73.
Base `25f49ec`. Installed DSP SHA-256
`615e71fdc87febc924eccc0b1401637386df42d9f0d08f815225f094ab61ce1c`.
The production engine already offers resident HMX for relaxed multi-slot
verification from 32 rows under `OXE_BATCH_NPU=on`. The ignored test
also probes 16 rows. Only the test engine can lower the threshold.
It sets the NPU request bit without enabling pruning or relaxed acceptance.
The routed and shared experts stay on CPU. The HMX path stages activations
in half precision. Reusing a native quantized weight does not preserve
CPU activation quantization or accumulation.

Each stream starts at token 1000 + slot index with empty F16 KV, context
capacity 256. The control runs eight greedy steps serially in each of 32
streams before attaching the DSP. Packed runs use fresh private slots.
Width one feeds back each winner. Width four replays the control inputs
in two calls, committing all four rows. Its rate counts evaluated rows,
including any divergent predictions. No drafting, prompt processing,
networking or hash time enters the verify + commit timer. B=1 measures
the singleton packed API. These short runs cannot establish a production
singleton latency bound or predict HTTP throughput.

A stream matches when its eight IDs and their SHA-256 match the serial
control. Each logit row is checked independently by SHA-256 over all f32
bits. Aggregate hashes below use slot order then time order, little-endian
u32 IDs or concatenated binary row digests. Rates are aggregate per second.

## Results

Each process measured CPU then trial in ascending B for each width.
The two processes per model set `OXN_DOORBELL=on` then `off` respectively.
CPU controls always matched all B streams and all 8B rows. The last two
columns count matches for the trial in each process. HMX calls are the
verify counter delta and were identical across transports. Zero calls
means a CPU control even in the trial. In each digest block a repeated
pair appears only once, including when width four reproduces width one.

Nanbeige prepared 110 dense and 22 fused projections. HMX crossed CPU
throughput at 128 rows in both sweeps. At that width, enabled doorbell
and ordinary FastRPC produced different predictions. A preliminary
doorbell run matched the ordinary FastRPC hashes, so the divergence
cannot be attributed to transport alone. That run included concurrent
compilation during serial control and is excluded from the timing tables.
The cause of the divergent run is unresolved.

MiniCPM5 prepared 29 dense and 29 fused projections. At B=32 with
one row per slot the CPU won both times. Some four-row trials were
faster, but every trial with actual offload on either model failed
full-row equality. No threshold qualifies for strict mode. The existing
production routing stays unchanged. No CPU overlap experiment was
promoted or timed.

### Nanbeige4.3-3B Q6_K

Doorbell on, serial 15.83 tok/s, 4593028 KiB peak RSS.

Doorbell off, serial 15.15 tok/s, 4593224 KiB peak RSS.

| B | Width | M | CPU (on) | Trial (on) | CPU (off) | Trial (off) | HMX calls (on) | Streams on / off | Rows on / off |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 15.14 | 10.27 | 17.32 | 17.13 | 0 | 1 / 1 | 8 / 8 |
| 8 | 1 | 8 | 94.14 | 86.91 | 86.77 | 93.02 | 0 | 8 / 8 | 64 / 64 |
| 16 | 1 | 16 | 135.65 | 38.08 | 102.99 | 42.61 | 1408 | 13 / 13 | 0 / 0 |
| 32 | 1 | 32 | 126.47 | 66.04 | 107.45 | 74.60 | 1408 | 22 / 22 | 0 / 0 |
| 4 | 4 | 16 | 134.31 | 25.76 | 93.99 | 36.82 | 352 | 2 / 2 | 0 / 0 |
| 8 | 4 | 32 | 138.63 | 57.95 | 137.72 | 73.91 | 352 | 6 / 6 | 0 / 0 |
| 16 | 4 | 64 | 115.43 | 118.72 | 133.74 | 116.66 | 352 | 13 / 13 | 0 / 0 |
| 32 | 4 | 128 | 110.55 | 165.92 | 108.74 | 165.72 | 352 | 0 / 22 | 0 / 0 |

<details><summary>SHA-256 by stream group and backend</summary>

```text
B width backend IDs logits
1 1 CPU 9c0da4122de3c71732736df1d85b066f8c900fe5bd1331d9f32186199433276f 945567a0c691e671a4e9c8ccb554c38d1bf6461f9eddbcfd03742ea51ed03e11
8 1 CPU 89a34caa7e80c0c4f465951de8a7e10b245bbb643530a371fe9693de98d9399b 97f7bdff226b967a4769dc758e95c2b8ae8f4e8b39025b688bfff6e16ccc88a6
16 1 CPU 0a90c04f3fea56633f3fce488d82002e263c1b8683cbf30a9ca7812af1baff42 67a1854411c129fafa71e21f09e1fc37040625391dae7d152d0ef98f678b0644
16 1 on 718e81751111692720cd2f4fe0fe0cd858f0f613b61b5ab4e409c855aea35d67 619e3e6419b7521a9a555c217d5bd6911e4095030e70837d15d05e340f6374c6
32 1 CPU 77bc25c5609c36e1127ae8836c796295104e29bf9532698b55f7d09cc2fb2c0d c7934e1ef8f21bd43b6d04b44126f4e1639b1892b7b5daf3e0fd6272490303ad
32 1 on 8d5b04113694f68d7f42480648ef246457e8dcb68e9d5247165c2f4502a12ea8 8badb8ebeb55864dca3d18bbffa0cb9fb00fe12ab0b96cbb4bf8a551c17261d0
4 4 CPU 124c2bbd38b63c968da4456cec6b91e37ee4ce16571f801530a240f87bb54c66 55f953e72b2ba5b5e0e6447f49f5488736654d5d9742dab9387ec9a6b9338d23
4 4 on b689b80c98e59c3dfc8af438fbcc8cdd6bff11c71297fbd4d8a008ab10abd068 eed17bc4b1f3a66629beadd0288234eb6758e7a724310bc8e1c75bfa2a0d9b03
8 4 on b206b642c5e504547bb8436a950e432fac4e0145c8e5d4d85cc307461c921f27 82643da08106e3b781ef4ce2adad6c34dfc487d6734cde5ff12f8e6ea53c465b
16 4 on d371f7f589e09748eac33d6c203e4e6c2bec327021ea8f36127d5d9bd80aaf46 0804caa102817a903bbf120bf6cad8bc22d88af9181c16ceb07a92270f16137d
32 4 on b8e1f640ca5cc7ef9cbcec765ff8223afc3a81fce94e11143d25b417fff30d86 538f60c3361ab5c2a67bd370776f92e3aed21ce7b14aba7b89bb0af5ab45c828
32 4 off ce8f0abfb6e84704d3882710f46759e810f9cb5d19839e1867428db313496d92 2c0b473b1ade558275d6e726ad6f0fae8628ffeddc91e62312449f48047f248a
```

</details>

### MiniCPM5-15B-A2.5B Q4_K_M

Doorbell on, serial 30.33 tok/s, 9441676 KiB peak RSS.

Doorbell off, serial 53.57 tok/s, 9439416 KiB peak RSS.

| B | Width | M | CPU (on) | Trial (on) | CPU (off) | Trial (off) | HMX calls (on) | Streams on / off | Rows on / off |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 51.78 | 56.20 | 59.37 | 60.24 | 0 | 1 / 1 | 8 / 8 |
| 8 | 1 | 8 | 158.98 | 132.68 | 153.61 | 160.06 | 0 | 8 / 8 | 64 / 64 |
| 16 | 1 | 16 | 135.99 | 169.09 | 184.60 | 161.81 | 240 | 6 / 6 | 0 / 0 |
| 32 | 1 | 32 | 231.39 | 219.66 | 230.68 | 183.64 | 240 | 11 / 11 | 0 / 0 |
| 4 | 4 | 16 | 212.62 | 168.91 | 216.73 | 125.24 | 60 | 0 / 0 | 0 / 0 |
| 8 | 4 | 32 | 233.79 | 236.01 | 234.60 | 241.17 | 60 | 3 / 3 | 0 / 0 |
| 16 | 4 | 64 | 213.86 | 221.52 | 282.73 | 293.29 | 60 | 6 / 6 | 0 / 0 |
| 32 | 4 | 128 | 304.86 | 303.54 | 221.93 | 213.86 | 60 | 11 / 11 | 0 / 0 |

<details><summary>SHA-256 by stream group and backend</summary>

```text
B width backend IDs logits
1 1 CPU bb2e332d3534758c1f0a5ade4a3fa56a603d1a1671f6057ca4c59ae91fbcbcf4 114c1b44b8bc94ae0947a81b1f078b702f20d1d5f9446a19f2780546d51e6160
8 1 CPU 495a5eee72775cc52ae86f4a754cd59ca1d2128a5777f89e5b3e81d40d486ec4 daf1ceb002ce1f23d791e1bbdd2ac73f9210e23fca88e7a4808deaa2009a5dd3
16 1 CPU c015bf46d5475a81d203b81699b81e44f759cf99c477cf1f9696f696e0b7e5da 185bc3f09ac36187eb6b67ceb091c765cd74660f017a7e817ac6cc94d0cd3779
16 1 on 2c5ae25061150cad1dc9724b7f4beeb8b0c0ae280bbdffed46b5226aeb82aa40 50a0af5675deeffaf526a83c9b049861e89e7dcae032bb4a370232045c2d9e1d
32 1 CPU 9742504a73a78b8e8833176d08186d0e9ee7587047f9caec0de5c822aba46124 25b50f04fe6f1ed2c4e87a19f3fe23c9d83477fe03e803511ce549bd25145f91
32 1 on 097125b6e23e293e43a2476906ff90b758e7b5bbb08859271288a5f91e09a628 a401ce6688b85b7ab5c2b31a8352fd422f49ab2f24abbc0d5986481c4e9bbc94
4 4 CPU 8f4e5adf8162e29af0c6bd77256f2dd895547205b7bae2b5e54ccd1b6073fcaf 53defe941e15f7f1ddbe8f4506f963e82050a0eea6bb5ad539088e85e92cd3d3
4 4 on edc18aae71f2920ab595569cc637f04428a691bc381b869a221ab7f38dcc92d9 7d5d70dd767be98d137902353badd8afe6f0d21dd6da82ead2bbe9849a551a85
8 4 on 0ec7ef3cf70adf128caac219587be4ac3cfccb85175d475e00efa2fd4241ed4f 09a87c3574892380d52fccb8f043c5ec48ce0ef26d9b4ec128926063de5719c7
16 4 on beee61770908c171d868329f42f799274299aae10e3652ef1a9215eceda52712 b4477aac9eb9430775ec45dbd2a7b92c8a71fe959ede8bc68fa7403212fed839
32 4 on 6044e0c9bcb60e3fc0a1da47611af75506b6ccfcb4830fa3a5128b07c5d86a78 8121d577f252c4c432d13d0b6bea0ac55971cbb2c019df06477bf4e0479f3f4c
```

</details>

## Doorbell and Rust JIT

The standalone doorbell probe on the installed skeleton measured
0.625 / 0.938 / 1.145 µs at p50 / p95 / p99 for 8,192 ring samples.
The session expired after 50.23 ms and the probe recorded zero idle
ticks in two seconds. This is a transport microbenchmark. Verify still
pays for preparing tiles, moving results, CPU work and synchronization.

For the kernel comparison a private Open LLVM `--jit-lab` build passed the
101-symbol T0 audit with zero HVX. The lab dispatch now includes an extra
fixed shape for M=32. M=16 would need padding to that tile size. The
[FP16 lab protocol](MAGIC1-LIVE-RUST-HEXAGON-HMX-JIT.md) compares
identical VTCM inputs, C first, excluding module load and RPC. The table
reports one live run. All 92,160 FP16 outputs matched the static kernel.

| M × N × K | C µs | JIT µs | Load ms | Repetitions |
|---|---:|---:|---:|---:|
| 32 × 256 × 2048 | 3.06559 | 3.06437 | 3.7779 | 512 |
| 64 × 256 × 2048 | 6.12956 | 6.13098 | 1.2538 | 256 |
| 128 × 512 × 2048 | 24.51986 | 24.51986 | 1.1606 | 64 |
| 64 × 32 × 64 | 0.06350 | 0.05419 | 1.1958 | 4096 |

The 32-row difference is about 0.04%. The only sizeable relative gain
is at K=64. Neither result justifies a runtime loader in the production
skeleton. Agreement with C on the DSP does not establish CPU parity.

## MiniCPM5 code generation

I built PR #152 at `17acd905849b1ee77632d78188aa265df5908c72` separately
with `flash-npu-device` and tested only the 15B model with DSpark.
The [X Plus experiment](https://github.com/oxstack/oxe/blob/17acd905849b1ee77632d78188aa265df5908c72/docs/lab-notes/MOONSHOT-SNAPDRAGON-EV-MOE.md)
reported 64.39 → 102.66 tok/s alongside a drop from 27 to 14 engine
calls and a change from 42/62 to 54/57 accepted drafts. The controller
changes proposal budgets using measured time and acceptance. Panel
scheduling groups expert work. That comparison cannot isolate a kernel gain.

Here each server used cores 0–11, context 4096, ubatch 512, device
prefill, draft maximum seven, echo and idle reprefill off, and
`OXE_BATCH_MAX_SEQS=1 OXE_PREWARM=0 OXE_TIMING_DIAG=1`. The two flags
are `OXE_VERIFY_PANELS` and `OXE_EV_DEPTH`. After an eight-token
warm-up on “The capital of France is”, the first measured request used
the same 51-token Fibonacci code prompt as the X Plus experiment,
skipping its prose request. Each process then repeated that code request
twice. All used strict temperature zero, seed 42, ignore EOS, 64 returned
IDs and cache_prompt false. Server timings exclude prefill.

| Fresh process in order | First tok/s | Accepted / drafted | Calls | Repeat tok/s | Repeat calls | VmHWM KiB |
|---|---:|---:|---:|---|---|---:|
| Control | 107.46 | 57/78 | 12 | 257.14, 270.37 | 2, 2 | 10724400 |
| Both | 88.55 | 42/48 | 22 | 233.90, 236.85 | 3, 3 | 10740992 |
| Panels | 103.20 | 56/71 | 12 | 172.48, 267.84 | 2, 2 | 10742512 |
| Depth | 103.95 | 48/61 | 15 | 241.78, 244.60 | 3, 3 | 10750608 |
| Both | 114.06 | 49/53 | 14 | 201.49, 245.54 | 3, 3 | 10742604 |
| Control | 103.90 | 51/70 | 12 | 272.03, 249.20 | 2, 2 | 10761356 |

The combined change went from −17.6% in forward order to +9.8% in reverse
order. Repeat requests reported zero cached prompt tokens but accepted
60–62 of 60–62 drafts with no rejection. They cannot stand in for fresh
requests. No repeatable gain supports importing these flags.

All 18 timed and two audit code requests produced ID SHA-256
`88ef505d60ae757d91b2a6b04966412c918590e3e0b5958315aaec8e583563b6`.
Separate control and combined `OXE_TRIPLE_AUDIT=1` runs both hashed
64 × 130560 little-endian f32 predictions to
`8429956699af5afae029cdc5121c5fb87633167a8d5bfeb4a790dd8c87d200f5`.
Those diagnostics change the head workload and are excluded from timing.
This checks the PR's two policies against each other with device prefill.
Only the packed experiment used a CPU-only serial reference.

## Resource checks

The user service was stopped via systemd for each benchmark group.
The four packed processes and the PR server group each recorded zero
peak swap bytes under `MemorySwapMax=0`. The server processes shut down
with SIGTERM and the logs reported release of the reserved DMA buffers.
After service restoration, HTTP health on port 8090 returned 200.
The resident process used 0 ticks over five seconds at 100 Hz
(0.000% of one core over that interval), VmHWM 31424 KiB and zero
swap. These are idle observations with no request in flight.

System-wide CmaFree in KiB before and after each sweep was
147900 → 666112 and 666120 → 642388 for Nanbeige, then
619496 → 275932 and 300612 → 335220 for MiniCPM5. It was 335276
before the PR group and 2006080 at the restored idle check, versus
2026560 before all builds. Global free CMA fluctuates with other
allocations. These samples cannot certify complete recovery.

## Reproduction

Use a Linux ARM64 release test build, the system FastRPC headers and a
stream-capable v73 installation. Run each target separately with
`MOON_MODEL` set to the corresponding GGUF path. Use the same DSP
library path as the resident service. Build before stopping the service.

```bash
set -eu
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export OXN_ATTENDED=1
export DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"
export ADSP_LIBRARY_PATH="$DSP_LIBRARY_PATH"
bin=$(cargo test --locked --release -p model --features npu-device --lib \
    --no-run --message-format=json | python3 -c '
import json,sys
print(next(o["executable"] for o in map(json.loads,sys.stdin)
           if o.get("executable") and o["target"]["name"]=="model"))')
restore() {
    systemctl --user start oxe.service
    curl -fsS --retry 25 --retry-connrefused --retry-delay 1 \
        -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8090/health
}
trap restore EXIT
systemctl --user stop oxe.service
for mode in on off; do
    OXN_DOORBELL=$mode systemd-run --user --scope -p MemorySwapMax=0 \
        "$bin" wide_device_parity --ignored --nocapture
done
```

The test asserts all CPU controls and dispatch counts. A passing test
means the experiment completed, even when the trial hashes disagree.
