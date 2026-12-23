# Hexagon v73 VTCM experiments

The decoder experiment remains off by default. The measured build missed
the VAE latency target and regressed on Turbo. The RMS batch is an explicit
backend API. No language model or strict decoding policy selects it.

## VAE storage and execution

Set `OXE_VAE_HMX=graph` with the matching skeleton. INFO word 7 advertises
the graph layouts. The earlier `fused` format still uses FP16 coefficients.
VAE dispatch uses the existing checked band RPC, separate from the language
model batch executor.

* Band 6 (Up2xPhase) uses the four folded convolution filters. Each horizontal
  phase writes alternate pixels in the same FP16 VTCM row. DMA transfers the
  row only after both phases finish. When a second output slot fits alongside
  the prefetched input plane, DMA writes one row while the DSP fills the other.
  No expanded nearest-neighbor input is materialized.
* Bands 7 and 8 (NormStats and ResAct) carry FP32 gain and folded bias, in
  even and odd channel order for HVX. The host uses one rounded multiply-add
  for the bias. ResAct reads the skip into the output slot and adds it during
  readout. A separate pool job reduces the live row into FP32 channel sums
  and sums of squares before DMA. At K = 128 four workers can split the two
  groups' sums and squares while preserving the pixel accumulation order.
* GroupNorm depends on the full frame. The host merges row moments in FP64.
  The two convolutions share one growable FP16 workspace capped at 256 MiB
  per decode. Adjacent equal-width blocks keep the residual in the first
  half of each original FP32 row. Only the final block expands it. No
  compact row is exposed to a CPU convolution. Cancellation is checked at
  each submission boundary, with at most 32 bands per submission.

For a same-width band let P be width times channels and K be channels.
The three input planes occupy 30P bytes. The two shifted planes temporarily
hold the original half input until packing completes. The filter takes
9K² bytes plus a bias table rounded up to 2048 bytes. The HMX readout
takes 3P bytes. Each of two output slots takes 2P + 8K bytes rounded up
to 2048, followed by 16K + 128 bytes of aligned metadata. For folded
upsampling the three planes, readout and interleaved output take 25P
bytes total, plus 16K² filter bytes, aligned bias tables and metadata.
The driver checks the 8 MiB limit before enabling a second slot or
prefetching another plane. The Rust wire test enumerates all supported
widths at K = 128, 256 and 512.

## Physical image measurements

Snapdragon X Elite, 12 cores, 32 GiB, Hexagon v73. Q8 Klein 4B at
1024 × 1024, MARKET 247, seed 1729, four Fast or three Turbo steps.
Base is e13ca913 with fused VAE. Graph uses the same DiT settings.
Full HMX and required HMX were enabled, selective DiT disabled,
MemorySwapMax=0. Each column is a single process. Cold is the first
request and warm repeats it with all three cache hits. The OS page
cache was uncontrolled. Measurements include normal host scheduling
variation. These samples do not establish a sustained speedup.

Milliseconds from the warm request unless marked cold. Total includes
PNG encoding. Decoder stages use `tools/lab/vae_profile.py`. Device time
includes upsample compute. The upsample remainder includes its own host
packing, RPC and unpacking, excluded from the other host rows.

| Metric | Fast base | Fast graph | Turbo base | Turbo graph |
|---|---:|---:|---:|---:|
| Total | 30152.555 | 29033.985 | 22689.824 | 23796.515 |
| Cold decode | 3706.343 | 3858.219 | 4081.483 | 4173.817 |
| DiT rebind | 0.320 | 0.279 | 0.293 | 0.291 |
| Warm decode | 3579.045 | 3525.373 | 3737.195 | 4454.249 |
| Device | 1326.678 | 1508.665 | 1326.054 | 1508.851 |
| Host pack | 363.149 | 379.899 | 411.864 | 443.929 |
| RPC wait | 23.708 | 34.721 | 26.281 | 35.921 |
| Host unpack | 674.956 | 544.715 | 683.408 | 794.342 |
| Host GroupNorm and SiLU | 486.571 | 429.103 | 524.866 | 517.347 |
| Upsample remainder | 348.270 | 305.727 | 390.389 | 565.384 |
| Mid attention | 252.214 | 219.069 | 241.212 | 322.594 |
| Output norm | 23.232 | 23.536 | 25.249 | 26.347 |
| Output convolution | 36.419 | 34.602 | 39.578 | 40.491 |
| Other | 45.723 | 47.083 | 70.009 | 200.773 |

All warm requests used 80 W8A8 linears, zero CPU linears, 3,738,009,600
weight bytes and 23 slots. Each decoder issued 33 convolutions. The graph
spent about 182 ms more on device in both modes. The host savings varied.
The Fast decoder saved 54 ms while Turbo took 717 ms longer.

## Private RMSNorm batch

`NpuCtx::run_rms_w8a8` submits a private pair. The producer reads tiled
FP16 X and contiguous FP32 gamma with epsilon 1e-6. T is a multiple of 64
through 512, K a power of two from 64 through 8192. The shared tail
reserves the largest edge in the list, at most 2 MiB, aligned to 2048
bytes. The producer loads gamma below the tail. The W8A8 consumer reuses
that space for dynamic INT8 quantization and GEMM. Both calls drain DMA
before the next producer can reuse the edge. The normalized tensor never
overwrites X.

The attended `rms_quant_live` probe first appends a host FP16 reference
after gamma and sets producer argument 8 to one. Once gamma is dead the
DSP reuses the head for this reference and compares every half word. The
timed submissions omit this transfer. The emulator exercises the same
contract in `rms_quant_edge`. Both compare the consumer output with
standalone W8A8. Matching the host reduction order matters because an
FP16 rounding difference can change a quantization boundary.

## Reproduction

Use an offline Linux aarch64 build with the local FastRPC include directory,
Open LLVM toolchain and installed Klein manifest. Point the DSP loader at
the new skeleton. The live probes require an attended device and exclusive
access to the session. Use the same environment and command sequence for
each warm comparison, changing the decoder mode and the matched skeleton.
The graph runs below use the original DiT projection policy.

```sh
bash npu/oxn/dsp/build-open-llvm.sh --out "$DSP_OUT"
python3 npu/oxn/dsp/open_abi/test_audit.py
cc -std=c11 -O2 -fsanitize=undefined -I npu/oxn/common crates/oxn/lab/graph_layout.c -o "$DSP_OUT/check-layout"
"$DSP_OUT/check-layout"
cargo build --offline --locked --release -p image-flow --features npu-device --example amdahl_typography_veto
export OXN_ATTENDED=1 OXE_IMAGE_PROFILE=1 OXE_KLEIN_FULL_HMX=1 OXE_KLEIN_REQUIRE_HMX=1
export OXE_VAE_HMX=graph
bench=target/release/examples/amdahl_typography_veto
for mode in fast turbo; do
  systemd-run --user --scope -p MemorySwapMax=0 "$bench" warm "$MODELS" flux2-klein 1024 0 "$mode" "$OUT/$mode.png" 2>"$OUT/$mode.log"
  python3 -I tools/lab/vae_profile.py <"$OUT/$mode.log"
done
for i in 0 1 2 3 4 5; do
  systemd-run --user --scope -p MemorySwapMax=0 "$bench" pair "$MODELS" flux2-klein 1024 "$i" fast "$OUT/pair-$i.png"
done
cargo test --offline --locked -p oxn --lib rms_quant_edge
cargo test --offline --locked -p oxn --features device --lib rms_quant_live -- --ignored --nocapture
cargo test --offline --locked -p oxn --features device --lib vae_readout -- --ignored
OXN_DOORBELL=on cargo test --offline --locked -p oxn --features device --lib ring_term -- --ignored
```

## Paired Klein quality

Each Fast case compares the same latent decoded with direct CPU FP32 and
the graph. Seeds run from 1729 through 1734 in table order. Metrics use
RGB and the minimum across aligned 64 × 64 patches. Pair timings include
both decoders and are excluded from the warm table.

| Case | RGB dB | Worst patch dB | Typography veto |
|---|---:|---:|---|
| MARKET 247 | 48.80 | 42.43 | Both recognized the line |
| 38.95 | 52.73 | 48.97 | Veto, both transcripts empty |
| Portrait | 49.41 | 42.62 | No text target |
| Lattice | 46.09 | 41.26 | No text target |
| Gradient | 50.80 | 45.87 | No text target |
| OPEN 24 | 49.02 | 46.82 | Veto, both incorrect |
| Mean / minimum | 49.47 | 41.26 | Two vetoes |

The mean clears 48 dB and the patch floor clears 41 dB. Lattice remains
below 48 dB individually. Its score was 46.06 dB before chaining the
compact residuals. Preserving the affine coefficients in FP32 alone did
not resolve the lattice error. The text vetoes also occurred on the CPU
reference. No OCR improvement is claimed.

## Verification of the original graph build

The linked Open LLVM skeleton passed the control-flow audit with 249 T0
symbols and zero HVX instructions. All five audit fixtures passed. The
C layout check covered 2,688 legal graph shapes and rejected invalid
layouts, short spans and incompatible consumers. The live identity-filter
probe passed for both legacy and graph layouts, including channel moments
and the largest output row.

| T × K × O | Scalar host RMSNorm, pack and W8A8 | Private batch | Change |
|---|---:|---:|---:|
| 64 × 512 × 256 | 288 µs | 215 µs | 25.3% lower |

These are medians of 11 synchronous submissions after a validation pass,
with deterministic synthetic FP16 tiles, FP32 gain and K-block 256.
The baseline includes scalar normalization, packing and writing the
normalized input to the mapping. The batch starts with unnormalized
tiles in the mapping. The host and emulator checks passed. The live
FP16 intermediate matched all 32,768 reference words exactly, the mapped
input remained intact and the W8A8 output passed the one-ULP check.
No end-to-end LLM speedup or default path change is claimed.

The image measurements preceded the ping-pong, worker scheduling, capability
and operand changes.
The RMS, VAE identity and shutdown probes used the linked build from before
the audit fixes. Workspace formatting, Clippy with warnings denied, device-feature
Clippy, environment documentation and tree scans passed. The three package
suites passed 336 tests with 14 ignored. The Apple Silicon dependency tree
kept the device feature disabled. Only Linux was built and run.

The attended ring SIGTERM test passed. A separate image server completed
one Fast 1024 × 1024 request with 12 ResAct calls and all 80 HMX linears.
SIGTERM with the cache live produced exit status 0 after 77.1 ms.
DMA-BUF descriptors accounted for 0 bytes before the request, 4,454,408,192
bytes resident and 0 bytes at shutdown. No matching buffers survived in
accessible process descriptors. Kernel-wide debug accounting was unavailable.
