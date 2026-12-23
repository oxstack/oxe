# APEX-1 image decoder experiment

Preview measurements on Snapdragon X Elite with Hexagon v73 and Adreno X1-85.
These results do not qualify a new default. Strict mode keeps the existing
decoder. Both experimental switches default to off.

## Round 2 preview

Snapdragon X Elite, Hexagon v73, Klein Q8, 1024², seed 1729.
All device trials ran attended with `MemorySwapMax=0`. The speed and
text gates remain open. Strict and default routing are unchanged.

The new band command checks both mapped spans and admits at most 32 bands.
It retains one filter and its correction tables in VTCM per batch. When a
second center plane fits, UDMA fetches the next band during the first
output row. The shifted views remain shared. Small frames can complete in
one RPC. Larger frames use several batches without new CMA allocations.
A shortcut omits both halos from the range, pack and DMA. Even an already
completed shortcut descriptor gets a hardware fence before HMX reads.

`OXE_VAE_HMX=hvx` adds the per-band scale products and bias after the input
plane. Pool workers reconstruct signed 24-bit results in VTCM, apply the
affine transform and write FP16 NHWC rows. Only the two-byte results cross
DDR. The second center plane needs 2048-byte alignment even when the
metadata occupies only 1024 bytes. The attended identity-filter probe
checks signed dots, per-channel bias, pixel order and alternating bands.
The host still handles residuals, global FP64 statistics, normalization,
SiLU, packing and phase interleave. Feature maps return to the host between
convolutions. Mid attention remains on CPU.

The DiT path uses FP16 activation and output mappings. The 4608 × 3072
input takes 27 MiB. The 4608 × 27648 output takes 243 MiB. A two-pass
accumulator readout still returns FP16. With `OXE_KLEIN_CERTIFIED=1` and
`OXE_KLEIN_WEIGHT_OUTER=1`, the image QKV and single-block first projections
pack their inputs once. Each 9216-column slab uses at most 81 MiB and
preserves complete heads and MLP pairs. The weight-stationary DSP loop
holds the column block across row blocks when feasible. It repeats
activation preparation for each column block. The single-block second
projection and double-block MLP still use row panels. No measured DDR
counter supports a threefold traffic reduction.

`OXE_KLEIN_ATTN=f16` stages FP16 K and V plus one 1536-query panel in
63 MiB of the free projection mapping and returns attention into activation
zero. The separate projection follows after attention. This avoids
overwriting KV between panels.

### Klein 1024² paired fast quality

Each row compares the candidate with CPU decode of the same latent.
The columns give RGB PSNR and worst patch PSNR in dB. The initial batch
trial preceded DMA overlap. The HVX trial includes overlap and FP16 readout.

| Case | Round 1 | Round 2 batched | Round 2 HVX | Round 2 OCR |
|---|---:|---:|---:|---|
| MARKET 247 | 48.60 / 42.11 | 48.61 / 42.13 | 48.62 / 41.90 | Exact target |
| 38.95 | 52.49 / 48.74 | 52.50 / 48.74 | 52.50 / 48.84 | Both empty, veto |
| Portrait | 49.22 / 42.96 | 49.25 / 42.99 | 49.24 / 42.80 | — |
| Lattice | 45.87 / 40.67 | 45.88 / 40.78 | 45.86 / 40.92 | — |
| Gradient | 50.56 / 45.55 | 50.57 / 45.64 | 50.56 / 45.30 | — |
| OPEN 24 | 48.85 / 46.49 | 48.85 / 46.60 | 48.86 / 46.34 | Different, veto |

Mean image PSNR was 49.27 dB in Round 1, 49.28 dB with batching and
49.27 dB with HVX. Empty transcripts now fail parity.

### Warm storefront timing

Single samples, second request with a prompt hit. Fast uses four steps
and turbo uses three. DiT time sums the step durations. Some builds ran
during the first batch trials. These results do not establish a repeatable
speedup. Each warm route kept all 80 W8A8 linears resident in 23 slots.

| Mode and VAE | DiT s | VAE s | Total s | DiT bind ms |
|---|---:|---:|---:|---:|
| Fast Round 1 | 24.881 | 3.659 | 28.574 | 0.271 |
| Fast batched | 25.574 | 3.207 | 28.815 | 0.281 |
| Fast HVX | 24.942 | 3.318 | 28.295 | 0.272 |
| Turbo Round 1 | 18.829 | 3.551 | 22.414 | — |
| Turbo batched | 18.707 | 3.539 | 22.281 | 0.288 |
| Turbo HVX | 18.691 | 3.296 | 22.021 | 0.288 |

Warm fast RPC wait fell from 188.7 ms to 10.7 ms with batching.
The 33 convolutions used 566.5 ms of device time in that run.

### DiT trials

These fast storefront comparisons use the Round 2 batched image as
reference. They test changes to the generated latent as well as decode.
The paired VAE check alone cannot detect DiT drift.

| Trial | DiT s | RGB / worst patch dB | Target line |
|---|---:|---:|---|
| Certified only | 22.384 | 21.29 / 9.60 | Exact |
| Certified with weight-outer scheduling | 38.292 | 21.29 / 9.60 | Exact |
| FP16 HMX attention | 26.355 | 18.21 / 5.76 | Exact |

Certified packing alone and certified packing with weight-outer scheduling
produced byte-identical PNGs. Scheduling increased step time. The large
image difference was already present with certified packing alone.
All three DiT trials failed the numerical gate. The fast HVX warm image
matched its paired candidate byte for byte. The HVX path spent 826.0 ms
on device, 545.3 ms on host unpack and 20.2 ms on RPC wait.

## Round 1 folded HMX routing

The full decoder sends 26 equal-channel convolutions, two channel
reductions, two pointwise shortcuts and three folded upsampling convolutions
to the same session. The six Klein fast cases use the same seeds and CPU
comparators as above. The runs span the in-place shortcut and fused NEON
range reduction revisions. The PSNR thresholds remained unchanged.

| Case | RGB / worst patch dB | OCR |
|---|---:|---|
| MARKET 247 | 48.60 / 42.11 | Exact target |
| 38.95 | 52.49 / 48.74 | Both empty |
| Portrait | 49.22 / 42.96 | — |
| Lattice | 45.87 / 40.67 | — |
| Gradient | 50.56 / 45.55 | — |
| OPEN 24 | 48.85 / 46.49 | Different |

Mean per-image PSNR was 49.27 dB. The lattice fell below the additional
47 dB goal. The price pair produced two empty transcripts. Round 2 vetoes this case.
For OPEN 24 the two OCR failures differed. The exact trimmed transcripts
are in reference and candidate order.

```json
["o —\n\nG\n\n LIOPEN4\n\n| —_———", "e\n\n\\.{[EN.‘\n\n@ OPEN4 |\n\n\\\n\n& F"]
```

The full route therefore stays opt-in.

A first folded storefront run took 3.735 s for the VAE. After fusing
the range measurement into NEON normalization and reusing the shortcut
input for readout, the repeat took 3.659 s. Both PNGs were identical.
Shortcut wall time fell from 693.3 to 391.2 ms. The repeated request kept
all 80 HMX projections in the same 23 slots with a 0.271 ms DiT bind.

Against the 26-convolution residual route, the folded upsampling stages
improved from 541.7 to 387.6 ms. Channel transitions and shortcuts rose
from 912.3 to 1021.2 ms including host work, despite using only 116.9 ms
of DSP time. The full route and residual route landed within 13 ms of
each other on these individual samples. This does not establish a
reproducible advantage for the full route. Neither reached 2.1 s.

### Warm requests with folded phases

| Model and VAE | TE miss s | Hit ms | DiT s | VAE s | Total s | dB / patch | OCR |
|---|---:|---:|---:|---:|---:|---:|---|
| Klein 1024² fast CPU | 2.531 | 0.56 | 25.309 | 4.335 | 29.678 | reference | — |
| Klein 1024² fast HMX | 2.810 | 0.58 | 24.881 | 3.659 | 28.574 | 48.60 / 42.11 | Exact target |
| Klein 1024² turbo CPU | 2.709 | 0.71 | 21.486 | 5.752 | 27.272 | reference | — |
| Klein 1024² turbo HMX | 2.811 | 0.57 | 18.829 | 3.551 | 22.414 | 50.13 / 43.37 | Different |
| Ideogram 512² turbo CPU | 50.266 | 0.24 | 68.163 + 17.740 | 0.898 | 95.740 | reference | — |
| Ideogram 512² turbo HMX | 6.983 | 0.19 | 12.842 + 17.696 | 1.106 | 38.015 | 53.28 / 51.37 | Different |

Times are single samples. The first request supplies the miss and the
second supplies all other timings. Klein DiT sums forward steps. Ideogram
shows packing plus HMX only. Residency and build load varied between
runs, particularly for Ideogram. A change in total time cannot be
attributed to decoder placement alone.

### VAE wall time and DSP time in milliseconds

| Operations | Klein fast | Klein turbo | Ideogram turbo |
|---|---:|---:|---:|
| Equal 3 × 3 | 1956.9 / 381.6 | 1936.8 / 382.7 | 694.3 / 103.5 |
| Halving 3 × 3 | 630.0 / 89.7 | 575.7 / 89.8 | 138.4 / 21.1 |
| Halving 1 × 1 | 391.2 / 27.2 | 370.3 / 27.6 | 81.3 / 6.7 |
| Folded upsampling | 384.5 / 86.9 | 373.0 / 87.0 | 142.9 / 24.7 |
| Whole VAE | 3658.5 / 585.4 | 3550.6 / 587.1 | 1105.6 / 156.0 |

### Exclusive intervals in milliseconds

The DSP row covers all 33 convolutions. Upsampling includes its own
host processing and RPC overhead. Other host rows cover residual and
transition layers. Range scans on unnormalized shortcuts are charged
to the normalization bucket. The output projection includes layout
conversion.

| Stage | Klein fast | Klein turbo | Ideogram turbo |
|---|---:|---:|---:|
| DSP | 585.4 | 587.1 | 156.0 |
| Pack | 516.6 | 490.2 | 182.8 |
| RPC wait | 188.7 | 156.7 | 65.2 |
| Unpack | 687.1 | 673.4 | 231.9 |
| GroupNorm, SiLU and range | 1083.9 | 1059.1 | 300.4 |
| Filter preparation | 0.0 | 0.0 | 0.0 |
| Upsampling host | 300.8 | 288.7 | 118.9 |
| Mid attention | 218.6 | 218.7 | 25.2 |
| Final normalization | 25.5 | 25.0 | 7.3 |
| Output projection | 33.9 | 33.6 | 8.6 |
| Other | 18.1 | 18.0 | 9.2 |

Ideogram used two sessions during the initial request and four on the
warm candidate, compared with one on the warm baseline. The reduction in
pack time came with a different residency budget. The CPU label denotes
VAE placement only. The DiT used HMX in all rows.

## Isolated convolution

The up3 fixture uses a 1024 × 1024 grid, 128 input and output channels, a
3 × 3 all-ones filter, all-ones input, zero bias and zero padding.

| Implementation | Device ms | Wall ms |
|---|---:|---:|
| Vulkan packed half | 700.193 | 753.768 |
| Vulkan 8 × 8 shared tile | 419.393 | 470.287 |
| HMX INT8, VTCM fixture | 25.94–26.11 | — |
| HMX INT8, packed DDR input and two output bytes | 34.47–34.63 | — |

Vulkan timestamps exclude host transfers. The driver did not expose the
8 × 8 × 8 FP16 to FP32 cooperative matrix path. The HMX timer includes DDR
DMA in the last row and excludes host packing and verification. The host
checked all 134,217,728 fixture outputs exactly. Real weights require a
wider signed readout. The synthetic result alone cannot predict VAE time.

A separate 512² one-step Klein replay kept all 80 projections in 23 weight
slots across the VTCM probe and a prompt change. The replay image matched.
The unique prompt took 2.682 s on CPU and the DiT bind took about 0.28 ms.

## Live path

Set `OXE_VAE_HMX=1` for packed fast or turbo requests. The decoder borrows
two activation planes and one output plane from the existing DiT session.
Set `OXE_VAE_HMX=resnet` to keep CPU upsampling and channel transitions.
The decoder checks the skeleton ABI and RAM headroom. GroupNorm uses whole-frame
statistics. NEON workers measure the range during affine and SiLU, then
quantize shared-scale bands with
two halo rows. HVX shifts horizontal taps in VTCM. HMX accumulates all taps
before three byte reads. CPU workers reconstruct signed results and
add bias and the residual. The second convolution reuses its input allocation
and retains the normalized halo before overwriting pixels. Cached filter
bytes count toward the decoder cache budget. The full route also handles 512 to 256 and
256 to 128 channel changes on HMX. The 1 × 1 shortcuts write into the
consumed prefix of their input buffer. Folded upsampling uses four 2 × 2
filters on the source grid. Each source band is packed once and returned
as four phases. The decoder interleaves those phases while applying bias
and scale. Attention and the input and output projections remain on CPU.

## Reproduction

Use the local toolchain, local model manifests and a matching skeleton.
Set the usual local FastRPC library and DSP search paths. Run attended
with swap disabled and sufficient free RAM. Use normal process teardown.

```sh
bash npu/oxn/dsp/build-open-llvm.sh --out "$DSP_OUT"
python3 npu/oxn/dsp/open_abi/test_audit.py
cargo build --offline --locked --release -p image-flow --features npu-device --example amdahl_typography_veto
export OXN_ATTENDED=1 OXE_IMAGE_PROFILE=1 OXE_KLEIN_FULL_HMX=1 OXE_KLEIN_REQUIRE_HMX=1
export OXE_VAE_HMX=1
bench=target/release/examples/amdahl_typography_veto
systemd-run --user --scope -p MemorySwapMax=0 "$bench" warm "$MODELS" flux2-klein 1024 0 fast "$OUT/market.png" 2>"$OUT/warm.log"
python3 -I tools/lab/vae_profile.py <"$OUT/warm.log"
systemd-run --user --scope -p MemorySwapMax=0 "$bench" pair "$MODELS" flux2-klein 1024 1 fast "$OUT/price.png"
```

The warm command runs two requests in one process. Pair mode decodes a
single latent twice and rejects zero dispatches. Its total includes both
decoders. Use indices 0 through 5 for the five strata plus the second sign.
The gate command takes two PNG paths, the index and the mode. It emits the
two OCR transcripts and separates exact target-line recognition from
transcript equality. Two empty results or a missing OCR engine fail a text case.

## Earlier quality trials

The following are decoded RGB PSNR and worst non-overlapping 64 × 64 patch
PSNR in dB for Klein fast at 1024². Seeds start at 1729 and increment by
prompt index. The comparator is the packed CPU VAE in the same mode.
The storefront comes from separate deterministic requests. Other cases
use paired latents. The two columns include the residual-only and expanded
HMX paths, measured during development across buffer-reuse revisions.

| Case | 26 convolutions | 29 convolutions |
|---|---:|---:|
| MARKET 247 | 49.65 / 43.30 | 48.98 / 42.33 |
| 38.95 | 53.38 / 49.80 | 52.93 / 49.10 |
| Portrait | 50.58 / 43.79 | 49.78 / 43.27 |
| Lattice | 47.47 / 41.66 | 46.46 / 40.63 |
| Gradient | 51.71 / 47.45 | 51.13 / 46.30 |
| OPEN 24 | 50.05 / 47.84 | 49.33 / 46.86 |

Both routes cleared 45 / 40 on each image. The storefront had an exact
`MARKET 247` line on both sides. The expanded price-label pair returned
two empty strings, which fail the current recognition gate. The expanded OPEN 24 pair produced different transcripts.
Here are the exact trimmed sparse-text outputs for that pair, encoded as
JSON strings in reference and candidate order.

```json
["o —\n\nG\n\n LIOPEN4\n\n| —_———", "| ——\n\nSN\n\n~/OPEN4 |\n\n| _—"]
```

A separate mixed-projection trial (`OXE_IMAGE_MIXED=1`) left boundary
and output projections on K128 while using K512 FWHT64 for interior QKV
and gate/up projections. Klein storefront fast scored 23.34 / 11.81 and
turbo with certification scored 22.74 / 11.81 against the respective
existing routes. Both fail. The experiment has no automatic per-layer
OCR rollback. Keep it off for normal requests.

## Warm decoder profile

An initial 26-convolution run took 4248.8 ms with 371.3 ms of DSP time.
The finer timers were added after in-place buffer reuse, so they cannot
reconstruct the original run. The repeat below measures the same prompt
and mode. All values are milliseconds. The dedicated DSP row includes
device-side DMA. RPC wait is elapsed synchronous call time less DSP time
and includes staging the first filter copy. The upsampling row excludes
its DSP time and includes its host packing, RPC overhead and unpacking.
The host pack, unpack and normalization rows cover residual blocks alone.

| Exclusive interval | 26 with in-place reuse | 29 with cached filters before direct NEON upsample packing |
|---|---:|---:|
| DSP | 371.1 | 531.4 |
| Activation packing | 267.0 | 235.4 |
| RPC wait | 97.7 | 98.2 |
| Host unpack and residual | 478.6 | 467.9 |
| GroupNorm, SiLU and range scan | 611.8 | 534.9 |
| Filter preparation | 96.2 | 0.0 |
| Upsampling host work | 448.4 | 586.9 |
| Mid attention | 221.9 | 240.6 |
| Output norm and convolution | 55.7 | 60.6 |
| Other, including channel transitions | 983.6 | 984.2 |
| Total | 3631.9 | 3740.0 |

The three HMX upsampling stages together used 161.1 ms on the DSP and
748.0 ms end to end in this trial. Folded CPU upsampling took 448.4 ms.
An intermediate implementation duplicated quantized pixels during NEON packing
and reused one bounded residual or shortcut allocation between blocks.

The residual-only price and sign replays reproduced the original PNGs
byte for byte. Their reference and candidate transcripts were as follows.

```json
{"price":["",""],"sign":["o —\n\nG\n\n LIOPEN4\n\n| —_———","| ——\n\nSN\n\nOPEN4 |\n\nE\n\n| —_—"]}
```

## Checks and limitations

The open LLVM skeleton build checked 246 T0 symbols and reported zero
HVX instructions. All five audit tests passed. Formatting, six-package
Clippy including the device feature, the all-target tests, oxn linear
tests and the environment documentation check passed. The combined test
runs reported 328 passed and 25 ignored. The tree scan reported zero
findings. Device code stays behind the existing device feature and the
new NEON routines have scalar alternatives. macOS was reviewed at source
level only. No live strict-mode equivalence suite was run.

A live 384 MiB DDR probe received SIGTERM after the first result, drained
the in-flight command and closed its session. A fresh six-run probe then
verified all outputs again. System-wide free CMA was 1,610,964 KiB before
the test and 1,614,524 KiB after both closes. Per-buffer DMA accounting
was unavailable, so this does not certify the absence of every DMA leak.

Klein prompt misses still use CPU conditioning. This driver lacked the
required cooperative matrix path. Ideogram still pays for packing and
copying. No new zero-copy weight import or HMX bias synchronization change
is included. A complete turbo and Ideogram typography matrix remains open.

## Earlier placement trials

These are individual runs with different system load. The first request
measures the encoder miss. The remaining stages and total use the second
request with a prompt hit. All columns are seconds except the hit column.
Klein uses the sum of step times for DiT. Ideogram reports pack/copy plus
HMX time separately since a full DiT interval was unavailable. Timings
include normal request processing and PNG encoding. The CPU label refers
to VAE placement only. All rows used HMX DiT.

| Model and VAE | TE miss s | Hit ms | DiT s | VAE s | Warm total s |
|---|---:|---:|---:|---:|---:|
| Klein 1024² fast CPU | 2.531 | 0.56 | 25.309 | 4.335 | 29.678 |
| Klein 1024² fast HMX residual | 2.852 | 0.64 | 27.124 | 3.646 | 30.817 |
| Klein 1024² fast HMX including upsampling, earlier build | 2.846 | 0.60 | 26.015 | 3.740 | 29.790 |
| Klein 1024² turbo CPU | 2.709 | 0.71 | 21.486 | 5.752 | 27.272 |
| Klein 1024² turbo HMX residual, earlier build | 2.845 | 0.54 | 19.044 | 3.426 | 22.504 |
| Klein 1024² turbo HMX expanded upsampling | 2.960 | 0.60 | 19.716 | 3.931 | 23.681 |
| Ideogram 512² turbo CPU | 50.266 | 0.24 | 68.163 + 17.740 | 0.898 | 95.740 |
| Ideogram 512² turbo HMX residual | 49.035 | 0.22 | 13.975 + 17.689 | 1.043 | 39.031 |

Klein fast retained 80/80 W8A8 projections, 3,738,009,600 bytes and 23
weight slots on both forwards. The warm DiT bind took 0.293 ms. The residual-only
fast output was byte-identical to the earlier 26-convolution candidate.
The higher total tracks a longer DiT interval. The turbo CPU baseline
overlapped other build work. Ideogram used one session on the baseline
and four on the warm candidate, with different memory headroom. The large
change in pack time cannot be attributed to VAE acceleration. Ideogram
storefront scored 54.49 / 52.39 with different OCR transcripts. The earlier
Klein turbo residual storefront scored 51.25 / 44.39 and failed OCR.

### Warm breakdown before folding in milliseconds

| Exclusive interval | Fast residual | Turbo expanded upsampling |
|---|---:|---:|
| device | 370.9 | 531.8 |
| host pack | 269.6 | 315.9 |
| rpc wait | 100.8 | 114.8 |
| host unpack | 427.7 | 453.5 |
| groupnorm silu | 631.1 | 668.1 |
| weight pack | 0.0 | 0.0 |
| upsample | 541.7 | 484.5 |
| mid attn | 272.8 | 330.5 |
| norm out | 29.7 | 19.9 |
| conv out | 71.5 | 33.6 |
| transition conv | 658.6 | 687.2 |
| transition shortcut | 253.7 | 269.3 |
| other | 18.1 | 22.1 |

The output convolution timer includes the final layout conversion.
