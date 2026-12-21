# oxq2h

Experimental lossy codec for one bias-free routed expert at a time. It has no
engine dependencies and leaves strict inference unchanged.

Supply neuron-major FP32 slices to `Weights` with K contiguous values per
neuron. Use `gate: None` for squared ReLU. SwiGLU computes SiLU(gate) × up.
Use `pack` with a checkpoint fingerprint and load the returned bytes through
`Expert::open` with the independently expected fingerprint. The caller owns
the expert directory and should bind the checkpoint, layer and expert identity
in each fingerprint. Keep the bytes alive during inference. Pass one through
eight contiguous K-element tokens to `forward`. Each dimension is limited to
2²⁰ and each matrix to 2²⁸ weights.

On ARM64 with dot product instructions and assembly enabled, `forward` and
`forward_with` quantize each rotated VQ activation block to signed bytes
using its absolute maximum divided by 127. Gate and up share the input panel.
The SDOT kernel shares each codebook lookup across up to eight tokens.
Q4 rows, other encodings and CPUs without dot product retain FP32 activations.
Use `forward_fp32` for the original ordered CPU reference on every platform.

## Encoding

A path with any all-zero weight vector is removed, including negative zeros.
The squared ReLU score multiplies up and down energies. SwiGLU multiplies down
energy by the sum or product of gate and up energies. Energy is squared L2
norm. Sorting all projections together eliminates the need for a permutation
at inference. Titan32 assigns the top 14% of live neurons to Q4_HAD and
Titan48 assigns 36%, rounded to the nearest neuron. The rest use the selected 1.5-bit encoding.

The legacy `pack` and `pack_with` methods zero-pad each row to 16, flip signs on mask 0x96b5 and apply
the orthonormal Walsh-Hadamard transform to each block. The same transform
runs on activations. The prompt-free encoder uses an identity error metric.
For LDLQ, supply 16×16 input second moments in this rotated basis through
`pack_with`. Down blocks follow the supplied group indices. The encoder adds
1% of mean diagonal plus 1e-8 to the diagonal and factors H = LLᵀ. It minimizes
the squared norm of the row error times L by backward conditional rounding
or four-coordinate code search, then fits one FP32 scale per row using
(wHqᵀ)/(qHqᵀ). Factors are shared across rows and discarded after packing.

## OXQ2H2 record

All multibyte fields are little-endian. The 56-byte header contains the six
ASCII magic bytes, a gate flag, a profile byte (0 for Titan32, 1 for Titan48),
four u32 counts (K, original N, live N, Q4 N) and a 32-byte fingerprint.
Q4 precedes SyAv. Skip empty groups. Each group contains optional gate, up,
then down. Gate and up each have group-size rows of width K. Down has K
rows of group width. Each row starts with its FP32 scale.

* Q4 stores 16 offset-binary nibbles per block, low nibble first, bias 8.
* SyAv stores four 6-bit indices per block, least significant first. Multiply
  each index by 0x8754c449 modulo 2³² to obtain r. Set y = r & 0x87878787.
  Interpret y + (y << 4) + r modulo 2³² as four signed bytes in memory order
  on little-endian hosts. The assembly uses one multiply followed by three
  integer ALU instructions per index. It uses no lookup table.

A final IEEE CRC32 covers everything preceding it. This detects corruption
and provides no authentication. The portable implementation also runs when
built with `OXE_ASM_KERNELS=off`.

## Rotated records

For the best overall SQNR in the synthetic comparison, use
`weights.pack_coded(profile, Rank::Product, fingerprint, Coding::Vq, |_, _, _, _| None)`.
Use `Coding::Trellis` for the table-free alternative. Both keep the legacy
record dimensions, checksum, rate split and Q4 nibble layout. Separate magic
bytes distinguish the transforms and low-rate codes. The original methods
still produce OXQ2H2. All three formats load through `Expert::open`.

* OXQ2HV uses OXVQ4-6. Each six-bit index selects one of 64 signed byte
  quads trained by Lloyd iteration on Gaussian vectors. The fixed 256-byte
  table is shared across all experts.
* OXQ2HT uses a QTIP-style reverse beam of 12 paths. Each step appends six
  bits to a ten-bit suffix state. Decode four SyAv inputs in parallel by
  extracting 16-bit windows at offsets 0, 6, 12 and 18 in a zero-extended
  24-bit word. State resets every 16 weights. Beam search is approximate.

Each new encoder balances the down norm against the product of gate and
up norms (squared up norm for ReLU²). It divides the down column by the
square root of their ratio and folds the compensating gain into the up
scale, using its square root for ReLU². This keeps the unquantized function
unchanged. No gain metadata is stored.

Weights and activations share `rotate`. It pads to 16, combines pseudorandom
block signs with the 0x7888 lane mask, then applies an orthonormal FWHT over
the full padded width for powers of two. Other widths split into descending
power-of-two chunks. Q4 tests eight signed scale seeds. Every row gets an
FP32 least-squares fit. For block-16 LDLQ, return second moments in this
rotated basis from the callback. For down, first reorder hidden activations
using the supplied IDs and multiply by the supplied gains.

## Resident Metal on macOS

Create a `metal::Metal` once and reuse it for packing, uploads and inference.
`load` accepts all three formats, including CPU records packed with a prior.
`load_batch` takes up to 256 experts with the same coding, K, live count,
rate split and gate flag. Both groups must be present. K must be divisible
by 32 and K and live count must each be at most 4096. The limits are
128 MiB of input records and 256 MiB of resident buffers per batch.

```rust
let mut gpu = oxq2h::metal::Metal::new()?;
let record = gpu.pack_coded(&weights, profile, rank, fingerprint, oxq2h::Coding::Vq)?;
let expert = oxq2h::Expert::open(&record, fingerprint)?;
let resident = gpu.load(&expert)?;
let output = gpu.forward(&resident, &input)?;
```

Inputs are M contiguous K-element tokens shared by every resident expert.
Both methods return expert-major, then token-major output for M = 1 through 8.

* `forward` runs the transforms, projections and activation on Metal. Parallel
  reductions and GPU math can change the last bits. Widths 3, 5, 6 and 7
  use the next larger kernel and discard extra lanes per expert.
* `forward_exact` preserves the four ARM64 FMA chains, horizontal reduction
  order and separate down scales on Metal. For SwiGLU it synchronizes to
  evaluate SiLU × up with host `expf` and processes up to four tokens at
  once to stay within the same scratch allocation. The tests compare FP32
  output bits against `Expert::forward_fp32` on finite synthetic fixtures.

`Metal::pack` still produces legacy records. `Metal::pack_coded` supports
identity metrics and original dimensions up to 4096. VQ uses the CPU for
ranking, gain balancing and the eight signed Q4 trials. Metal rotates the
low-rate rows, computes their ordered RMS, searches all 64 centroids and
fits scales in codec order. The constant table comes from the same Rust
bytes as the CPU decoder. For Trellis beam search or a covariance prior,
use `Weights::pack_coded` and upload the result.

Run `cargo test --release --locked -p oxq2h --lib metal::full_experts -- --nocapture`
on Apple Silicon. The test checks both profiles and activations, compares
supported packers byte for byte and reports single-expert wall times separately
from streamed payload GB/s. Throughput counts each packed payload once per
expert and excludes header, CRC and resident padding.

## Synthetic measurements

Run `cargo test --locked --release -p oxq2h --test quality full_shapes -- --nocapture`.
Each shape uses one deterministic synthetic expert with independent weights
and lognormal neuron gains. SQNR compares the full output with FP32 over
eight flat tokens and eight correlated tokens. Each pair below gives flat /
correlated dB. Rates include scales, padding, header and checksum. SwiGLU
uses product ranking. Both ranks coincide for ReLU².

The identity runs use weights alone. The prior runs supply the generator's
population covariance for gate and up, with correlation 0.64 inside each
16-coordinate block. They use no evaluation samples. Down uses identity.
Each packed record is evaluated on both inputs, including the mismatched
flat case. The scalar four-bit baselines use their usual unweighted encoders.

| Encoder | SwiGLU 2048×512 bpw | SwiGLU dB | ReLU² 4096×768 bpw | ReLU² dB |
|---|---:|---:|---:|---:|
| Q4_0 | 4.500 | 14.70 / 15.34 | 4.500 | 15.15 / 16.15 |
| MXFP4 | 4.250 | 13.75 / 13.05 | 4.250 | 14.29 / 14.71 |
| Titan32 legacy | 1.932 | 7.11 / 6.25 | 1.919 | 6.57 / 7.32 |
| Titan32 VQ identity | 1.932 | 9.41 / 7.68 | 1.919 | 9.70 / 10.37 |
| Titan32 VQ prior | 1.932 | 8.86 / 9.36 | 1.919 | 9.11 / 12.02 |
| Titan32 trellis identity | 1.932 | 8.82 / 7.40 | 1.919 | 9.01 / 10.00 |
| Titan32 trellis prior | 1.932 | 8.65 / 9.25 | 1.919 | 8.76 / 11.64 |
| Titan48 legacy | 2.479 | 10.46 / 9.35 | 2.479 | 10.40 / 10.78 |
| Titan48 VQ identity | 2.479 | 12.91 / 11.13 | 2.479 | 13.49 / 14.54 |
| Titan48 VQ prior | 2.479 | 12.68 / 13.00 | 2.479 | 13.00 / 16.37 |
| Titan48 trellis identity | 2.479 | 12.55 / 10.87 | 2.479 | 13.51 / 14.25 |
| Titan48 trellis prior | 2.479 | 12.13 / 12.89 | 2.479 | 13.00 / 16.15 |

Legacy SyAv already searched 64 four-dimensional candidates and polished
the scale. It used independent six-bit seeds with a fixed 16-point rotation
and identity metrics in this benchmark. The new runs change several factors
together. Only Titan48 VQ with the prior exceeded Q4_0, by 0.22 dB on
correlated ReLU². The prior reduces flat-input SQNR. Checkpoint quality,
end-to-end memory use and native Arm throughput remain unmeasured.
