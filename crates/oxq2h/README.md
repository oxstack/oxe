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

## Encoding

A path with any all-zero weight vector is removed, including negative zeros.
The squared ReLU score multiplies up and down energies. SwiGLU multiplies down
energy by the sum or product of gate and up energies. Energy is squared L2
norm. Sorting all projections together eliminates the need for a permutation
at inference. Titan32 assigns the top 14% of live neurons to Q4_HAD and
Titan48 assigns 36%, rounded to the nearest neuron. The rest use SyAv.

Both encodings zero-pad each row to 16, flip signs on mask 0x96b5 and apply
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

## Synthetic measurements

Run `cargo test --locked --release -p oxq2h --test quality full_shapes -- --ignored --nocapture`.
One deterministic expert per shape uses independent weights with lognormal
neuron gains. Eight flat tokens use independent coordinates. Eight correlated
tokens share a random component within each 16-coordinate block (population
correlation 0.64). SQNR compares full outputs with FP32. Rates include header,
scales, padding and checksum, with no dead neurons. Throughput is single-thread
x86-64 release execution over three warm batches, excluding packing. The scalar
four-bit baselines process tokens individually. Titan shares loads across eight
tokens. Each pair shows flat then correlated.

| Expert | Codec | bpw | SQNR dB | Expert tokens/s |
|---|---|---:|---:|---:|
| SwiGLU 2048×512 | Q4_0 | 4.500 | 14.70 / 15.34 | 229 / 229 |
| | MXFP4 | 4.250 | 13.75 / 13.05 | 279 / 284 |
| | Titan32 sum | 1.932 | 6.75 / 5.10 | 132 / 144 |
| | Titan32 product | 1.932 | 7.11 / 6.25 | 141 / 136 |
| | Titan48 sum | 2.479 | 9.36 / 9.13 | 121 / 146 |
| | Titan48 product | 2.479 | 10.46 / 9.35 | 149 / 148 |
| ReLU² 4096×768 | Q4_0 | 4.500 | 15.15 / 16.15 | 103 / 110 |
| | MXFP4 | 4.250 | 14.29 / 14.71 | 166 / 165 |
| | Titan32 | 1.919 | 6.57 / 7.32 | 74 / 73 |
| | Titan48 | 2.479 | 10.40 / 10.78 | 74 / 71 |

Product won both SwiGLU comparisons at each rate. Both profiles trailed the
four-bit baselines in SQNR and scalar throughput. These runs used identity
metrics. The separate weighted-fit test uses an artificial covariance with
0.95 off-diagonals. Checkpoint quality, end-to-end memory use and native
Arm throughput remain unmeasured.
