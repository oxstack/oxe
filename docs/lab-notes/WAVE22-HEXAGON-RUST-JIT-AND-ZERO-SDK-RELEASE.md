# Wave 22 — generating v73 microkernels from Rust

An ARM64 host can generate a position-independent FP16 matrix leaf with
`oxn::hex_jit::kernel_image(m, n, k)`. It returns a SONAME and ELF bytes.
The emitter uses safe Rust and the standard library. No assembler, linker,
Python interpreter or SDK is needed to generate the image.

## Inspect a leaf

From the workspace root, build the example and write the image outside the
checkout. The example refuses to overwrite a file.

```sh
cargo build --locked -p oxn --example hex_jit
exe=$PWD/target/debug/examples/hex_jit
out=$(mktemp -d)
(
    cd "$out"
    so=$("$exe" 64 96 2560)
    readelf -hlSdW --dyn-syms "$so"
    llvm-objdump -d --mcpu=hexagonv73 --mattr=+hvxv73,+hvx-length128b,+hmx "$so"
)
```

The output exports `oxn_fp16_64x96x2560`. Its DSP signature is
`void (uint16_t *out, const uint16_t *act, const uint16_t *wt, const uint16_t *scales)`.
A future DSP caller must own HMX and supply aligned, nonoverlapping VTCM
buffers, with the same FP16 tile packing and bias/scale setup as
`oxn_hmx_dot_block`. The leaf has no argument checks. M, N and K describe
one resident block. The host rejects zero, partial tiles, dimensions over
16384, and blocks for which `2*(M*K + N*K + M*N)` exceeds 8 MiB minus a
4 KiB reservation. That ceiling bounds code generation. The caller must
still check actual available VTCM and buffer sizes.

## Packet schedule

Each output tile covers 32 rows and 32 columns. A and W both store K tiles
contiguously, indexed by row tile and column tile respectively. Output
tiles are row-major. Each 32×32 tile occupies 2048 bytes.

| Registers | Role |
| --- | --- |
| r0–r3 | Output cursor, activation row base, weight base and scales |
| r4, r5 | Full 65536-byte advance and inclusive range 65535 |
| r6, r11 | Final partial range and byte advance |
| r7 | Zero for the fused store |
| r8, r9 | Current activation and weight addresses |
| r10 | Activation row stride of `64 * K` bytes |

The host unrolls the row, column and reduction loops. Every reduction
packet has two scalar address updates followed by deep activation and weight
loads. Packet reads use the previous register values. The last reduction
rewinds r8 to the row base while r9 advances to the next weight panel.
K=2048 uses two full packets per tile. K=2560 adds a third with a
32768-byte advance and range 32767. Each tile has a separate accumulator
clear, fused store and output advance. There are no loop branches, calls,
stack adjustments or spills. Cycle timing remains unmeasured.

The lower-level `packet` API also handles scalar adds, next-packet loop0,
128-byte HVX load/store, word add, widening halfword multiply, halfword
shuffle, and integer and FP16 matrix forms. It accepts a conservative
subset of packet combinations. A matrix pair is indivisible. Parse bits
15–14 are 01 for continuation, 11 for termination and **10** on the first
word for endloop0. LLVM MC encodes the two-word loop test as
`b0019001 7f00c000`. The 00 duplex encoding is excluded.
`verify_t0` checks emitted words against a scalar/HMX allowlist, rejects
unknown and HVX words and checks packet boundaries and matrix pairing.
It does not analyze arbitrary DSP binaries or prove memory safety.

## Image and release boundary

[The open LLVM build](ZERO-SDK-OPEN-LLVM-HEXAGON.md) supplies the layout
and instruction references. The Rust writer follows
[v73.ld](../../npu/oxn/dsp/open_abi/v73.ld) with ELF32 little-endian
ET_DYN, machine 164 and flags 0x73. RX starts at zero. RW starts on the
next 4 KiB boundary and holds PT_DYNAMIC. Both load addresses equal file
offsets. A SysV hash indexes the one global function. The dynamic table
names libc.so, libgcc.so and the image. The last section has type
`0xd3574956` and contains SWIV, the little-endian CRC32 of the two load
segments in order, and eight zero bytes. The page gap is excluded.

The release DSP is the independently compiled open LLVM FastRPC skeleton.
These experimental leaves have no FastRPC entry point. They are neither
installed nor dispatched by the server. No live loader, logit equivalence
or speed result is claimed for them. The existing skeleton's live results
apply only to the images recorded in the open LLVM report.

## Reproduce the checks

Run `cargo test --locked -p oxn --lib hex_jit`. With Python 3 present the
tests recompute SWIV using [htp-swiv.py](../../npu/oxn/dsp/ggml/htp-swiv.py).
With Hexagon-capable llvm-objdump and llvm-mc on PATH they disassemble
the Rust image and independently assemble the instruction fixture. HMX
checks run when MC advertises that feature. The raw integer and legacy
store fixtures come from [hmx_open.h](../../npu/oxn/dsp/open_abi/hmx_open.h)
and the nonzero-register test in build-open-llvm.sh. An independent scalar
interpreter checks the matrix address stream and every store across six
shapes. It does not simulate matrix arithmetic.

On Linux AArch64, LLVM 23.1.5 covered scalar and HVX forms. An upstream
Debian LLVM 24 snapshot (3891ae607876) also matched the four-slot FP16
packet. For 64×96×2560, readelf reported a 428-byte function. Disassembly
showed 18 activation/weight pairs and six clears. All six unknown words
were `a6e0e704`, the expected legacy fused after.hf store with r0 and r7.
The separate cvt.hf and store-cvt operations have distinct encodings.
