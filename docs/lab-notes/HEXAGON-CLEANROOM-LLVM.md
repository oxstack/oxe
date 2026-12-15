# Hexagon v73 with upstream LLVM

On the X Plus mini PC (AArch64 Linux, 2026-12-13), the user-local Clang 23.1.5
installation listed Hexagon in `clang --print-targets`. The following probe
built the MoE sigmoid, the dense two-pass output unpack and the W4A8
weight unpack, including FP16 scale conversion and bias stores,
using only the repository and Clang's LLVM resource headers. Run from the
repository root with a Bash shell. On this host, add
`$HOME/Work/ox-mobile-tools/llvm/usr/bin` to `PATH` and its sibling
`lib` directory to `LD_LIBRARY_PATH` for the native LLVM tools.

```bash
d=$(mktemp -d)
cat >"$d/probe.c" <<'C'
#include <hexagon_types.h>
#include <stdint.h>
#define hvx_vmem(p) (*(HVX_Vector *)(p))
static inline HVX_Vector hvx_vec_splat_f32(float x) {
    union {float f; int i;} bits = {x};
    return Q6_V_vsplat_R(bits.i);
}
C
sed -n '/^static .*void moe_w4a8_unpack_col_hvx(/,/^}/p' \
    npu/oxn/dsp/oxn_moe_w4a8_hvx.h | sed '1s/static //' >>"$d/probe.c"
sed -n '/^static inline .* oxn_moe_sigmoid_hf_pair(/,/^}/p' \
    npu/oxn/dsp/oxn_moe_hvx.h | sed '1s/static inline //' >>"$d/probe.c"
sed -n '/^static inline void hvx_w8a8_unpack_2pass_4rows(/,/^}/p' \
    npu/oxn/dsp/oxn_hmx_w8a8.c | sed '1s/static inline //' >>"$d/probe.c"
clang --target=hexagon -mv73 -mhvx -mhvx-length=128B -O2 -ffreestanding \
    -nostdinc -isystem "$(clang -print-resource-dir)/include" \
    -MD -c "$d/probe.c" -o "$d/probe.o"
cat "$d/probe.d"
readelf -h "$d/probe.o"
llvm-objdump -d --mcpu=hexagonv73 --mattr=+hvxv73 "$d/probe.o"
```

The object reported DSP6 and ELF flags `0x73`. Disassembly showed HVX
`vand`, `vlsr` and `vsub`. All five header dependencies came from Clang's
resource directory. The probe exports the functions to force code generation
and supplies the two small helpers normally provided by the DSP include tree.
This checks compilation only.

Compiling `oxn_moe_hvx.h` directly with the same target and
`-Inpu/oxn/dsp/ggml -x c` stopped at missing `math.h` in `hvx-base.h`.
The include chain through `hex-utils.h` also requires QuRT.
For `oxn_hmx_w8a8.c`, Clang rejected the build's `-mhmx` flag as an
unknown argument. The complete skeleton still uses the external SDK via
`npu/oxn/dsp/build.sh`. No SDK headers, libraries or stubs are needed for
the isolated probe.
