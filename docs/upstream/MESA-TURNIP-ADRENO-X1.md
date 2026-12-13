# Exact signed INT8 on Adreno X1 and a shared DMA-BUF probe

On Snapdragon X Linux, run the integer checks below before timing either X Plus
(X1-45) or X Elite (X1-85). The patch is an experiment. There is no measured
X1 speedup or verified CDSP data transfer in this change.

## What Turnip reports and what ir3 emits

The [pinned device table](https://github.com/mirror/mesa/blob/e24dc5bd1e7fe6101bdc866fb16a15a8fcae1aae/src/freedreno/common/freedreno_devices.py#L999-L1081)
puts both GPUs in A7xx gen2. [Turnip](https://github.com/mirror/mesa/blob/e24dc5bd1e7fe6101bdc866fb16a15a8fcae1aae/src/freedreno/vulkan/tu_device.cc#L1052-L1057)
uses `has_dp2acc` for packed unsigned and mixed acceleration and reports
packed signed acceleration as false. Check the feature and the individual
properties on the actual driver.

```sh
vulkaninfo | grep -E 'deviceName|driverName|shaderIntegerDotProduct|integerDotProduct(AccumulatingSaturating)?4x8BitPacked'
```

The distinction matters for ISA inspection. The A7xx base has both
`has_dp2acc` and `has_dp4acc`. The compliant signed DP4ACC flag appears in
gen3. [ir3 instruction selection](https://github.com/mirror/mesa/blob/e24dc5bd1e7fe6101bdc866fb16a15a8fcae1aae/src/freedreno/ir3/ir3_compiler_nir.c#L1121-L1136)
prefers mixed DP4ACC on X1. The DP2ACC path uses a low pair then a high pair
with the first result as accumulator. The property alone cannot prove which
instruction ran.

For each signed byte `a`, unsigned `a XOR 0x80` equals `a + 128`. For a
packed word and signed weights the identity is

```text
dot_s8(a,w) = dot_u8_s8(a XOR 0x80808080,w) - 128 * sum_s8(w)
```

GLSL accepts unsigned first. SPIR-V OpSUDot and NIR sudot take signed
first. A four-byte mixed dot has magnitude at most 130,560. A 32-byte
block plus its initial correction stays within 1,568,768 in magnitude.
Zero-pad before XOR. Combine wrapping accumulators modulo 2^32. For
saturation, correct the full dot before clamping the result with its
accumulator. With `acc=INT_MAX, a=0, w=1`, saturating the biased add first
would lose 128. Keep each correction inside its own quantization scale.

## OXE coverage and checks

At OXE base `81cad6f` the attention implementation lives in
[model](../../crates/model/src/vk_attn.rs) and [qwen4exp](../../crates/qwen4exp/src/vk_qsa.rs).
Both gate on Vulkan 1.3, shaderIntegerDotProduct and packed mixed acceleration
(ordinary or accumulating saturating). Both already use OpSUDotAccSat,
biasing K and reusing query corrections by symmetry. The model Q14 quantizer
stores the two corrections. Dense QSA computes them in shader and sparse QSA
also uses an FP32 correction. The integer identity makes no claim of exact
floating-point attention. The [W8 GEMM](../../crates/qwen4exp/csrc/vk_gemm_w8.comp)
has FP16 activations and FP16 FMA. Converting those activations to bytes
would change inference. No production OpSDot was present to replace.

[GPU microbenchmark](../../tools/gpu-micro/gemm.comp) modes 2 and 3 now
pack one correction per weight row outside timed dispatches. This removes
the per-token correction dots. They specialize to mixed when packed signed
acceleration is false and mixed is true. Otherwise they use signed dots.
Rebuild the benchmark and shaders together because the weight layout changed.
The check mode forces both variants and compares every result with the same
scalar CPU reference, including partial rows, partial token groups and wrap.

On Arch or Omarchy use a C++17 compiler, Vulkan headers and loader, glslang
with GL_EXT_integer_dot_product, SPIRV-Tools, Python 3 and vulkan-tools.
Run from the OXE root.

```sh
set -e
python3 -I tools/upstream/test_signed_dot.py
out=$(mktemp -d)
for mode in 0 1 2 3 4 5; do
    glslangValidator -V --target-env vulkan1.3 -DMODE="$mode" \
        tools/gpu-micro/gemm.comp -o "$out/gemm-$mode.spv"
    spirv-val --target-env vulkan1.3 "$out/gemm-$mode.spv"
done
c++ -std=c++17 -O2 tools/gpu-micro/gemm_bench.cpp -lvulkan -o "$out/bench"
"$out/bench" "$out" --check
"$out/bench" "$out"
```

The Python test checks all 65,536 byte pairs, block and tail arithmetic,
and validates and inspects the shipped SPIR-V. The full benchmark samples
outputs and excludes packing time. Measure packing separately for transient
weights. Compare identical shapes, inputs, clocks and thermal conditions.

## Apply and validate the Mesa change

Use a separate Mesa checkout with Meson, Ninja, Bison, Flex, libdrm,
Python Mako, PyYAML, packaging, PLY and the build dependencies reported by
Meson. From the OXE root, with `MESA_SRC` pointing at a clean checkout
containing the pinned commit, run

```sh
patch=$PWD/patches/upstream/mesa-turnip-ir3-signed-dot.patch
cd "$MESA_SRC"
git switch -c ir3-signed-dot e24dc5bd1e7fe6101bdc866fb16a15a8fcae1aae
git apply --check "$patch"
git am "$patch"
meson setup build-x1 -Dgallium-drivers=[] -Dvulkan-drivers=freedreno \
    -Dfreedreno-kmds=msm -Dplatforms=[] -Degl=disabled -Dglx=disabled \
    -Dllvm=disabled -Dbuildtype=debugoptimized -Db_ndebug=false
meson test -C build-x1 -j 4 --print-errorlogs ir3_sdot_test ir3_delay_test ir3_disasm
MESA_LOG_LEVEL=info IR3_SHADER_DEBUG=cs,internal,disasm build-x1/src/freedreno/ir3/ir3_sdot_test 2>"$out/ir3-offline.log"
ninja -C build-x1 -j 4 src/freedreno/vulkan/libvulkan_freedreno.so \
    "src/freedreno/vulkan/freedreno_devenv_icd.$(uname -m).json"
export VK_DRIVER_FILES="$PWD/build-x1/src/freedreno/vulkan/freedreno_devenv_icd.$(uname -m).json"
vulkaninfo --summary
MESA_LOG_LEVEL=info IR3_SHADER_DEBUG=cs,disasm,nocache "$out/bench" "$out" --check 2>"$out/ir3.log"
grep -Ei 'dp[24]acc|spill|sudot' "$out/ir3.log"
```

The new pass runs before generic algebraic expansion where mixed is
supported and native signed is absent. It prefers a foldable constant,
then an operand defined in the loop preheader, then a scalar reused in the
same block. The last search examines at most eight uses. CSE shares identical
corrections. Isolated dynamic dots and saturating opcodes keep their prior
lowering. Vulkan feature reporting stays unchanged.

### Offline code generation

The ir3 test also compiles a compute shader with three dynamic 32-bit
loads, two signed dots sharing one input, and one two-component store.
It requires three mixed dots including one shared correction. The following
counts come from the pinned Mesa debugoptimized build on x86-64. The
control build disabled only the call to `ir3_nir_lower_sdot` in
`ir3_optimize_loop`. Keep that call enabled for the regression test.

| Target | Mixed instructions emitted | Non-NOP instructions, control → patched | Full registers, control → patched |
|---|---|---:|---:|
| X1-45 | 3 DP4ACC | 38 → 15 | 5 → 3 |
| X1-85 | 3 DP4ACC | 38 → 15 | 5 → 3 |
| A623 | 3 low and 3 high DP2ACC | 38 → 18 | 5 → 3 |

The patched shader uses one constant vector for the XOR mask. The
instruction counts cover this tiny shader only. They do not measure
throughput, runtime occupancy or end-to-end inference.

### Live validation

Inspect the forced signed four-token case for shared corrections. The
explicit mixed case checks the application path independently. Run the
installed Vulkan CTS from its data directory, using its case list to locate
the integer dot groups, for example

```sh
./deqp-vk --deqp-runmode=txt-caselist
grep -Ei 'integer_dot_product|integer_dot|dot_product.*(i8|u8|packed)' dEQP-VK-cases.txt
./deqp-vk --deqp-case='dEQP-VK.*integer_dot_product*'
```

Require a nonempty run with signed, mixed, unsigned, packed and saturating
coverage. Compare failures and skips with the unpatched driver. Check
shader-db registers, spills and occupancy, then wall time with debug flags
off. Run strict prefill parity on the same model and device before proposing
a deployment. Unset VK_DRIVER_FILES to return to the installed ICD.

## One allocation shared with FastRPC

The [probe](../../tools/upstream/test_dmabuf_fastrpc_turnip.c) uses
Linux UAPI headers (including misc/fastrpc.h), Vulkan and the companion
script's small GLSL shader. The script compiles in a temporary directory.
Use an account with access to the render node, the selected nonsecure heap
and /dev/fastrpc-cdsp. Stop other CDSP workloads cleanly first.

```sh
tools/upstream/test_dmabuf_fastrpc_turnip.sh
tools/upstream/test_dmabuf_fastrpc_turnip.sh --export
tools/upstream/test_dmabuf_fastrpc_turnip.sh --gpu-only --export
tools/upstream/test_dmabuf_fastrpc_turnip.sh --gpu-only --roundtrip
```

Default mode requires Turnip and imports a 256 KiB linear allocation from
/dev/dma_heap/system. Supply `--heap PATH` for another compatible heap.
`--export` obtains the FD from a dedicated Vulkan allocation instead.
`--roundtrip` exports an FD, destroys the source buffer and frees its
Vulkan memory object, then imports a duplicate into a fresh identical
buffer. This exercises FD lifetime and the import path even when the heap
is inaccessible. A Vulkan-origin FD uses the original memory type. The
heap path queries the FD's compatible memory types.
`--gpu-only` permits another Vulkan driver and skips FastRPC. Exit 77
indicates a missing prerequisite or rejected mapping. Exit 1 indicates
a runtime or verification failure. A normal full pass requires both
FastRPC map and unmap. Some firmware disallows INIT_ATTACH or static
mapping. Report that restriction and retain the existing copy path.

The original FD stays open. Vulkan consumes a duplicate on successful
import. The probe checks external storage-buffer capabilities and memory
types, binds at offset zero and maps the same FD once with FASTRPC_MAP_STATIC.
Each of eight CPU producer rounds uses DMA_BUF_IOCTL_SYNC begin/end.
A foreign queue-family acquire precedes the compute dispatch. Each GPU
invocation hashes 255 words and inverts them in place, storing its checksum
in the tile's last word. Release to the foreign owner and wait for a fence
before CPU readback. All 256 tiles are checked each round. SIGTERM and
SIGINT request orderly cleanup. Allow the active submission to drain.

A pass establishes shared-FD mapping and CPU/GPU visibility with no
application staging allocation. Linux FastRPC MEM_MAP provides no DSP
checksum operation. The probe leaves CDSP idle. To validate DSP execution
separately, use a trusted resident DSP test service with its own cache
maintenance and completion protocol. Alternate DSP-written patterns and
GPU transformations, verify each tile on the other processor and repeat
after remapping. Serialize ownership and wait for each producer before
transferring it. A Vulkan fence alone cannot order arbitrary DSP work.

For a physical zero-copy claim, correlate the DMA-BUF inode and attachments
with kernel DMA/IOMMU and SWIOTLB bounce tracing on the target. Check
both directions and compare against an explicit-copy control. Record
driver, firmware, heap, observed transfers, synchronization cost and wall
time. Missing trace coverage leaves bounce behavior unknown. Device IOVAs
can differ. Never pass physical addresses between devices. See the
[Linux DMA-BUF contract](https://docs.kernel.org/driver-api/dma-buf.html)
and [FastRPC driver](https://github.com/torvalds/linux/blob/e1a93c1918306748a44cba93fdb3acc0cbfc2c68/drivers/misc/fastrpc.c#L2322-L2394).
