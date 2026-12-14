# Building the Wave 20 v73 skeleton with upstream LLVM

The build host needs Linux, Bash, Git, CMake, Ninja, a native C++ toolchain,
Python 3 and GNU readelf. The DSP build uses no host libc headers, target
sysroot, Qualcomm SDK, x86 emulator or prebuilt skeleton. Running the result
still requires CDSP firmware, the matching unsigned shell and FastRPC.
The target is v73 only.

## Reproduce the toolchain

The tested revision is [llvm-project a5871cf](https://github.com/llvm/llvm-project/tree/a5871cf9003edf4c738f8741a61ac33e64717f0a).
Use fresh directories outside the repository. The single link job caps peak
memory. Adjust compile parallelism for the host.

```bash
set -eu
src=$(mktemp -d)
build=$(mktemp -d "$HOME/llvm-build.XXXXXXXX")
prefix=$HOME/.local/opt/oxe-open-llvm-hexagon
git init -q "$src"
git -C "$src" fetch --depth=1 https://github.com/llvm/llvm-project.git \
  a5871cf9003edf4c738f8741a61ac33e64717f0a
git -C "$src" checkout --detach FETCH_HEAD
cmake -G Ninja -S "$src/llvm" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DLLVM_TARGETS_TO_BUILD=Hexagon \
  '-DLLVM_ENABLE_PROJECTS=clang;lld' -DLLVM_PARALLEL_LINK_JOBS=1 \
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DCLANG_ENABLE_STATIC_ANALYZER=OFF -DCLANG_ENABLE_ARCMT=OFF \
  -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_LIBXML2=OFF
ninja -C "$build" -j7 install-clang install-clang-resource-headers \
  install-lld install-llvm-mc install-llvm-objdump install-llvm-ar
bash tools/upstream/validate_llvm_hmx.sh "$prefix/bin"
rm -rf -- "$src" "$build"
```

## Build without touching the installed DSP

```bash
tools/setup-hexagon-npu.sh --open-llvm --llvm-bin "$prefix/bin" \
  --build-only --out /tmp/oxn-open-dsp
# Equivalent standalone invocation
npu/oxn/dsp/build-open-llvm.sh --llvm-bin "$prefix/bin" --out /tmp/oxn-open-dsp
```

Omit `--build-only` on the setup command to install. Pass
`--dest "$HOME/.local/lib/oxe/dsp"` for a per-user skeleton when the system
shell is already present. The open mode rejects SDK, EULA, download, sysroot
and prebuilt flags. No SDK lookup is required.

## ABI boundary

The nine oxn translation units (entry, gemm, hmx_w8a8, dmatest, k1, native,
moe_ffn, hc_chain and attn) and ggml/dma-queue.c use their original include
names. A temporary include directory redirects those names to MIT declarations
in [open_abi](../../npu/oxn/dsp/open_abi/). Clang uses `-ffreestanding
-nostdinc` with its own resource headers.

| Includes | Provider |
| --- | --- |
| AEEStdErr.h, HAP_farf.h, HAP_mem.h, HAP_perf.h | runtime.h, with release logging off and inline cycle and timer reads |
| HAP_power.h, HAP_compute_res.h | resources.h, power request layout and compute_resource_* imports |
| qurt.h, qurt_hvx.h, qurt_memory.h | threads.h, thread attributes, opaque locks and signals, HVX ownership |
| assert.h, math.h, stdio.h, stdlib.h, string.h | runtime.h, release assertions, compiler builtins and libc declarations |
| stdatomic.h, stdbool.h, stddef.h, stdint.h, hexagon_types.h, hexagon_protos.h, hvx_hexagon_protos.h | upstream Clang resources |

The [FastRPC error namespace](https://github.com/qualcomm/fastrpc/blob/cee3789f0dad7238908acf3c6fded7d17a71ba6a/inc/AEEStdErr.h)
and [remote handle contract](https://github.com/qualcomm/fastrpc/blob/cee3789f0dad7238908acf3c6fded7d17a71ba6a/inc/remote.h)
are public. oxn_entry.c already implements the ILP32 argument union and scalar
dispatch. It needs neither remote.h nor AEEStdDef.h. The firmware call ABI
was checked at the public API call sites of the locally installed oxn image,
including argument positions, field offsets and import names. No SDK files
are inputs. The resource initializer tries the optional v2 call with 160
bytes and version 0x300, then falls back to the original initializer.
The worker stack size and shutdown protocol remain in oxn_hvx_pool.h.

The linker generates two empty temporary DSOs to request libc.so and libgcc.so
from the firmware. They contain no function implementations and are deleted
after linking. The final ELF must export oxn_skel_handle_invoke and pass
SONAME, dependencies, v73, DYN and SWIV checks after ggml/htp-swiv.py runs.

## HMX and T0 verification

Clang emits assembly so that register allocation, packet scheduling and loop
selection happen before lowering. LLVM MC assembles the result directly.
The pinned [FP16 instruction tests](https://github.com/llvm/llvm-project/blob/a5871cf9003edf4c738f8741a61ac33e64717f0a/llvm/test/MC/Hexagon/HexagonTestWriter/v73_hmx.s)
cover mxclracc.hf, activation.hf (plain and deep), weight.hf and bias from
mxmem2. The legacy fused after.hf store differs from a store of cvt.
For that store and the integer forms, hmx_open.h expresses the
[public v73 instruction fields](https://www.mail-archive.com/qemu-devel%40nongnu.org/msg1240635.html)
as LLVM MC macros. No emulator is used. Rs occupies bits 20–16 and Rt
bits 12–8. The following words show register zero in both fields.

| Form | Word |
| --- | --- |
| mxclracc | a6e0c011 |
| activation.ub deep paired with weight.b | 920040e0 9200e0e0 |
| after:retain.ub / after.ub | a6e0c00e / a6e0c006 |
| after.uh from acc:2x1 | a6e0e00b |
| after.hf from acc | a6e0e004 |

LLVM prints unknown for unsupported forms. audit.py checks the raw words
from llvm-objdump, including pair order and adjacency, and rejects unexpected
nonzero undecoded instructions or vector registers in matched T0 functions.
The check is scoped to named drivers. Workers and code that owns an HVX lock
are allowed to use HVX. Recheck a saved image with

```bash
so=/tmp/oxn-open-dsp/liboxn_skel_v73.so
readelf -h -d -SW --dyn-syms "$so"
"$prefix/bin/llvm-objdump" -d --mcpu=hexagonv73 \
  --mattr=+hvxv73,+hvx-length128b,+hmx "$so" | python3 -I npu/oxn/dsp/open_abi/audit.py
```

## Loader and linked-image results

The native host compiler was Clang 23.1.5. All five installed tools are
AArch64 ELF executables. Clang 24.0.0git lists only Hexagon. The upstream
offline harness passed, including the disabled-feature checks. After deleting the LLVM
source and build directories, the standalone script and the setup helper
produced identical 293,688-byte skeletons with SHA-256
`638712e2f18eb24feb678d2f15c8018351d9298a53e97f3839d300ea6ae39480`.

The default lld layout passed static checks but the firmware refused to
open it with `RX VA 0xFFF00000 outside ELF segment`. The working
[v73 linker script](../../npu/oxn/dsp/open_abi/v73.ld) emits two PT_LOAD
segments (RX at 0, RW at 0x45000 for this build) and PT_DYNAMIC. Both
load addresses equal their file offsets and start on 4 KiB boundaries.
No firmware changes or skeleton replacement were needed.

The [import allowlist](../../npu/oxn/dsp/open_abi/imports.txt) lists all
56 undefined dynamic names from the installed oxn reference. The open link
imports 46 of them. The ten absent names are fabs and nine `__hexagon_` helpers
(adddf3, divdf3, divdi3, divsf3, divsi3, muldf3, sqrt, sqrtf and umoddi3). Unexpected imports fail the build.

Linked disassembly covered 95 distinct T0 names with zero HVX hits. The raw
word check found seven integer clears, 13 matched multiply pairs, seven
retaining and six final byte stores, one halfword store and two FP16 fused
stores. The fixture also checks nonzero register numbers before compiling
the production sources.

The first loadable build left constant-size copies out of line under
`-ffreestanding`. It had 217 memcpy calls across the image and 19 vector
stack accesses in the preparation worker. Mapping memcpy
and memset to compiler builtins reduced the image-wide call count to 11
and the preparation worker to zero vector stack accesses. The linked audit
rejects a regression to memcpy calls there. The compiler also inlined
power_release. The 95-name audit covers pool coordination, descriptor and
transfer helpers and argument checks as well as the main drivers.
Both early builds matched the audited prediction hashes.

## Live comparison

Snapdragon X Plus X1P42100, 8 cores, 32 GiB, Linux AArch64, Hexagon v73.
The host ran the installed v0.6.0 server on loopback in a user scope with
MemorySwapMax=0. Each process had a fresh context (8192), one sequence,
no checkpoints, idle reprefill or prewarm, device prefill, strict NPU
initialization, triple silicon off, Wave 16 passes off and speculative
depth seven. OXN_ATTENDED=1 and FASTRPC_LIB=/usr/lib/libcdsprpc.so were
set for this attended run. The service was stopped for each group and
restarted afterwards. DSP_LIBRARY_PATH was
`/tmp/oxn-open-dsp;/usr/share/qcom/hexagon/v73` for the candidate.
An inotify OPEN watch confirmed use of the requested file per process.

The [Wave 20 protocol](X-PLUS-WAVE20-DSP-PINGPONG.md) uses the Rust source
from commit `8cf2acba5f9366f22724c109133a1eb272471d75`. Tokenize with
specials, truncate to the indicated length and request nine strict greedy
tokens with EOS ignored and prompt caching disabled. MiniCPM5 ran 2129
then 4064 in the same process. Microbatch was 4096 except Qwen4 at 2048.
Audit SHA-256 covers all nine little-endian f32 prediction rows. Separate
timing runs disable OXE_TRIPLE_AUDIT. Compare IDs as nine little-endian
u32 values. Hash equality tests these predictions only.

* Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M used W8 and OXN_W8A8=auto
  in separate processes. W8 uses the local installed skeleton as its
  reference (SHA-256 `d260ad9b53043d0c0d41c4bd3bd2d608ca6f6860463b608b6505c5ae13c5c99a`).
* MiniCPM5-15B-A2.5B Q4_K_M with DSpark used dense W8 and OXN_W4A8_MOE=1.
* Qwen4-35B-A3B UD-Q4_K_S with DFlash2 BF16 used W8.
* The other four reference rows come from the selected group in
  [Wave 20 measurements](X-PLUS-WAVE20-DSP-PINGPONG.json).

### Final image on live CDSP

The 638712e image passed five full-logit SHA-256 comparisons, the five
corresponding token checks with hashing disabled and five release chat
response checks. Each audited row comparison covers nine predictions from
one prompt. This demonstrates zero ULP difference for those rows. The chat
comparison covers assistant text. It cannot measure ULPs.

The table gives whole-prompt prefill in tokens/s. Diagnostic and chat
protocols differ as described below. The release column gives historical
v0.6.0 chat throughput. All values are single runs. The Qwen4 diagnostic
timing process had at least 247 of 256 experts per layer resident.
The chat process had at least 248. Relative to published chat results,
prefill ranged from 0.87% lower to 8.77% higher. The comparison cannot
establish a throughput guarantee.

| Model | Diagnostic input | Diagnostic prefill | Chat input | Release | Open chat | Change | Open chat decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nanbeige W8 | 2414 | 447.03 | 2414 | 354.49 | 354.63 | +0.04% | 21.52 |
| Nanbeige W8A8 | 2414 | 346.63 | 2414 | 338.48 | 344.34 | +1.73% | 24.66 |
| MiniCPM5 | 2129 | 746.39 | 2129 | 562.81 | 612.19 | +8.77% | 43.19 |
| MiniCPM5 | 4064 | 508.59 | 4061 | 506.43 | 502.05 | -0.87% | 45.65 |
| Qwen4 W8 | 5548 | 216.77 | 5548 | 200.60 | 200.50 | -0.05% | 19.72 |

The [raw results](ZERO-SDK-OPEN-LLVM-HEXAGON.json) include all final
digests, timings and shutdown records in `diagnostics`, `v060_chat` and
`W8_cold`. Diagnostic and cold END rows give process tag, exit code,
CmaFree before and after, then allocator availability before and after
in KiB. Chat START and END rows give CmaFree and allocator availability
at that point, with the exit code after the tag on END. The source base
is the commit before the changes in this branch.

### Development measurements on 23aad6e

The following diagnostic and release tables record the initial optimized
image with SHA-256
`23aad6e61973c33d8ddaf00da7f964b74d9c812020f8d128c439e694ab42cd93`.
The JSON keeps these data under `development`.

#### Nine-token diagnostic

All five full-row hashes and all five audit token hashes matched exactly.
The [measurement file](ZERO-SDK-OPEN-LLVM-HEXAGON.json) includes the SHA-256
digests, server and image identities, timings and shutdown observations.
"Installed" and "Open" give paired whole-prompt tok/s without logit hashing.
Each timing pair ran installed first. "Open audit" is a separate process
with full-logit hashing. Peak RSS is the server high-water mark for the open
timing run, excluding driver allocations. A single pair does not establish
a speedup. The first W8 timing below had a token mismatch and is included
for diagnosis only.

| Workload | Input | Installed | Open | Change | Open audit | Open VmHWM KiB |
|---|---:|---:|---:|---:|---:|---:|
| Nanbeige W8 | 2414 | 448.02 | 421.76 | -5.86% | 442.01 | 6,662,028 |
| Nanbeige W8A8 | 2414 | 367.87 | 353.26 | -3.97% | 345.56 | 6,670,300 |
| MiniCPM5 W4A8 | 2129 | 779.32 | 746.80 | -4.17% | 646.01 | 11,268,712 |
| MiniCPM5 W4A8 | 4064 | 517.46 | 518.73 | +0.25% | 505.98 | 12,288,812 |
| Qwen4 W8 | 5548 | 217.99 | 224.98 | +3.21% | 205.01 | 22,328,380 |

The installed Wave 20 image is identified in the
[v0.6.0 X Plus report](V060-X-PLUS-SHOWCASE.md). The published Wave 20
logit study used a different host build. These new A/B pairs use the same
installed 0.6.0 server in both arms. The W8A8 audit reported 306 calls,
44 attention calls and 4,595,014 µs on DSP. MiniCPM5 ran 27 W4A8 layers.
Qwen4 enabled 331 device linears and fused MoE. The open Qwen4 timing
process had 256 of 256 experts per layer resident.

The first audit-off Nanbeige W8 response returned token hash
`20fa032aea9a6353e02aa256d4bcbf28f0fa8c1961a67fd49f0ed85df3fce44a`
instead of `58e3af924e9522d3f2af326ecea5a375a498e8e3d3c2b32ec10be145fb7cb2b8`.
Both arms reported 262 NPU calls with no reported device error. Only the
digest was retained for that response. The server takes a different
greedy path when collecting full rows, so a matching audit cannot by itself
clear a timing discrepancy.

The W8 replay ran three uncached requests per timing process and two per
audit process on each image. All ten returned the expected IDs. The four
audits reproduced the same full-logit SHA-256. The three open timings were
450.40, 441.81 and 473.08 tok/s. The installed timings were 433.88, 472.49
and 467.87 tok/s. The JSON preserves all replay token IDs. In the paired
Qwen4 diagnostic the installed run had 240 of 256 experts per layer resident,
so the timing difference includes a change in residency.

#### v0.6.0 release chat requests

The [release data](V060-X-PLUS-SHOWCASE.json) provides exact argv, request
hashes, source slices, aliases, sessions and environment. Replayed the strict
initial summaries with the same installed 0.6.0 server used above and the
open skeleton. Each compact sorted UTF-8 request body matched the published
SHA-256 before submission to /v1/chat/completions. Each assistant content
SHA-256 matched after generation. These checks cover 64 generated tokens
per request, zero cached tokens, context 16,384, no thinking and no streaming.
The release used a different server binary. These are historical comparisons.
MiniCPM5 used the default MoE format with 49 hot slots per layer and ran the
two summaries consecutively, omitting the intervening follow-up. Qwen4
prewarmed with 241 of 256 experts per layer versus 256 in the release.

| Workload | Input | Published prefill | Open prefill | Open decode | Output SHA-256 prefix |
|---|---:|---:|---:|---:|---|
| Nanbeige W8 | 2414 | 354.49 | 370.43 | 24.31 | `80c24e1a47f65e5b` |
| Nanbeige W8A8 | 2414 | 338.48 | 336.15 | 22.87 | `167e9cea6cf6191c` |
| MiniCPM5 | 2129 | 562.81 | 375.02 | 42.71 | `9083e7ea494fe173` |
| MiniCPM5 | 4061 | 506.43 | 501.92 | 47.48 | `163ba716dbb2a58b` |
| Qwen4 | 5548 | 200.60 | 197.66 | 19.46 | `7d188d1ec11c2df6` |

The low short MiniCPM5 result prompted an immediate paired retest. The
installed and open images reached 631.60 and 630.74 tok/s for 2129, then
494.03 and 503.94 tok/s for 4061. All four hashes matched the release.
The first low observation remains in the table. Timing varied between
launches, so these results do not establish a universal throughput floor.
The JSON records wall time less prompt and predicted time for the direct
HTTP requests. The first Nanbeige W8 chat residual was 13.69 ms. This
experiment did not measure SSE or proxy latency.

### Cold-launch investigation

The same W8 request failed once in three additional fresh processes on
23aad6e. In that failure the first generated token was 158439 instead of
23627. The installed reference matched in two cold series of five and
14 processes. The next build disabled strict aliasing for descriptor
storage and added compiler memory clobbers around DMA descriptor submission
and completion. That version (51d4718) still diverged once in six launches.
The first token was 70654. These failures are retained in the JSON.

The next change issues `syncht` on T0 after preparing a worker job and
before incrementing the generation counter. The workers already complete
their stores with `syncht` before incrementing the completion counter.
This orders the handoff in both directions. A finite test series cannot
establish the precise cause of the earlier failures.

On 638712e, all 12 fresh W8 timing processes returned the expected
nine tokens. Median prefill was 447.43 tok/s compared with 443.35 for
the preceding 14 installed launches. The JSON includes the individual
token IDs and SHA-256 values under `W8_cold` for this image.

### Cleanup and limits

All measured processes received SIGTERM and exited with status zero.
The user scopes reported zero peak swap. The kernel exposed 490,336
available 4 KiB pages in /sys/kernel/mm/cma/reserved after each process.
CmaFree fluctuated during the sequence, including a drop to 1,718,864 KiB
after one MiniCPM5 shutdown. It recovered to the original 1,961,344 KiB
after the release Qwen4 run. The installed DSP file remained untouched.
The service returned HTTP 200 on /health after restoration.

Only Linux AArch64 and this v73 firmware were exercised. The scripts also
accept a native x86_64 LLVM installation. No x86 host was tested.
