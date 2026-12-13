# Compile and inspect Hexagon v73 HMX offline

For a new toolchain, use the [report's LLVM revision](https://github.com/llvm/llvm-project/tree/a5871cf9003edf4c738f8741a61ac33e64717f0a)
directly. It already accepts `-mhmx` and `-mno-hmx`. The
[Clang patch](../../patches/upstream/llvm-hexagon-mhmx.patch) is for reproducing
a **backend-only backport**. Choose one source preparation below.

## Where the feature lives

Stock Clang 23.1.5 on the test host rejects `-mhmx`. Its llvm-mc feature
list also lacks `hmx`. Adding a flag alone cannot teach that assembler the
instructions. Upstream [#240595](https://github.com/llvm/llvm-project/pull/240595)
landed the driver flags and machine code (MC) support in **one commit**.
There is no intervening upstream revision with just that backend.
[#243572](https://github.com/llvm/llvm-project/pull/243572) added builtins,
intrinsics, macros and activation/weight handling.

| Source within llvm-project | Role |
| --- | --- |
| `clang/include/clang/Options/Options.td` | Registers both flags in `m_hexagon_Features_Group`. |
| `clang/lib/Driver/ToolChains/{Hexagon,CommonArgs}.cpp` | The group handler produces signed features. Unification keeps the last setting. The external assembler has its own argument path. |
| `clang/lib/Basic/Targets/Hexagon.{h,cpp}` | Tracks HMX separately from HVX and defines `__HMX__` and `__HMX_ARCH__`. |
| `llvm/lib/Target/Hexagon/{Hexagon.td,HexagonSubtarget.h}` | Connects `ExtensionHMX` to `UseHMXOps` and the `UseHMX` predicate. |
| `llvm/lib/Target/Hexagon/HexagonDepInstrInfo.td` | Gates `M8_mxclracc_hf` on `HasV68` and `UseHMX`. Other forms require v73. |
| `llvm/lib/Target/Hexagon/MCTargetDesc/HexagonMCChecker.cpp` | Checks activation and weight pairing in a packet. |

The backport adds a driver diagnostic for enabling HMX below v68. It allows
a final `-mno-hmx` on older CPUs. The minimum follows the earliest instruction
predicate and does not imply every v68 or v73 device has a matrix unit.

## Prepare a fresh checkout

Run these Bash blocks in one shell from the oxe root. Use a disk with space
for LLVM sources and build products. Install Git, CMake, Ninja, Python 3
and a host C/C++ compiler. Only public LLVM sources are needed.

```bash
set -euo pipefail
oxe=$PWD
work=$(mktemp -d "$HOME/llvm-hmx.XXXXXXXX")
src=$work/llvm-project
build=$work/build
git init -q "$src"
git -C "$src" remote add origin https://github.com/llvm/llvm-project.git
```

### A. Reproduce the Clang patch

Fetch the single upstream change and its parent. Apply just its LLVM portion
to that parent, leaving Clang untouched until the local patch is applied.

```bash
base=8edf2ad47a4a5ff6187ef1b8876851ad2b8136a6
mc=34f2fb6b56d03b62885900c86f5c83e4c9d63641
patch=$oxe/patches/upstream/llvm-hexagon-mhmx.patch
git -C "$src" fetch --depth=2 origin "$mc"
test "$(git -C "$src" rev-parse "$mc^")" = "$base"
git -C "$src" checkout --detach "$base"
git -C "$src" diff "$base" "$mc" -- llvm/ | git -C "$src" apply --index -
git -C "$src" diff --cached --exit-code "$mc" -- llvm/
git -C "$src" apply --check "$patch"
git -C "$src" apply --index "$patch"
driver_test=hexagon-hmx-v73.c
```

### B. Use the report revision as shipped

Skip A and run this after creating the fresh checkout.

```bash
ref=a5871cf9003edf4c738f8741a61ac33e64717f0a
git -C "$src" fetch --depth=1 origin "$ref"
git -C "$src" checkout --detach "$ref"
driver_test=hexagon-hmx.c
```

## Build and test either checkout

Keep parallelism low on memory-constrained hosts. The host runs the tools
and Hexagon is the only code generation target.

```bash
cmake -G Ninja -S "$src/llvm" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_PROJECTS=clang \
  -DLLVM_TARGETS_TO_BUILD=Hexagon -DLLVM_INCLUDE_TESTS=ON \
  -DLLVM_PARALLEL_LINK_JOBS=1
cmake --build "$build" --parallel 2 --target \
  clang llvm-mc llvm-objdump llvm-config FileCheck not count
"$oxe/tools/upstream/validate_llvm_hmx.sh" "$build/bin"
"$build/bin/llvm-lit" -sv \
  "$src/clang/test/Driver/$driver_test" \
  "$src/llvm/test/MC/Hexagon/hmx-support.s" \
  "$src/llvm/test/MC/Hexagon/PacketRules/hmx_weight_act.s" \
  "$src/llvm/test/MC/Hexagon/HexagonTestWriter/"v{68,73}_hmx.s
```

The [offline harness](../../tools/upstream/validate_llvm_hmx.sh) writes a
header-free C function in a temporary directory. It runs
`clang -target hexagon -mv73 -mhvx -mhmx -c` with freestanding options,
then checks the disassembly for `a6e0c013` and `mxclracc.hf`. It tests flag
order, independent macros, MC rejection with HMX disabled, decoding with
and without HMX, a lone activation error and a valid FP16 pair. Expect
a final `PASS` line and five passing lit tests. An unknown option indicates
a missing driver change. An unrecognized feature or unknown instruction
with HMX enabled warrants checking all three tools came from the same build.

This probe never links or runs DSP code. It establishes no runtime access,
signing, numerical parity or speedup. The MC backport covers FP16 forms.
Its records do not establish `activation.ub`, `weight.b`, integer accumulator
readout or ordering for oxe. Those need separate public specifications,
packet tests and hardware validation.

## Verification recorded for this patch

Checked application against the pinned parent plus the exact LLVM subtree.
LLVM 23.1.5 TableGen generated the option, subtarget and disassembler tables
and expanded the clear instruction record. A standalone host probe compiled
the patched TargetInfo with installed Clang libraries and the regenerated
option table using the 23.1.5 table reader. It checked both option orders
and the HMX macros without HVX. The stock compiler failed the harness at
`-mhmx` as expected. The older assembler matcher generator crashed on the
newer inputs. The full pinned build, lit suite and successful object round
trip remain unverified.

## Submit and track upstream

Check [existing Hexagon HMX work](https://github.com/llvm/llvm-project/issues?q=hexagon+hmx)
and the two PRs above. Keep the split backport local. For a remaining gap,
reproduce it on fresh upstream main and record the SHA, tool versions,
command and diagnostic. For example, check whether maintainers want an
early CPU diagnostic before proposing that part independently.

Follow the [contribution guide](https://llvm.org/docs/Contributing.html)
and [AI tool policy](https://llvm.org/docs/AIToolPolicy.html). Review every
line, disclose assistance and open a focused `[Clang][Hexagon]` PR from a
fork with a failing regression test, the fix and before/after test results.
Link the issue, follow CI and reviewer feedback, then record the merged
SHA and rerun the harness before retiring a downstream change.
