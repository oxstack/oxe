# Magic 1 — live Rust to Hexagon v73 HMX

On 2026-12-14 a Lenovo IdeaCentre Mini 01Q8X10 (Snapdragon X Plus,
`qcom,x1p42100`, Linux 7.3.6-47-omarchy aarch64) executed three FP16
kernels generated during an open FastRPC session. All **83,968 FP16 words**
matched the C HMX reference bit for bit. This tests the tile kernel on
three deterministic inputs. It establishes neither historical priority
nor an end-to-end inference speedup.

## What ran

Base `371b6a4`, rustc 1.100.1, release test binary. Path B uses a prebuilt
lab copy of the open LLVM skeleton. The Rust host calls `kernel_image`
after session setup, runs the emitter's T0 allowlist, writes each new
ELF32 ET_DYN with SWIV, and dispatches it immediately. No subprocess,
assembler, compiler, LLVM library or Qualcomm SDK participates in runtime
code generation. The host still uses the existing C session wrapper,
system libcdsprpc and the installed unsigned process shell.

The skeleton exports `oxn_skel_handle_invoke`. Method 0 returns the
64-bit handle in argument 2. Method 2 (0x02010100) passes one command and
one reply under the session mutex. Method 1 tears down the session.
Only `--jit-lab` builds include command 0x4a49. It accepts a bounded shape
index and an output slot. The three module and symbol names are constants.
Use a trusted private directory because the loader executes native code.
The skeleton calls dlopen and dlsym, locks HMX on the held VTCM context,
runs both kernels and closes the module. The four leaf arguments in r0–r3
are output, activations, weights and scales. No HVX unit is needed by the
leaf. The linked lab audit checked 101 T0 symbols with zero HVX. The Rust
allowlist passed all 25, 190 and 724 words respectively with zero stray HVX.

The Wave 20 C reference is `oxn_hmx_dot_block` from `oxn_gemm.c` in the
same build. Both passes use the same tiled VTCM panels, row-major output
tiles and identity scales. A 32-bit LCG seeded with 17 fills A then W
with signed finite half values. The output is poisoned before each pass.
Each pass warms up once and times repeated calls through a final syncht.
The DSP copies both final matrices into separate regions of one 256 KiB
mapped slot and cleans the cache. Rust checks finite, nonconstant reference
data and compares every returned bit, including signs of zeros.

## Measurements on /dev/fastrpc-cdsp

The table shows the first non-secure run, in shape order. Host emission includes auditing and ELF
serialization, excluding file I/O. CDSP load covers dlopen plus dlsym,
including file retrieval. Execution excludes load, RPC, input initialization,
output transfer and lock setup. C ran first. The timer is 19.2 MHz.
Per-call µs = ticks / (19.2 × repetitions). Effective TFLOPS =
2MNK / (µs × 10⁶). Small differences near parity can be timing noise.

| M × N × K | Emit µs | Load ms | C µs | JIT µs | C TFLOPS | JIT TFLOPS | Different / total | Max ULP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 × 32 × 64 | 22.657 | 1.3371 | 0.06357 | 0.05419 | 4.1240 | 4.8371 | 0 / 2,048 | 0 |
| 64 × 256 × 2048 | 16.667 | 1.2132 | 6.12956 | 6.13098 | 10.9484 | 10.9459 | 0 / 16,384 | 0 |
| 128 × 512 × 2048 | 38.437 | 1.1796 | 24.51986 | 24.51986 | 10.9477 | 10.9477 | 0 / 65,536 | 0 |

| Load ticks | Repetitions | C ticks | JIT ticks | First four output words (hex) |
|---:|---:|---:|---:|---|
| 25672 | 4096 | 4999 | 4262 | 3094 3759 aa47 b44e |
| 23294 | 256 | 30128 | 30135 | 4383 bea6 4057 b895 |
| 22648 | 64 | 30130 | 30130 | bc6e 3b37 3f72 a688 |

A second run using the reproduction block below produced identical module
hashes and zero mismatches. JIT throughputs were 4.8383, 10.9459 and
10.9477 TFLOPS respectively. CmaFree again returned to 1,959,296 kB.

The optional HMX clock vote returned 0xfffffffd. No fixed clock is
assumed. Loading dominates single-call latency. The large kernels reached
parity with C. The small kernel saved about 9 ns per warm call.

## Device evidence and recovery

FastRPC journal, PID 265415, 14:08:50 CET, domain 100000, session 0.
The host also resolved /proc/self/fd/8 to /dev/fastrpc-cdsp. Process
spawn took 19,013 µs and initial skeleton load took 7,079 µs.

```text
open_device_node: opened non-secure device node /dev/fastrpc-cdsp -> fd 8
Unsigned:Y, Signed:N
Successfully opened file liboxn_skel_v73.so
Successfully opened file liboxn_jit_oxn_fp16_64x32x64.so
Successfully opened file liboxn_jit_oxn_fp16_64x256x2048.so
Successfully opened file liboxn_jit_oxn_fp16_128x512x2048.so
remote_handle64_close: closed module liboxn_skel_v73.so ... num of open handles: 0
close_device_node: closed dev 8 on domain 100000
```

Direct dmesg access was restricted. The kernel journal showed no matching
FastRPC or CDSP faults during the run. An earlier default session used
/dev/fastrpc-cdsp-secure and also passed all three comparisons. The run
above hid that node only inside the test unit. Peak unit memory was 7.9 MiB.
CmaFree was 1,959,296 kB both before opening and two seconds after exit
(100% of baseline, zero net loss). After graceful stop and restart,
`http://localhost:8090/health` returned 200. The restored oxe.service
cgroup's cpu.stat usage_usec stayed at 46,895 from 14:08:59 to 14:09:29
CET, **0.000%** of one CPU over that idle window.

## Exact images and instructions

SHA-256 of the complete files, each generated leaf 4,552 bytes.

```text
13d1071e5c57b9489b70a84a815d92d26130868ce153ef897542040aa37b086b  liboxn_jit_oxn_fp16_64x32x64.so
822d8f564fcc248a1a68301bbb963cd2ff3fb05707de189623bdafd5cf183751  liboxn_jit_oxn_fp16_64x256x2048.so
99fa3a1ae4479ca117d73db5a53d23202f1c495922ddaccde78c46a86a13caea  liboxn_jit_oxn_fp16_128x512x2048.so
3bd62b92690b4157b90cfedaf20f2c2d254911670fac3b947d42dbc3e2bdc08d  lab skeleton
d260ad9b53043d0c0d41c4bd3bd2d608ca6f6860463b608b6505c5ae13c5c99a  installed skeleton before and after
```

LLVM 24 offline disassembly of the complete 64 × 32 × 64 text follows.
LLVM displays the legacy fused store as unknown. Word a6e0e704 encodes
`mxmem(r0,r7):after.hf = acc` in the emitter and the open ABI lowering.

```text
00000110 <oxn_fp16_64x32x64>:
     110:	fe c3 03 92	9203c3fe { 	bias = mxmem2(r3) }
     114:	e6 ff 07 78	7807ffe6 { 	r6 = #0xfff }
     118:	0b c0 08 78	7808c00b { 	r11 = #0x1000 }
     11c:	07 c0 00 78	7800c007 { 	r7 = #0x0 }
     120:	0a c0 08 78	7808c00a { 	r10 = #0x1000 }
     124:	08 40 01 b0	b0014008 { 	r8 = add(r1,#0x0)
     128:	09 c0 02 b0	b002c009   	r9 = add(r2,#0x0) }
     12c:	13 c0 e0 a6	a6e0c013 { 	mxclracc.hf }
     130:	08 40 01 b0	b0014008 { 	r8 = add(r1,#0x0)
     134:	09 4b 09 f3	f3094b09   	r9 = add(r9,r11)
     138:	e2 46 08 92	920846e2   	activation.hf = mxmem(r8,r6):deep
     13c:	ef e6 09 92	9209e6ef   	weight.hf = mxmem(r9,r6) }
     140:	04 e7 e0 a6	a6e0e704 <unknown>
     144:	00 c0 80 b0	b080c000 { 	r0 = add(r0,#0x800) }
     148:	01 ca 01 f3	f301ca01 { 	r1 = add(r1,r10) }
     14c:	08 40 01 b0	b0014008 { 	r8 = add(r1,#0x0)
     150:	09 c0 02 b0	b002c009   	r9 = add(r2,#0x0) }
     154:	13 c0 e0 a6	a6e0c013 { 	mxclracc.hf }
     158:	08 40 01 b0	b0014008 { 	r8 = add(r1,#0x0)
     15c:	09 4b 09 f3	f3094b09   	r9 = add(r9,r11)
     160:	e2 46 08 92	920846e2   	activation.hf = mxmem(r8,r6):deep
     164:	ef e6 09 92	9209e6ef   	weight.hf = mxmem(r9,r6) }
     168:	04 e7 e0 a6	a6e0e704 <unknown>
     16c:	00 c0 80 b0	b080c000 { 	r0 = add(r0,#0x800) }
     170:	00 c0 9f 52	529fc000 { 	jumpr r31 }
```

Both K=2048 leaves start at 0x120. The following exact little-endian
32-bit words reconstruct their full text without repeating identical
tiles. Emit setup once. For each 32-row panel emit row, then tile N/32
times, then advance unless this is the last panel. Emit return once.

```text
setup    9203c3fe 00004400 7800c004 000043ff 7800c7e5 7800c007 00004800 7800c00a
row      b0014008 b002c009
tile     a6e0c013
         f3084408 f3094409 920845e2 9209e5ef
         b0014008 f3094409 920845e2 9209e5ef
         a6e0e704 b080c000
advance  f301ca01
return   529fc000
```

The two four-slot packets each read 65,536 bytes per operand. Packet
reads see old pointers. The second packet rewinds A for the next column.

```text
{ r8 = add(r8,r4)
  r9 = add(r9,r4)
  activation.hf = mxmem(r8,r5):deep
  weight.hf = mxmem(r9,r5) }
{ r8 = add(r1,#0)
  r9 = add(r9,r4)
  activation.hf = mxmem(r8,r5):deep
  weight.hf = mxmem(r9,r5) }
```

## Reproduce on an attended X Plus

Use the open LLVM build prerequisites in [the clean-room notes](HEXAGON-CLEANROOM-LLVM.md)
and the host's installed FastRPC runtime. The following Bash block separates
build and runtime and restores the service on exit. The test writes new
files exclusively. Use a fresh directory for each run.

```bash
(
set -euo pipefail
d=$(mktemp -d)
trap 'rm -rf -- "$d"' EXIT
npu/oxn/dsp/build-open-llvm.sh --jit-lab --out "$d"
export FASTRPC_INC=/usr/include/fastrpc
test_bin=$(cargo test --locked --release -p oxn --features device --lib \
  --no-run --message-format=json | python3 -c '
import json,sys
print(next(o["executable"] for o in map(json.loads,sys.stdin)
           if o.get("executable") and o["target"]["name"]=="oxn"))')
export OXN_ATTENDED=1 FASTRPC_LIB=/usr/lib/libcdsprpc.so
export DSP_LIBRARY_PATH="$d;/usr/share/qcom/hexagon/v73"
restore() {
  systemctl --user start oxe.service
  curl -fsS --retry 15 --retry-connrefused --retry-delay 1 \
    -o /dev/null -w '%{http_code}\n' http://localhost:8090/health
  rm -rf -- "$d"
}
trap restore EXIT
systemctl --user stop oxe.service
sleep 1
grep CmaFree /proc/meminfo
systemd-run --user --pipe --wait -p InaccessiblePaths=/dev/fastrpc-cdsp-secure \
  -E DSP_LIBRARY_PATH -E FASTRPC_LIB -E OXN_ATTENDED \
  "$test_bin" live_fp16 --ignored --nocapture
sleep 2
grep CmaFree /proc/meminfo
sha256sum "$d"/*.so
)
```
