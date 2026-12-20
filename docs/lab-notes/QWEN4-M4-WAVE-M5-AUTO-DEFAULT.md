# Wave M5 on Apple M4 Pro

**Layer-zero PLE overlap is automatic.** Set `OXE_METAL_PLE_ASYNC_L0=0` or `off` to disable it. The main and M5 defaults returned the same token IDs for every workload. The experimental Q8 path matched itself across all tested schedules, but changed outputs relative to main. Segmentation, the ladder, Q8 self, head early-stop and the three draft switches remain off. Persistent PLE, workspace indexing and online fast weights remain opt-in.

## Hardware and protocol

20 December 2026 · Apple M4 Pro · 12 CPU cores · 16 GPU cores · 48 GiB unified memory · macOS 27.3 (26C62) · Metal 4 · Qwen4-35B-A3B UD-Q4_K_S. Both local GGUF shards and the R4 expert sidecar were APFS clones. The server reported all 256 experts per layer resident. No external draft model was used.

The [M5 harness](../../tools/lab/m4-night/wave_m5.py) starts a fresh server per arm on loopback with a new HOME and cache directory. It strips all OXE, OXN and OXF environment variables before applying any experimental flags. Neither default arm sets any. Both use the Qwen4 engine with context 21,504, reasoning off, idle reprefill off, strict mode and the built-in MTP head at depth three. Inputs use the M3 fixture and the same frozen transcript. Cold refers to zero reusable prompt tokens on a loaded server. The OS file cache, clocks and thermals were uncontrolled.

## Zero-flag scoreboard

[Main f297aea9](https://github.com/oxstack/oxe/commit/f297aea9) and [M5 implementation 29200e06](https://github.com/oxstack/oxe/commit/29200e0666729a93743e4256b89a33e2c2540272) ran in both orders. Each column is one observation. The main-first run preceded the M5-first repeat. Every run matched the first main run on all 13 ID arrays and all 12 greedy receipts. Sampled decode used temperature 0.6 and seed 42. Matching sampled IDs does not compare every sampling probability.

4K, 16K, 20,480 and 16,456 use whole-prompt tok/s. The two long edits use seconds to first content, where lower is better. The remaining rows use decode tok/s. The 985-token warm edit reused all 985 tokens. Both defaults reused zero rows on the 16,456-token edits at positions 12,200 and 15,000. Deltas are M5 relative to main in each run order.

| Workload | Main first | M5 second | Δ | Main second | M5 first | Δ |
|---|---:|---:|---:|---:|---:|---:|
| 4k | 698.29 | 676.85 | -3.07% | 676.60 | 700.08 | +3.47% |
| prose | 68.61 | 67.92 | -1.00% | 66.44 | 67.99 | +2.33% |
| code | 72.74 | 72.89 | +0.21% | 71.39 | 73.14 | +2.45% |
| edit | 108.92 | 108.79 | -0.12% | 107.92 | 106.65 | -1.18% |
| warm | 143.94 | 144.51 | +0.39% | 143.88 | 143.80 | -0.05% |
| sample | 70.54 | 76.43 | +8.36% | 73.60 | 74.58 | +1.33% |
| tool | 88.37 | 90.92 | +2.89% | 91.24 | 91.68 | +0.48% |
| trait | 101.44 | 101.47 | +0.04% | 102.39 | 102.21 | -0.17% |
| 16k | 677.92 | 675.54 | -0.35% | 667.15 | 686.77 | +2.94% |
| 20480 | 452.12 | 446.01 | -1.35% | 447.07 | 450.21 | +0.70% |
| 16456 | 500.96 | 474.72 | -5.24% | 491.89 | 502.39 | +2.13% |
| 12200 | 32.87 | 35.17 | +6.98% | 33.81 | 32.88 | -2.73% |
| 15000 | 33.06 | 35.27 | +6.70% | 34.52 | 33.06 | -4.22% |

Peak process RSS from Darwin wait4 was 16.882 GiB for main and 16.956 GiB for M5 in the first pair, then 16.602 GiB for main and 17.106 GiB for M5 in the reverse pair. RSS excludes some GPU allocations. It cannot establish the total unified-memory working set.

**The no-regression gate remains open.** Larger gaps changed sign with order. Cold edit decode fell 0.12% and 1.18% while TTFT improved from 1,741.92 to 1,571.59 ms and from 1,546.03 to 1,543.63 ms. Peak RSS increased in both pairs. Two observations cannot distinguish small effects from run variance. The PLE default follows the requested promotion of #489. This is a lab result and needs review before release.

Main advanced during measurement. The PR subsequently integrated fd47c334 including #493. The measured Qwen4 engine and qwen4exp sources are unchanged in that integration. The release binaries and scoreboard refer to the requested f297aea9 stack.

### Repeated 4K prefill

Each series reused the server process for five requests with cache reuse disabled. Every request evaluated all 4,096 tokens and generated 64. The medians were 0.17% below main for automatic M5 and 0.37% below main for experimental Q8. The single Q8 observation in the long benchmark fell 7.46% below main-first. The median meets the 1.5% target. Individual requests still varied more than that threshold.

| Build | First | Second | Third | Fourth | Fifth | Median tok/s |
|---|---:|---:|---:|---:|---:|---:|
| repeat-main | 701.31 | 718.74 | 706.91 | 718.00 | 718.44 | 718.00 |
| repeat-auto | 692.18 | 717.11 | 716.08 | 717.26 | 716.77 | 716.77 |
| repeat-q8 | 680.29 | 707.51 | 716.87 | 717.22 | 715.33 | 715.33 |

## Candidate switches

Each column uses the main binary with layer-zero PLE enabled. Head adds only early-stop. Tools adds all three draft switches. The final three columns add one draft switch each. All five comparisons matched the PLE control on all eight ID arrays and seven greedy hashes. These are individual measurements, including a tool-stack run during the tail of the server unit tests. They do not establish small effects. The two full default comparisons and repeated 4K runs were isolated from compilation and unit tests.

The tool prompt requests a single JSON `edit_file` call with escaped strings replacing a Rust function. The request passes the function schema to `/completion`. The trait prompt asks for a four-method `Store` implementation. These are generated responses. No edit was executed. The oracle recorded 23 proposals, 16 hits and 48 accepted tokens on the trait request. Throughput on that request fell 14.49% with the oracle alone. Escape SAM and schema speculation fell 1.00% and 5.63% respectively on the tool request. Head improved prose and code, but lost 3.22% on sampled and 5.12% on the tool prompt. None cleared the all-workload requirement.

| tok/s | PLE | Head | Tools | Escape | Schema | Oracle |
|---|---:|---:|---:|---:|---:|---:|
| 4k | 674.60 | 671.34 | 675.02 | 664.48 | 691.70 | 699.91 |
| prose | 69.02 | 70.73 | 69.55 | 68.06 | 67.87 | 67.80 |
| code | 73.51 | 74.64 | 68.79 | 73.30 | 73.93 | 72.95 |
| edit | 108.67 | 108.08 | 116.74 | 107.39 | 108.34 | 107.34 |
| warm | 143.91 | 145.42 | 144.59 | 144.15 | 143.68 | 144.21 |
| sample | 74.94 | 72.53 | 75.95 | 75.12 | 75.29 | 74.71 |
| tool | 97.21 | 92.23 | 94.58 | 96.24 | 91.74 | 90.98 |
| trait | 102.48 | 94.62 | 88.85 | 101.58 | 102.14 | 87.63 |

The live `native_metal_progressive_head_bits` test passed with PLE off, with automatic PLE, and with automatic PLE plus head early-stop. The recorded FP32 rows had the same SHA-256 in all three runs, `f63714e4dc6f93d6b23156599da1846adb2dfadb2ff3a3d80580de3600d1221f`.

## What changed

[Wave M4](QWEN4-M4-WAVE-M4-SCHEDULE-INVARIANT.md) already decoded each selected signed byte and stored half scale once in the KV writer. The prefill version of `qsa_read` loads a half directly. Only step attention multiplies a cached code by its scale inside attention. The Metal test now also decodes the cache bytes independently on CPU and compares all 4,096 staged halves, including a zero block. There is no isolated sub-0.1 ms kernel measurement.

M4 disabled overlapped Accelerate SGEMM for recurrent Z when Q8 self was active. M5 uses that FP32 path from 512 rows on eligible Q4_K_S layers so the full ladder rungs take the same path as 4,096 and 16,384 rows. The shared 72-row tail still runs on Metal. The original schedule retains its 768-row threshold. The new `kv-q8-self-v2` identity separates this arithmetic from both M4 and the original backend. Arbitrary splits below 512 rows or inside an eight-row WY block remain unqualified.

The ordinary Flash build includes the three experimental schedule switches. The ladder budget defaults to 768 MiB at 48 GiB or more, 256 MiB at 32–47 GiB and zero otherwise. Admission still requires a recommended Metal working set of at least 35 GiB, so the 32 GiB tier does not imply admission. The 768 MiB run restored 11,776 and 14,848 rows. At 256 MiB only the later useful rung survived.

## Cross-schedule verification

The instrumented build used M3 and M4 rebased onto main with the new Z threshold and cache version, before changing the PLE default. It wrote the final prompt logits to a disposable HOME. For each mode, compare the Q8 4,096-row control with two segmented cold requests, three ladder requests at each budget and eight combined requests. All edits use identical cumulative token mutations and the control recomputes the full prompt. The 4K, long cold and long edit comparisons cover all 248,320 FP32 logits. Short prompts contribute ID comparisons only. These results provide no bound on every decode logit or accuracy against independent FP32 or llama.cpp references.

| Mode | Generated ID arrays equal | Finite full-logit arrays equal | Max ULP |
|---|---:|---:|---:|
| Greedy | 16/16 | 12/12 | 0 |
| T = 0.6, seed 42 | 16/16 | 12/12 | 0 |

The diagnostic process overlapped some builds and test runs. Only the separate release benchmark below is used for the comparison with main. The [receipts](QWEN4-M4-WAVE-M5-AUTO-DEFAULT.json) contain binary SHA-256 values, prompt hashes, final IDs and schedule hashes. ID hashes use little-endian unsigned 32-bit token IDs.

## Experimental release run

The M5 release binary used Q8 self, segmentation and the ladder with its automatic budget. The 16,456-token cacheable prompt filled the ladder before the cumulative edits. A separate non-cacheable replay used the larger segment schedule. The TTFT ratio divides main-first wall time by experimental wall time. The edit rates cover only newly processed rows. The ID column refers to main, with the 16,456-token input as the reference for both schedules.

| Workload | Reused rows | Prompt tok/s | TTFT ms | Ratio | IDs match main |
|---|---:|---:|---:|---:|---|
| 4k | 0 | 646.22 | 6344.33 | 0.93× | No |
| 20480 | 0 | 611.47 | 33496.10 | 1.35× | No |
| 16456 | 0 | 525.24 | 31332.90 | 1.05× | Yes |
| 12200 | 11776 | 367.33 | 12742.99 | 2.58× | No |
| 15000 | 14848 | 429.79 | 3924.42 | 8.42× | No |
| segment | 0 | 625.61 | 26306.22 | 1.25× | Yes |

## Reproduction

Use the pinned production ggml archive, a local v0.5.18 Git tag for the benchmark source, and an isolated APFS clone of both GGUF shards and the existing R4 sidecar. Use a clean directory for OUT and the first cloned shard for MODEL. Build each revision with `cargo +1.99.0 build --locked --release -p server --features flash --bin oxe-server` (the host stable toolchain was 1.99.0). Set MAIN and AUTO to the respective executables. From the M5 checkout run

```sh
lab=tools/lab/m4-night
python3 "$lab/wave_m5.py" "$MAIN" "$MODEL" "$OUT" tools head ple main
python3 "$lab/wave_m5.py" "$AUTO" "$MODEL" "$OUT" auto q8
python3 "$lab/wave_m5.py" "$MAIN" "$MODEL" "$OUT" escape schema oracle
python3 "$lab/wave_m5.py" "$AUTO" "$MODEL" "$OUT" repeat-auto
python3 "$lab/wave_m5.py" "$MAIN" "$MODEL" "$OUT" repeat-main
python3 "$lab/wave_m5.py" "$AUTO" "$MODEL" "$OUT" repeat-q8
mkdir "$OUT/reverse"
cp "$OUT/main.json" "$OUT/reverse/"
python3 "$lab/wave_m5.py" "$AUTO" "$MODEL" "$OUT/reverse" auto
python3 "$lab/wave_m5.py" "$MAIN" "$MODEL" "$OUT/reverse" main
```

To repeat the schedule diagnostic, use a disposable M5 checkout, apply `tools/lab/m4-night/wave_m4_logits.patch`, build Flash again and set PROBE to that binary. Keep the instrumented executable out of normal serving.

```sh
OXE_METAL_PLE_ASYNC_L0=0 OXE_METAL_KV_Q8_SELF=1 python3 "$lab/wave_m3.py" "$PROBE" "$MODEL" "$OUT/q8-probe"
python3 "$lab/wave_m4_check.py" "$OUT/q8-probe"
```
