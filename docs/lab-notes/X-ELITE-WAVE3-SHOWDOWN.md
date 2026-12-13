# Wave 3 on Snapdragon X Elite 12c (X1E80100)

**v0.5.19 preview · 13 December 2026 · Linux aarch64**

**Recommend making the plane head opt-in on this chip.** The real
single-vector replay took 13.59% longer on MiniCPM5 and 11.10% longer on
Qwen4 than exhaustive Q6_K GEMV. For identical strict warm-edit output,
MiniCPM5 recorded 113.102 tok/s with the plane head off versus 86.635 on
`auto`. Qwen4 recorded 41.625 versus 38.185 tok/s. Prose favored
`auto` on both models. Keep the other assembly paths independently
selectable. This report leaves the shipping defaults unchanged.

**Strict parity on the device path remains unresolved.** The two release builds
matched 9/9 output SHA-256s with plane `auto`. Runtime-only bypass matched
6/9 and plane `off` matched 7/9. Every difference was on a long input.
All 27 CPU control comparisons matched.

The 10+2 lab achieved **1.072–2.443×** simultaneous-work speedup and
**3.536–5.439×** strict decode speedup over single-step CPU on repetitive
inputs. All **32,604,160** Triple logit comparisons matched at 0 ULP.
CPU last-match lookup beat Triple on these fixtures.

These are unmerged, on-battery lab results. Single HTTP observations with
variable expert residency and unresolved strict differences are unsuitable
for replacing the published release charts.

[Full HTTP observations and SHA-256 digests](X-ELITE-WAVE3-HTTP.csv) ·
[Model fingerprints, paired timings and device traces](X-ELITE-WAVE3-SHOWDOWN.txt)

## Test conditions

The measured engine was [5e0f5cb](https://github.com/oxstack/oxe/tree/5e0f5cba5df65e03c751e10fdf082b24f12d24f6)
on the Wave 6 branch. Its Cargo version still reads 0.5.18. The measured servers
used unchanged production sources.

- 12 Oryon cores, 0–11 online, `schedutil`, boost disabled, 3,417.6 MHz reported
  maximum. 32 GiB installed, 30.72 GiB visible to Linux 7.3.6-47-omarchy.
  Hexagon v73 HMX, Adreno X1-85 (6 SP per hardware configuration),
  Vulkan ID `0x43050c01`, Mesa Turnip 26.3.1-arch1.3. Vulkan confirmed the GPU
  model and driver. The SP count comes from the supplied system specification.
- Live desktop on battery. Each benchmark ran under
  `systemd-run --user --scope -p MemorySwapMax=0` with the scope's
  `memory.swap.max` checked at zero. The desktop had its own swap policy.
  Timed workloads ran serially after compilation. Clocks, SSD traffic and
  automatic memory placement could vary between processes.
- MiniCPM5-15B-A2.5B Q4_K_M with DSpark (Q8_0).
  Qwen4-35B-A3B UD-Q4_K_S, both shards, R4 expert sidecar and DFlash2 BF16
  companion loaded as Q4_K. The drafters apply to the HTTP tests only.
  All runs used the local GGUFs. The raw file gives their SHA-256 hashes.
- Rust 1.100.1, locked release builds with the repository's `oryon-1` target,
  `server/flash-npu-device` for HTTP. The attended device runs used the
  installed v73 skeleton with SHA-256
  `a12b6150fd9653576a6962f1e3b85c71e3e65a259c8e29790d43830c513ca59b`.

## Wave 3A · exact Q6_K head

`oxe_plane_head_asm.S` saved about 30% of requested weight bytes in the
single-vector replays. The extra work outweighed those savings on both
real heads. The plane path won only 1 of 31 pairs on MiniCPM5 and 4 of 31
on Qwen4. Its Qwen4 p95 was slightly lower.

| 12 workers, top two | GEMV median ns | Plane median ns | Change | GEMV p95 ns | Plane p95 ns | Bounds median ns | Requested bytes saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5, 130560 × 2048 | 2,243,112 | 2,548,027 | +13.59% | 2,620,167 | 2,883,257 | 1,684,274 | 30.0949% |
| Qwen4, 248320 × 2048 | 4,117,758 | 4,574,922 | +11.10% | 5,125,790 | 4,993,594 | 3,040,294 | 30.4233% |

The requested synthetic run (152064 × 1024, 30 vectors) verified 30/30.
Median GEMV, plane and bounds were 1.512, 1.907 and 1.193 ms, respectively.
GEMV and plane p95 were 1.985 and 2.093 ms. Median low-line survival was
2.7479%, with 29.6533% fewer requested weight bytes. A separate 30-vector
repeat with CSV logging measured medians of 1,552,578.5 ns for GEMV and
1,943,418 ns for the plane path (mean of the middle pair).

The real replays used type-14 `output.weight` at byte 5,150,240 for
MiniCPM5 and 21,952,266,336 in shard one for Qwen4. The lab fed 256 tokens
from the beginning of `crates/server/src/service.rs` through each CPU target,
then captured 31 consecutive greedy steps after final normalization.
Two captures per model matched byte for byte. The same vectors fed both
paths in alternating order, and **62/62 top-two results passed** the
exhaustive check. Median low-line survival was 0.9482% and 0.1454%,
respectively. The per-vector CSV in the raw file records six decimal places
in milliseconds. The median is the 16th observation after sorting, p95 the 30th.

These are paired offline head timings. They include worker startup, exclude
packing, activation quantization and shadow checks, and compare full GEMV
output against plane selection including the top-two merge. Requested bytes
count the two weight streams, without measuring physical DRAM traffic.
The server uses persistent workers and can verify several lanes together.
The HTTP comparison below measures that separate effect.

Both production mapping tests passed for top-1/2/32 and 1–16 lanes.
The differential check found zero false prunes or ID/bit mismatches across
10,048 cases and 112,496 bounds.

## Wave 3B · GDN, QSA and drafter loops

The native `wave3.py` checks found all 14 assembly entries free of calls and
stack references. Assembly off and on produced identical GDN traces for
depths 1–16 (5,981,672 bytes) and the full 30-layer, 32-head case
(65,160,596 bytes). These cover decode, verification, replay, deferred tree,
convolution and L2. Both builds passed two draft tests and 12 active QSA
tests. The QSA test suite marks three other cases ignored.

For the separate QSA prefix microbenchmark we ran the ignored
`prefix_microbench` explicitly on CPU 4. Each test scanned 262,144 F16
keys (64 MiB) with a shared prefix and checked selections against
independent scans. Values are medians of three test-profile processes per
build, in the order off/on/on/off/off/on.

| Branches | Off ms | On ms | Off / on |
| ---: | ---: | ---: | ---: |
| 1 | 15.981624 | 5.504199 | 2.90× |
| 2 | 19.640971 | 11.022876 | 1.78× |
| 4 | 39.304340 | 21.093137 | 1.86× |
| 8 | 87.272915 | 40.773218 | 2.14× |
| 16 | 166.146307 | 80.061604 | 2.08× |

This isolates the selector. The model-level runtime bypass below covers
`oxe_gdn_qsa_asm.S` and `oxe_wave3_loops.S` together with other runtime
readers of `OXE_ASM_KERNELS`. Individual kernel contributions cannot be
inferred from a request time.


## Full server over loopback HTTP

Each row is a single `/completion` request to a dedicated `oxe-server`,
with the model already loaded. A fresh process per configuration ran
one 16-token warmup to trigger graph and head setup, then the workloads
in table order. This excludes the cost of creating the plane mapping on
first use. The first request can still read cold weights. Automatic Qwen4
expert prewarming was disabled. SSD misses remain in the measured times.

- 8,192 context, 2,048 ubatch, single request, greedy temperature zero,
  EOS stopping disabled, draft depth 7, no idle reprefill or disk prefix store.
  The release CPU policy selected eight decode cores and up to twelve for
  verification and prefill. The dedicated 10+2 placement applies only to
  the separate triple experiment.
- The main matrix requested device prefill with the default W8 policy.
  MiniCPM5 logged 58 prepared linears and Qwen4 logged 331. Short prompts
  can stay on CPU. Prompt prefill remained strict, including `:fast` and
  `:turbo`. Both relaxed modes can change generated IDs. The strict requests
  used the unsuffixed alias. Every reply's mode was checked.
- [Workloads](../../tools/lab/wave3_http.py) use the
  [lighthouse prose and increment functions](../../tools/lab/triple_prod.py).
  Prose and fresh code used 23 and 306 tokens for MiniCPM5, 24 and 356
  for Qwen4. Short requests generate 129 tokens each. MiniCPM5 changes the function
  argument, reusing 304 of 306 prompt tokens. Qwen4 changes the function
  body, reusing 356 of 371. Other requests reuse zero prompt tokens.
  Long inputs are token-counted Rust source excerpts with 65 outputs each.
- **PP** is evaluated prompt tokens divided by `prompt_ms` in seconds.
  **Decode** uses `predicted_n / predicted_ms` scaled to seconds, as the
  server reports it. **HTTP** is output tokens divided by client wall
  seconds including prompt evaluation. **Extra** is wall ms less
  `prompt_ms + predicted_ms`. This includes client, request handling,
  queueing and transport outside those timers. It is not a wire-only
  latency. Median extra time for the default strict runs was 1.076 ms on
  MiniCPM5 and 1.054 ms on Qwen4. The wall timer starts after JSON encoding and ends after reading
  the response body. The CSV preserves unrounded values and all output hashes.
- **Plane off** leaves assembly on. **Default** uses assembly on, plane
  `auto`, strict decode. **Runtime off** starts that binary with
  `OXE_ASM_KERNELS=off`. **Build off** compiles and runs with the switch
  off, including the C++ plane fallback. All but Plane off use `auto`.
  The base startup checker warned that both environment names were unknown.
  `nm` confirmed `fg_w3_slab`, `oxe_w3_neox` and `oxe_plane_scan` only in
  the on binary. For every response the harness checked the expected
  219,340,800 or 417,177,600 byte read-only shared temporary mapping for
  `auto` and its absence for `off`. A mapping proves setup, while individual
  full-logit calls can still take the exhaustive path.

### MiniCPM5-15B-A2.5B

| Configuration | Prompt | PP tok/s | Decode tok/s | HTTP tok/s | Extra ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Plane off | Prose | 242.439 | 52.845 | 50.851 | 0.881 |
| Plane off | Fresh code | 666.891 | 91.508 | 69.003 | 0.920 |
| Plane off | Warm edit | 72.997 | 113.102 | 110.352 | 1.026 |
| Plane off | 2,112 | 646.548 | 55.268 | 14.627 | 1.119 |
| Plane off | 4,160 | 595.983 | 71.288 | 8.235 | 1.541 |
| Default | Prose | 239.867 | 55.829 | 53.581 | 1.076 |
| Default | Fresh code | 611.669 | 75.660 | 58.473 | 0.856 |
| Default | Warm edit | 74.450 | 86.635 | 85.058 | 0.755 |
| Default | 2,112 | 756.045 | 53.963 | 16.252 | 1.392 |
| Default | 4,160 | 577.609 | 38.471 | 7.309 | 1.868 |
| Runtime off | Prose | 234.289 | 56.639 | 54.280 | 0.807 |
| Runtime off | Fresh code | 592.696 | 72.247 | 56.020 | 0.921 |
| Runtime off | Warm edit | 72.782 | 89.114 | 87.394 | 1.014 |
| Runtime off | 2,112 | 723.001 | 53.989 | 15.753 | 1.011 |
| Runtime off | 4,160 | 583.097 | 43.121 | 7.520 | 1.420 |
| Build off | Prose | 223.968 | 54.892 | 52.570 | 1.099 |
| Build off | Fresh code | 581.244 | 68.450 | 53.486 | 0.826 |
| Build off | Warm edit | 73.890 | 78.013 | 76.715 | 0.926 |
| Build off | 2,112 | 686.612 | 49.923 | 14.843 | 1.152 |
| Build off | 4,160 | 621.461 | 35.314 | 7.615 | 1.581 |
| `:fast` | Prose | 169.151 | 70.442 | 65.535 | 1.139 |
| `:fast` | Fresh code | 583.071 | 57.066 | 46.296 | 1.064 |
| `:fast` | Warm edit | 69.296 | 82.044 | 80.514 | 1.005 |
| `:fast` | 2,112 | 664.997 | 54.266 | 14.857 | 1.287 |
| `:fast` | 4,160 | 647.419 | 23.229 | 7.046 | 1.766 |
| `:turbo` | Prose | 243.515 | 64.642 | 61.697 | 0.827 |
| `:turbo` | Fresh code | 310.667 | 85.992 | 51.890 | 0.896 |
| `:turbo` | Warm edit | 66.162 | 77.608 | 76.178 | 0.976 |
| `:turbo` | 2,112 | 680.560 | 48.283 | 14.604 | 1.312 |
| `:turbo` | 4,160 | 668.455 | 18.807 | 6.714 | 1.432 |

### Qwen4-35B-A3B

| Configuration | Prompt | PP tok/s | Decode tok/s | HTTP tok/s | Extra ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Plane off | Prose | 15.493 | 13.038 | 11.273 | 0.817 |
| Plane off | Fresh code | 77.369 | 24.102 | 12.959 | 0.807 |
| Plane off | Warm edit | 19.929 | 41.625 | 33.483 | 0.904 |
| Plane off | 5,504 | 230.643 | 19.012 | 2.382 | 1.475 |
| Default | Prose | 15.187 | 13.568 | 11.633 | 0.967 |
| Default | Fresh code | 89.420 | 22.595 | 13.311 | 0.812 |
| Default | Warm edit | 29.286 | 38.185 | 33.148 | 1.141 |
| Default | 5,504 | 250.504 | 12.600 | 2.396 | 1.689 |
| Runtime off | Prose | 15.938 | 13.802 | 11.886 | 0.767 |
| Runtime off | Fresh code | 95.717 | 21.940 | 13.438 | 0.751 |
| Runtime off | Warm edit | 31.149 | 49.314 | 41.634 | 0.950 |
| Runtime off | 5,504 | 263.387 | 26.072 | 2.779 | 1.820 |
| Build off | Prose | 15.621 | 14.772 | 12.560 | 1.008 |
| Build off | Fresh code | 94.204 | 15.739 | 10.772 | 0.809 |
| Build off | Warm edit | 24.177 | 44.050 | 36.338 | 1.049 |
| Build off | 5,504 | 267.919 | 20.460 | 2.740 | 1.680 |
| `:fast` | Prose | 15.671 | 13.529 | 11.656 | 1.013 |
| `:fast` | Fresh code | 100.839 | 18.639 | 12.342 | 0.855 |
| `:fast` | Warm edit | 24.276 | 40.011 | 33.568 | 0.874 |
| `:fast` | 5,504 | 257.951 | 17.653 | 2.598 | 1.822 |
| `:turbo` | Prose | 15.426 | 12.666 | 10.987 | 0.978 |
| `:turbo` | Fresh code | 86.400 | 20.952 | 12.551 | 0.788 |
| `:turbo` | Warm edit | 35.433 | 36.763 | 32.798 | 0.891 |
| `:turbo` | 5,504 | 272.683 | 27.378 | 2.881 | 1.709 |

For MiniCPM5, `:fast` led prose decode (70.442 tok/s) and `:turbo` led
fresh code among the three default-plane modes (85.992 tok/s). The
default strict run led the warm edit (86.635 tok/s). For Qwen4, `:fast`
led the warm edit among those modes (40.011 tok/s). Both models changed
their prose tokens in each relaxed mode. The fast and turbo code
outputs happened to match strict on these two examples per model.
This small set cannot establish general output quality.

### Process memory and idle cost

Placement reports MiniCPM5 staging-window slots or Qwen4 minimum resident
experts per layer. Automatic sizing varied across starts.
Peak is Linux `VmHWM` over the entire server lifetime through the idle
sample, including startup and all five or four requests. It counts process
RSS and excludes separate system and device allocations. The process
tick counter is user plus system CPU time over five seconds after one
second to settle, at 100 Hz.

| Model | Configuration | Placement | Peak GiB | Ticks | Idle CPU |
| --- | --- | ---: | ---: | ---: | ---: |
| MiniCPM5 | Plane off | 56 | 11.6605 | 0 | 0.000% |
| MiniCPM5 | Default | 64 | 11.8568 | 0 | 0.000% |
| MiniCPM5 | Runtime off | 80 | 11.8820 | 0 | 0.000% |
| MiniCPM5 | Build off | 64 | 11.8190 | 0 | 0.000% |
| MiniCPM5 | `:fast` | 72 | 11.8403 | 0 | 0.000% |
| MiniCPM5 | `:turbo` | 64 | 11.8452 | 0 | 0.000% |
| Qwen4 | Plane off | 221/256 | 18.8096 | 2 | 0.400% |
| Qwen4 | Default | 235/256 | 19.8123 | 1 | 0.200% |
| Qwen4 | Runtime off | 238/256 | 20.0597 | 0 | 0.000% |
| Qwen4 | Build off | 239/256 | 20.2119 | 2 | 0.400% |
| Qwen4 | `:fast` | 239/256 | 20.1771 | 2 | 0.400% |
| Qwen4 | `:turbo` | 239/256 | 20.2622 | 2 | 0.400% |

### Strict token audit

The SHA-256 input is the ordered sequence of returned unsigned 32-bit
token IDs in little-endian format. Checks compare like prompt, model and
accelerator policy, with Default as reference. A matching token hash
does not test full logits. The Triple study below has a separate
full-logit reference.

| Model | Prefill | Strict comparison | Matches | Different outputs |
| --- | --- | --- | ---: | --- |
| MiniCPM5 | Device | Plane off | 3/5 | 2,112 and 4,160 |
| MiniCPM5 | Device | Runtime off | 3/5 | 2,112 and 4,160 |
| MiniCPM5 | Device | Build off | 5/5 | None |
| MiniCPM5 | Device repeat | Default | 5/5 | None |
| MiniCPM5 | CPU | Plane off | 5/5 | None |
| MiniCPM5 | CPU | Runtime off | 5/5 | None |
| MiniCPM5 | CPU | Build off | 5/5 | None |
| Qwen4 | Device | Plane off | 4/4 | None |
| Qwen4 | Device | Runtime off | 3/4 | 5,504 |
| Qwen4 | Device | Build off | 4/4 | None |
| Qwen4 | Device repeat | Default | 4/4 | None |
| Qwen4 | CPU | Plane off | 4/4 | None |
| Qwen4 | CPU | Runtime off | 4/4 | None |
| Qwen4 | CPU | Build off | 4/4 | None |

| Model | Prompt | Strict SHA-256 shared by both builds |
| --- | --- | --- |
| MiniCPM5 | prose | `8c8d2afaf70de7432c0f02ecf800d9924b92f6addd332fbcf474839780c20200` |
| MiniCPM5 | fresh | `f899b802e666758816553c48dd2660ffb2f8a6a4a2df6f9a107daf2ac975543f` |
| MiniCPM5 | warm | `8f39f9c17763da403e742980c0329a1c1c88d51cb1a979edaac19ad7218363e4` |
| MiniCPM5 | 2112 | `c662667bc501a08cc56f5c1af17817abcd346009b30915152d908ac69dc70ac9` |
| MiniCPM5 | 4160 | `3215a513fa3d894c9f53b64c679bef4b65c4a7a5bb56a3b311117eb940693c8d` |
| Qwen4 | prose | `434eed19d81a9f0a6ae65ffbac67dcdfacb5976075c9d5752e12ee222fca8fa5` |
| Qwen4 | fresh | `72da7476c1afec2e187d9e5b2898e6fa24e74168e38ef683fd55cefa81957925` |
| Qwen4 | warm | `4504589d32615cfbad2eaffeae444ec00d32bb8b94579c5e211e2c47e38496ea` |
| Qwen4 | 5504 | `26601e6e6c5acf38d2e9e52d598e2e81be6861a9f653b12d1175e75af569963d` |

Fresh starts of the default device build reproduced all nine primary
hashes. The runtime bypass runs differed on the long outputs on both
models. Both long MiniCPM5 outputs also differed with the plane policy
set to `off`. All short
strict requests matched. The tables retain the timing of mismatching
requests, whose differing token streams can also change draft acceptance
and throughput.

The timing runs did not hold device placement constant. For example,
the two MiniCPM5 build variants and the repeat all obtained 64 staging
slots. Plane off obtained 56 and Runtime off 80. During an earlier
setup check with compilation still active, the default MiniCPM5 server
obtained 56 slots and gave these additional hashes. The setup check
is excluded from the timing tables and pass counts.

| Setup check | Output SHA-256 |
| --- | --- |
| 2,112 | `368dc90215f9dda3ab15a7c43562adafeb8faa33bfcc371d0814bb5139a0e362` |
| 4,160 | `755395b08215c81b57a02fba975e78df0b498dcfadeeb4e0c3816c731d0a4f9b` |

A different output with the same default settings is evidence against
attributing all variation to a switch. The measurements do not isolate
a root cause. A further device investigation should compare the first
diverging row under fixed placement before signing off on strict parity.

### CPU-only head comparison

As a control, the same release servers ran with device prefill, Vulkan
attention and verification, NPU drafting and triple lookahead disabled.
The prompt order, aliases, lengths and companion drafts stayed fixed.
Each row compares the assembly-on server with only the plane switch
changed. All nine CPU pairs matched. Both assembly-bypass comparisons also
matched all nine CPU cases apiece. CPU and device-prefill outputs use separate
references because the two paths can produce different logits.

| CPU model | Prompt | Off decode tok/s | Auto decode tok/s | Off HTTP tok/s | Auto HTTP tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| MiniCPM5 | prose | 53.430 | 57.647 | 51.392 | 55.216 |
| MiniCPM5 | fresh | 90.316 | 57.153 | 61.180 | 43.202 |
| MiniCPM5 | warm | 87.206 | 87.392 | 80.686 | 80.223 |
| MiniCPM5 | 2112 | 56.506 | 38.644 | 9.102 | 7.460 |
| MiniCPM5 | 4160 | 46.443 | 51.056 | 3.851 | 3.985 |
| Qwen4 | prose | 11.900 | 14.852 | 10.518 | 12.730 |
| Qwen4 | fresh | 32.428 | 28.003 | 18.247 | 17.234 |
| Qwen4 | warm | 82.235 | 58.319 | 67.546 | 49.285 |
| Qwen4 | 5504 | 33.207 | 32.026 | 1.475 | 2.754 |

The CPU controls peaked at 12.1688 GiB for MiniCPM5 and 23.3966 GiB
for Qwen4. All four Qwen4 CPU processes could fit 256/256 experts per
layer. The device-default and CPU-default hashes differed on the three
long prompts and matched on the six short prompts. The 27/27 CPU
comparisons establish within-path parity on these inputs only.


## Triple silicon · 10+2

The standalone lab used CPU cores 0–9, with the FastRPC submitter on 10
and Vulkan submitter on 11. The worker pin checks and live thread masks
confirmed the placement. Driver and I/O threads also existed. The lab's
`x-elite` feature keeps the original 6+2 configuration available by default.

The first sweep reached the Qwen4 head and failed to map another 128 MiB
FastRPC buffer. A 96 MiB weight chunk rounds up to that mapping size.
The lab now caps the 10+2 sweep at 64 MiB per chunk. A fresh sweep ran
all ten cases, including the full 248,320-row head, with 512,532,480 bytes
of Qwen4 HMX weights and 557,846,528 allocated DMA bytes. The 768 MiB
budget stayed in place. Only the completed sweep is tabulated. The initial
allocation failure and adjustment concern the projection sweep alone.
Strict decode uses its own 48 MiB index budget and 32 MiB chunk cap.

### Three simultaneous jobs

C is an Oryon quantization and tiled projection, N a separate Hexagon
W8A8 projection of the same tensor, and G a synchronous Vulkan attention
call for the final M positions of a KV buffer. The inputs use seed 42.
Query jobs use `blk.3.attn_q.weight`, head jobs `output.weight`.
MiniCPM5 uses F16 attention at D128, Qwen4 Q8_0 at D256. The KV sizes
describe attention inputs. The sweep excludes building a model prefix.

Wall times in µs are medians of 21 rotating-mask rounds after four warmups.
Gain is (C + N + G) / together, using the three standalone medians.
Common is the median intersection of the three host call intervals.
It includes staging, dispatch and driver waits. Hardware occupancy was
not measured. Each shape recorded 100 DSP calls across masks and warmups.

| Model and tensor | M | KV | C | N | G | Together | Common | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5 query | 32 | 1024 | 236.26 | 505.13 | 993.38 | 709.98 | 308.82 | 2.443× |
| MiniCPM5 query | 8 | 4096 | 477.58 | 480.81 | 3,166.78 | 3,059.37 | 462.99 | 1.348× |
| MiniCPM5 query | 16 | 4096 | 526.90 | 537.53 | 3,368.92 | 3,468.98 | 499.87 | 1.278× |
| MiniCPM5 query | 16 | 16384 | 648.47 | 649.10 | 12,172.96 | 12,443.75 | 442.52 | 1.083× |
| MiniCPM5 head | 16 | 16384 | 4,619.19 | 14,390.72 | 12,248.48 | 15,410.25 | 5,347.77 | 2.028× |
| Qwen4 query | 32 | 1024 | 361.48 | 938.28 | 1,752.53 | 1,599.20 | 659.67 | 1.909× |
| Qwen4 query | 8 | 4096 | 622.95 | 858.17 | 2,997.18 | 3,204.33 | 664.36 | 1.398× |
| Qwen4 query | 16 | 4096 | 549.09 | 868.17 | 2,915.09 | 3,242.19 | 702.85 | 1.336× |
| Qwen4 query | 16 | 16384 | 688.89 | 908.80 | 10,015.76 | 10,837.89 | 817.70 | 1.072× |
| Qwen4 head | 16 | 16384 | 7,658.61 | 28,129.73 | 16,901.15 | 28,549.54 | 8,833.25 | 1.846× |

The maximum overlap gain was **2.443×** for the MiniCPM5 query at M=32,
KV=1024. The two head cases saved 15.848 and 24.140 ms versus summed
standalone calls. The accelerator arithmetic differed from CPU arithmetic.
For example the Qwen4 HMX head agreed on 15/16 winners and only
13/3,973,120 logit bit patterns. Neither accelerator supplies target logits
in the following strict experiment.

### Greedy decode and bit-level audit

Each case used a 512-position context, 256 prompt tokens, 64 outputs
and a restored post-prefill snapshot. The eight-token color sequence in
[the lab](../../crates/triple/src/strict.rs) repeats 32 times. Conflict
changes token 16 so the first matching suffix has a stale continuation.
Oryon verifies the proposals and owns all target state. Hexagon proposes
the first eight tokens, Adreno the next eight. The next proposal overlaps
the current verification. Only the accepted contiguous prefix is committed.

Times below are median µs for 64 outputs across five rotated timed runs
following one audited run per mode. They exclude loading, prefill, snapshot
restore, device setup (51.5–52.4 ms) and diagnostic copies. Step is plain
one-token CPU decode. First and Last use CPU-only suffix lookup with
16-lane verification. N16 uses only the Hexagon drafter. Common sums
three-way host intersections during verification within each decode, then
takes the median over the five runs.

| Fixture | Step | First | Last | N16 | Triple | Common | Triple tok/s | Step / Triple | Last / Triple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MiniCPM5 repeat | 1,112,154.87 | 251,339.28 | 244,386.86 | 248,110.01 | 269,348.65 | 492.68 | 237.610 | 4.129× | 0.907× |
| MiniCPM5 conflict | 1,097,757.15 | 497,858.60 | 247,830.72 | 585,653.10 | 310,409.01 | 499.09 | 206.180 | 3.536× | 0.798× |
| Qwen4 repeat | 2,302,829.62 | 469,797.17 | 420,834.95 | 389,707.97 | 423,382.45 | 542.68 | 151.164 | 5.439× | 0.994× |

**CPU last-match was faster on all three fixtures.** The largest improvement
over Step came from verifying multiple tokens together. Comparing against
Last removes much of that advantage. On the conflict, Triple beat N16
by 1.887× and First by 1.604×. These short repetitive fixtures do not
establish a gain over the production DSpark or DFlash2 server.

| Audited Triple vs Step | Generated IDs matched | f32 logit pairs at 0 ULP | Max absolute error |
| --- | ---: | ---: | ---: |
| MiniCPM5 repeat | 64/64 | 8,355,840 / 8,355,840 | 0 |
| MiniCPM5 conflict | 64/64 | 8,355,840 / 8,355,840 | 0 |
| Qwen4 repeat | 64/64 | 15,892,480 / 15,892,480 | 0 |

The audit compared all vocabulary entries after each committed input,
including the final next-token row. **32,604,160/32,604,160** Triple
comparisons were bit-identical. Counting all six alternatives against
Step (First, Last, N8, N16, Triple and forced rejection) gives
195,624,960 comparisons against those same reference rows. Forced
rejection corrupted proposal lane 3 and exercised short commit, stale
lookahead discard and the partial final block. Token equality was checked
again in every timed run. This audit covers strict greedy CPU targets only.


## Reproduction

Use the report checkout with the installed FastRPC ABI, the production
ggml CPU archive, the two model directories and a compatible private
v73 DSP installation. See [device setup](../../README.md) and the
[standalone lab](TRIPLE-SILICON-EXECUTION.md). Adapt local paths. The
model offsets below apply only to the fingerprinted files. Run serially
on an idle machine. Port 18372 is separate from the installed service.

```bash
set -eu
d=$(mktemp -d)
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export OXN_ATTENDED=1 DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/freedreno_icd.json
scope=(systemd-run --user --scope -p MemorySwapMax=0)
root=/var/lib/local-ai-models
a="$root/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
b="$root/Qwen4-35B-A3B-UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
cargo build --release --locked -p oxe-cli -p server --bin oxe --bin oxe-server --features server/flash
for mode in on off; do
    OXE_ASM_KERNELS=$mode cargo build --release --locked -p server --features flash-npu-device
    cp target/release/oxe-server "$d/oxe-server-$mode"
done
manifest=crates/triple/Cargo.toml
cargo build --release --locked --manifest-path "$manifest" --features x-elite
cargo test --locked --release --manifest-path "$manifest" --features x-elite
bin=crates/triple/target/release/triple

"${scope[@]}" python3 tools/tsunami4/wave3.py
"${scope[@]}" python3 tools/tsunami4/wave3.py --full
"${scope[@]}" python3 tools/tsunami4/plane_survival.py
"${scope[@]}" python3 tools/tsunami4/plane_survival.py --production
"${scope[@]}" python3 tools/tsunami4/plane_survival.py --bench --workers 12 --count 30

(
    export OXE_TRIPLE_SILICON=1 OXE_VK_ATTN=0 OXE_VK_VERIFY=0 OXE_VK_ZEROCOPY=0
    export OXE_VK_QSA=0 OXE_PREWARM=0
    run=("${scope[@]}" taskset -c 0-9 "$bin")
    "${run[@]}" head-mini "$a" "$d/a"
    "${run[@]}" head-qwen "$b" "$d/b"
    replay=("${scope[@]}" python3 tools/tsunami4/plane_survival.py --bench --workers 12 --count 31 --width 2048)
    "${replay[@]}" --model "$a" --offset 5150240 --rows 130560 --hidden "$d/a/hidden.f32" --csv "$d/a.csv"
    "${replay[@]}" --model "$b" --offset 21952266336 --rows 248320 --hidden "$d/b/hidden.f32" --csv "$d/b.csv"
    "${run[@]}" "$a" "$b"
    "${run[@]}" decode "$a"
    "${run[@]}" conflict "$a"
    "${run[@]}" qwen "$b"
)

for model in mini qwen; do
    run=("${scope[@]}" python3 tools/lab/wave3_http.py "$model")
    on="$d/oxe-server-on"
    "${run[@]}" "$on" "$d/http" --plane off
    "${run[@]}" "$on" "$d/http"
    "${run[@]}" "$on" "$d/http" --asm runtime-off
    "${run[@]}" "$d/oxe-server-off" "$d/http" --asm off
    "${run[@]}" "$on" "$d/http" --mode fast
    "${run[@]}" "$on" "$d/http" --mode turbo
done
```

For the QSA timing test, build each mode with
`OXE_ASM_KERNELS=$mode cargo test --locked --no-run -p qwen4exp --lib`,
save each printed test executable separately, then run it in the same
no-swap scope under `taskset -c 4` with its matching runtime setting and
`--ignored --nocapture qsa_shared_scan::tests::prefix_microbench`.

For the repeat series, run the default command again using `"$d/repeat"`.
For the CPU series, repeat the first four HTTP commands per model with
`--cpu` and `"$d/cpu"`. Redirect each command's JSON lines to a separate
file. The [harness](../../tools/lab/wave3_http.py) sends SIGTERM to its
own process and waits for exit. The standalone tests return normally.
The regular user service stayed up throughout.

## Service and verification

After the last benchmark, the original `oxe.service` supervisor remained
active and running with zero restarts, one process and `MemorySwapMax=0`.
`GET /health` returned `status=ok`, two configured models and no loaded
model. Over 10.001159544 s its process ticks and cgroup `usage_usec`
both increased by zero, **0.000% CPU**. This measures the unloaded user
service. The separate loaded servers' idle samples are reported above.
No FastRPC process received SIGKILL.

Both the default and `x-elite` standalone lab test suites passed (3/3 each).
The environment documentation test passed (2/2).
