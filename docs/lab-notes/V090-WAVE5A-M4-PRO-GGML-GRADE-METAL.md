# Wave 5A · Qwen4 Metal projection and host costs on M4 Pro

16 December 2026 · [Measurements and hashes](V090-WAVE5A-M4-PRO-GGML-GRADE-METAL.json) · [Implementation](https://github.com/oxstack/oxe/commit/350ffde5a5bd7ef98ed58124652310c0cabbf662) · [Wave 4A](V090-WAVE4A-M4-PRO-BANDWIDTH-BREAKER.md) · [Wave 3A](V090-WAVE3A-M4-PRO-METAL-CEILING.md)

**Keep the Metal step opt-in.** At T4, GPU time fell from 38.23 to 32.54 ms and wall time fell from 47.00 to 35.40 ms. The release server reached 51.45 tok/s on prose and 48.63 on warm edit. Neither clears the requested thresholds or the same-build default. The checkpoint timings do not establish a winning production width.

## Delivered throughput

| Median tok/s | 3A step | 4A step | 4A default / gate | 5A step | 5A default |
|---|---:|---:|---:|---:|---:|
| Prose, 44 → 128 | 41.76 | 41.50 | 68.11 | 51.45 | 72.49 |
| Warm edit, 985 cached → 192 | 82.95 | 80.77 | 162.27 | 48.63 | 148.42 |
| Warm prefill, 4096 → 1 | 673.82 | 688.39 | 686.22 | 661.12 | 685.71 |

Apple M4 Pro, 16 GPU cores, 48 GiB, macOS 27.2.1 arm64, Rust 1.100.1 release Flash server. Qwen4-35B-A3B-UD-Q4_K_S, all R4 experts resident, Q8 K/V, strict greedy, context 18,432, ubatch 2048, eight decode and eight batch threads. Native MTP depth three and SAM were enabled for both throughput policies. Only the candidate set `OXE_METAL_QWEN_STEP=1`. The historical 4A columns come from the prior lab note.

Each policy used three fresh processes and isolated caches. Requests ran in order of 4K, 16K, prose, code, edit, warm edit and a separate seeded sample. Only warm edit reused prompt KV. The 4K prefill median uses the last three of four uncached 4096 → 1 requests in a separate process. Prefill code is unchanged. The first generated token comes from prefill. Reported decode rates use server timings. Profiling was off. A short diagnostic link overlapped the start of the third step process.

### Warm-edit comparability

The historical 4A benchmark preceded the [native copy policy change](https://github.com/oxstack/oxe/commit/66c8a15183ff0feeda9fd3d04740252938bd6f5c). The integrated base for this branch already includes that change. In 5A the complete speculative series logged only widths 1–4. Each warm edit accepted 84 of 108 drafts. The earlier profiled edit reached width 25 and accepted 179 of 189. Both reused 985 prompt tokens. KV reuse alone does not imply long accepted draft chains.

The same-build default accepted 172/176, 174/178 and 173/177 drafts in the three warm edits. It produced the same warm-edit token IDs as the step. That comparison includes differences in draft selection and verification.

A shorter control held the Rust server object fixed and relinked the 4A Metal encoder and shaders. Three fresh processes per variant ran prose, edit and warm edit, alternating in order 4A, 5A, 5A, 4A, 4A, 5A. Each used isolated caches. In this sequence 4A reached **38.94 tok/s** on warm edit (83/109 drafts accepted each time) and 5A reached **48.27 tok/s** (84/108 each time). The earlier kernels also failed to reproduce the historical long chains on this host policy. This control changes the request schedule relative to the main table and does not isolate the cause of the policy difference.

## Isolated packed-weight throughput

| GB/s | T1 · 3A | 4A | 5A | ggml | T4 · 3A | 4A | 5A | ggml | T8 · 3A | 4A | 5A | ggml |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 | 232.3 | 228.8 | 230.4 | 213.6 | 189.9 | 186.8 | 217.8 | 218.3 | 106.2 | 105.6 | 116.5 | 219.1 |
| Q4_K | 59.8 | 59.8 | 129.5 | 213.3 | 33.7 | 33.5 | 87.9 | 121.7 | 20.6 | 20.6 | 46.5 | 121.4 |
| Q5_K | 62.4 | 62.5 | 121.2 | 152.0 | 37.4 | 37.3 | 89.6 | 130.6 | 23.7 | 23.7 | 47.1 | 133.4 |
| Q6_K | 109.5 | 110.2 | 199.7 | 212.8 | 55.4 | 55.4 | 154.2 | 155.7 | 32.2 | 32.2 | 81.5 | 157.5 |
| IQ4_NL | 83.1 | 83.2 | 82.9 | 201.6 | 39.2 | 39.2 | 39.2 | 133.8 | 22.4 | 22.4 | 22.4 | 135.7 |
| Q4_0 | 94.7 | 94.5 | 94.7 | 227.3 | 41.7 | 41.6 | 41.6 | 157.1 | 23.2 | 23.2 | 23.2 | 155.3 |
| Shared gate/up | — | 123.5 | 122.1 | — | — | 89.1 | 93.0 | — | — | 70.6 | 46.7 | — |
| Q4_K gate/up | 82.2 | 90.3 | 87.1 | — | 64.4 | 63.8 | 71.7 | — | 32.6 | 32.7 | 44.7 | — |
| R4 gate/up | 89.4 | 109.8 | 113.9 | — | 65.1 | 65.0 | 86.8 | — | 35.5 | 35.9 | 47.7 | — |
| Q5_K down | 79.5 | 90.1 | 85.5 | — | 62.0 | 61.9 | 68.4 | — | 32.1 | 32.7 | 36.8 | — |
| Q6_K vocabulary | 184.0 | 184.0 | 233.7 | — | 132.6 | 132.6 | 170.0 | — | 83.6 | 83.5 | 83.1 | — |

Decimal GB/s. The first six rows use a 2048 → 8192 projection. The last row uses all 248,320 outputs. Each step run streams distinct synthetic matrices filled with 0x21 over about 400 MB, discards two warmups and reports the median of seven GPU command times. Each logical weight is counted once, including when multiple tiles read it. These rates do not measure physical DRAM traffic. The ggml column uses synchronized graph wall time with [llama.cpp a4b2f3b](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea). The timing scopes and packed layouts differ.

3A is a new run of [58817ff](https://github.com/oxstack/oxe/commit/58817ffad293ae60a4aa4e15f1fbd216fedbcf7b) with the 4A harness, omitting unavailable kernels. 4A uses its published samples. Both older columns use the same single-output lab reader for K formats in the first six rows. 5A uses the tiled step projection there. Q4_K and Q5_K dense projections are lab instantiations. The live graph uses Q8_0 and BF16 projections, a Q6_K head, Q4_K or R4 gate/up and Q5_K down. Q4_0 and IQ4_NL are comparison probes. Routed probes give each of eight experts all tokens. Production fuses the width-one down reduction with combine. A dash indicates no equivalent measurement.

### Kernel choices

* The [MIT ggml-metal implementation](https://github.com/ggml-org/llama.cpp/blob/a4b2f3b199bf8aef260b04c13ddddad32225a0ea/ggml/src/ggml-metal/kernels/mul_mv.metal) informed the experiments with register tiles and packed loads. Its Q4_K vector kernel partitions several blocks across lanes. This implementation uses oxe's existing R8 and R4 unpackers and original Metal code. Each lane visits two adjacent four-code vectors per K block, with 32 lanes covering 256 weights. The lane order is identical across widths. Half rounding at unpack and FP32 accumulation are retained. The change in addition order requires a new opt-in state identity, `:step-v2`.
* Q8_0 already shared each decoded vector across columns in 4A. The experiment varied output channels, token tile size and grid order. The selected schedule puts token tiles on the fast grid axis. Q8_0 uses four outputs per group or one for narrow projections. Q6_K uses eight outputs at one or two columns and four at four columns. The down and injection projections of each hyperconnection share a dispatch with their pointwise functions. The shared expert still fuses gate, up and activation.
* Routed experts specialize one, two, four or eight routes. Partial tiles repeat a valid input for unused lanes and suppress stores. A tile of eight replaces two loads of four when all eight tokens select that expert. The live router often supplies fewer tokens per expert.
* At T8 the single eight-column tile reached 105.6 GB/s on Q8_0 versus 116.5 with two tiles of four. On the full Q6_K head the corresponding values were 79.1 and 83.1. The eight-column variant did win the lab-only Q4_K and Q5_K projections at 51.1 and 57.5. In the first live trial the full-width T25 head took 49.97 ms, up from 33.23 on the instrumented 4A build. Four-column tiles brought it to 20.93 ms.

Several gaps remain. At T8 the isolated shared gate/up probe fell from 70.6 to 46.7 GB/s despite a shorter live shared interval. The T8 vocabulary head was flat. Router and PLE intervals increased. The isolated T4 Q8_0 and Q6_K rates came within 1% of ggml, but this did not carry over to T8 or to routed work.

## GPU stage and host timings

| ms | T1 · 3A | 4A | 5A | T4 · 3A | 4A | 5A | T8 · 3A | 4A | 5A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU command buffer | 28.756 | 27.554 | 24.038 | 39.430 | 38.228 | 32.536 | 64.799 | 64.364 | 54.304 |
| Wall including GPU | 30.905 | 29.476 | 25.924 | 48.547 | 47.001 | 35.403 | 73.700 | 73.142 | 57.221 |
| Wall less GPU | 2.064 | 1.941 | 1.873 | 9.102 | 8.824 | 2.870 | 9.061 | 8.808 | 2.922 |
| Embedding gather | 0.042 | 0.038 | 0.034 | 0.043 | 0.047 | 0.046 | 0.072 | 0.069 | 0.063 |
| Dense | 10.074 | 9.851 | 9.169 | 10.686 | 10.468 | 9.614 | 19.811 | 19.852 | 17.595 |
| Hyperconnections | 6.693 | 6.272 | 3.921 | 9.481 | 8.876 | 4.908 | 13.180 | 12.819 | 9.391 |
| PLE | 0.242 | 0.221 | 0.211 | 0.279 | 0.276 | 0.383 | 0.493 | 0.500 | 0.677 |
| GDN | 1.032 | 0.993 | 0.983 | 0.963 | 0.947 | 0.951 | 1.227 | 1.208 | 1.251 |
| QSA | 1.550 | 1.534 | 1.503 | 1.504 | 1.499 | 1.414 | 1.620 | 1.606 | 1.469 |
| Router and compaction | 0.981 | 1.432 | 1.383 | 0.941 | 1.227 | 1.741 | 1.175 | 2.328 | 2.875 |
| Routed gate/up | 5.463 | 4.758 | 4.678 | 9.746 | 9.348 | 8.509 | 17.883 | 17.017 | 12.954 |
| Routed down and combine | 3.257 | 3.251 | 3.147 | 5.635 | 5.431 | 5.212 | 9.865 | 9.612 | 8.059 |
| Shared | 5.342 | 1.398 | 1.378 | 9.710 | 5.305 | 2.127 | 17.069 | 12.249 | 8.431 |
| Q6_K head | 2.318 | 2.282 | 1.798 | 3.167 | 3.139 | 2.454 | 4.982 | 4.982 | 5.014 |
| Argmax | 0.290 | 0.289 | 0.281 | 0.270 | 0.253 | 0.238 | 0.246 | 0.224 | 0.220 |

The fixed checkpoint uses prompt IDs 42–195 and continuation 196–220. The split path samples encoder boundaries. Stage intervals include waits and may overlap, so adding them overstates command time. GPU time comes from the command buffer. The 3A and 4A stage medians are historical. Compilation overlapped diagnostic runs. The release throughput runs used separate processes.

| Width | Encoder | History | State | Cache | Other encoding | Submit + wait less GPU | Wall less GPU | GPU | Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4A split | 0.000 | 0.000 | 0.001 | 1.249 | 0.641 | 1.891 | 26.882 | 28.761 |
| 1 | 5A split | 0.000 | 0.000 | 0.001 | 1.205 | 0.667 | 1.873 | 24.038 | 25.924 |
| 1 | 5A concurrent | 0.000 | 0.000 | 0.001 | 0.556 | 0.670 | 1.229 | 23.686 | 25.037 |
| 4 | 4A split | 5.904 | 0.989 | 0.006 | 1.214 | 0.591 | 8.716 | 38.056 | 46.788 |
| 4 | 5A split | 0.143 | 0.967 | 0.007 | 1.208 | 0.547 | 2.870 | 32.536 | 35.403 |
| 4 | 5A concurrent | 0.142 | 0.933 | 0.005 | 0.438 | 0.563 | 2.076 | 33.541 | 35.664 |
| 8 | 4A split | 6.251 | 1.001 | 0.007 | 1.307 | 0.672 | 9.240 | 64.412 | 73.563 |
| 8 | 5A split | 0.141 | 0.970 | 0.006 | 1.215 | 0.569 | 2.922 | 54.304 | 57.221 |
| 8 | 5A concurrent | 0.136 | 0.936 | 0.005 | 0.446 | 0.571 | 2.108 | 55.005 | 57.133 |
| 25 | 4A split | 5.747 | 1.560 | 0.008 | 1.219 | 0.630 | 9.194 | 192.312 | 201.750 |
| 25 | 5A split | 0.146 | 1.051 | 0.007 | 1.306 | 0.621 | 3.119 | 173.281 | 176.400 |
| 25 | 5A concurrent | 0.145 | 0.989 | 0.006 | 0.665 | 0.650 | 2.440 | 172.957 | 175.405 |

All entries are milliseconds. The host table uses a fresh instrumented 4A run. The split 5A run uses the same timers. The concurrent 5A driver keeps the normal single encoder and barriers, measuring only host intervals and command timestamps. Each column is a separate median. Width one uses 24 successive resident calls. Widths four, eight and 25 use the first verification after restoring the prompt, repeated six times with the first discarded. Embedding gather precedes the wall timer. Cache includes view setup and tail import. Other encoding includes setup, pipeline selection and endEncoding. Submit and wait less GPU covers commit through completion after subtracting command execution.

The jump at T4 and T8 mainly came from **restored histories**. There are 8192 × (9 + 30 × 3) = 811,008 floats. The transpose took roughly 6 ms with `MTLBuffer.contents` resolved inside that loop. Hoisting the pointer brought the transpose to about 0.14 ms. Export and recurrent replay also resolve pointers outside the loops. Copying 60 MiB of recurrent state still takes about 1 ms after a restore. A live bank skips both imports. The timer stops before the caller consumes shared logits. Full vocabulary logits remain available for verification, replay and sampling.

The concurrent encoder reduced T4 and T8 encoding overhead by about 0.77 ms relative to the split profile. Wall less GPU was 1.23 ms for live T1 and 2.08 / 2.11 ms for restored T4 / T8. The latter two remain above the 1.5 ms goal. These timings do not measure a width-only penalty because the bank state differs.

## Strict checks and resources

Plain and speculative Metal matched **18/18** greedy requests and **3/3** cold replays on both token-ID and UTF-8 SHA-256. The cold requests used a 154-token prompt and 48 output tokens. The prose and code outputs changed across revisions. Cache identities are distinct. The live checkpoint test exercised widths 1–25, checking full logits against sequential execution and recurrent bytes and next logits after rewind against direct partial commit. Both diagnostic drivers and the release test passed.

Idle CPU was 0.00% in each speculative run over three seconds after two seconds of settling. Peak process RSS was 18.54, 18.98 and 18.06 GiB. RSS changed by +0.25 MiB over the last ten of 14 repeated uncached 44 → 12 requests, with 105–107 Mach ports. Process RSS excludes some GPU allocations.

All 46 targeted Qwen4 server tests passed. Model-free Metal tests matched singleton and tiled Q4_K, R4 and Q5_K routes, ten fused hyperconnection and shared widths, 25 recurrent widths, seven QSA contexts and three shrinking grids. Rust 1.100.1 formatting, workspace Clippy with warnings denied, both environment tests and the source scan passed.

The teacher-forced comparison uses the [independent FP32 and llama.cpp Metal procedure](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md), a 5548-token prompt and 64 rows of 248,320 finite logits, one prefill row and 63 incremental rows. KL is reference to step in nats. The CPU follower is a diagnostic. Plain versus speculative parity uses the same Metal backend.

| Reference | Top-1 | Mean KL | Maximum absolute error |
|---|---:|---:|---:|
| Independent FP32 | 63/64 | 0.00310809 | 4.347700 |
| llama.cpp Metal | 64/64 | 0.00200407 | 3.388228 |

## Reproduction

Use the [4A build and fixture instructions](V090-WAVE4A-M4-PRO-BANDWIDTH-BREAKER.md#reproduction) with the 5A tree and a fully resident model. Set `OXE_METAL=auto` and `OXE_METAL_QWEN_STEP=1` before startup for the candidate. Unset the step flag for the matched default. Disable speculation for the plain oracle. Use `OXE_METAL_STEP_PROFILE=1` only for the diagnostic run. Pair each `metal_step_host_ms` line with the following `metal_step_ms` line.

```sh
bash crates/qwen4exp/tests/metal_step.sh
OXE_METAL=auto OXE_METAL_QWEN_STEP=1 OMP_NUM_THREADS=8 KMP_BLOCKTIME=0 \
cargo +1.100.1 test --locked --release -p server --lib --features flash \
  native_metal_window_rejection_replays_full_logits -- --ignored --nocapture
clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal \
  -iquote "$STEP_OUT" tools/lab/macos/qwen_step.mm -o "$TMPDIR/qwen_step"
"$TMPDIR/qwen_step"
"$TMPDIR/qwen_step" --tile8
```

The original 4A base `aa73ec38` and the restacked `07a8a8e9` have identical Git trees. The implementation tree also matched before and after restacking.

The diagnostic driver repeated `fg_metal_step` before accepting the bank at position 154, retaining the sixth result. The concurrent timing variant omitted encoder splits and counter samples, retaining the host timers. The ordinary checkpoint test runs without those driver changes. Input files, weights, logits, raw server logs and machine paths are excluded from the evidence.
