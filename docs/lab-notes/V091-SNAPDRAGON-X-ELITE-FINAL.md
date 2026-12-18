# Snapdragon X Elite · v0.9.1 release blocked by Qwen4 warm edit

**SIGABRT on the first timed server.** After the cold edit completed, repeating its 985 input tokens with prompt caching enabled disconnected the client before a response. The server emitted this exact assertion twice.

```text
/home/oscar/y091-301710/crates/qwen4exp/csrc/flash_graph.cpp:3281: GGML_ASSERT(act_cnt[t] < Qwen4VerifyUnionTls::MAX_LANE_BLK) failed
/home/oscar/y091-301710/crates/qwen4exp/csrc/flash_graph.cpp:3281: GGML_ASSERT(act_cnt[t] < Qwen4VerifyUnionTls::MAX_LANE_BLK) failed
```

Linux recorded signal 6 (`SI_TKILL`) for PID 1412362. Python reported the child return code `-6`, equivalent to shell status `134`. The harness exited 1. The client reported `http.client.RemoteDisconnected: Remote end closed connection without response`. The scope recorded 0 B peak swap. No idle measurement was possible.

## Aborting worker from the system crash record

```text
Signal: 6 (ABRT) si_code: SI_TKILL
Stack trace of thread 1416356:
#0  0x0000ea962359a848 n/a (libc.so.6 + 0x8a848)
#1  0x0000ea9623547af8 raise (libc.so.6 + 0x37af8)
#2  0x0000ea9623532630 abort (libc.so.6 + 0x22630)
#3  0x0000b5bea046a214 ggml_abort (oxe-server + 0xa5a214)
#4  0x0000b5bea05622f4 qwen4_attention_verify_union (oxe-server + 0xb522f4)
#5  0x0000b5bea056834c qwen4_attention_impl (oxe-server + 0xb5834c)
#6  0x0000b5bea04e134c ex_forward (oxe-server + 0xad134c)
#7  0x0000b5bea01c47d8 _RINvNtNtCsjPaSTdtKURI_3std3sys9backtrace28___rust_begin_short_backtraceNCNvMs3_Cs8X5OFP5DyTI_5schedNtB1f_4Pool5starts0_0uEB1f_ (oxe-server + 0x7b47d8)
#8  0x0000b5bea01c7f04 _RNSNvYNCINvNtNtCsjPaSTdtKURI_3std6thread9lifecycle15spawn_uncheckedNCNvMs3_Cs8X5OFP5DyTI_5schedNtB1b_4Pool5starts0_0uEs_0INtNtNtCs25zxrg8kZAJ_4core3ops8function6FnOnceuE9call_once6vtableB1b_ (oxe-server + 0x7b7f04)
#9  0x0000b5bea0375ca0 _RNvNvMs0_NtNtNtCsjPaSTdtKURI_3std3sys6thread4unixNtB7_6Thread3new12thread_start (oxe-server + 0x965ca0)
#10 0x0000ea9623598978 n/a (libc.so.6 + 0x88978)
#11 0x0000ea96235fe75c n/a (libc.so.6 + 0xee75c)
```

[Source at the assertion](https://github.com/oxstack/oxe/blob/8f76eb438b2f25e3846583c85bf917a7427e8146/crates/qwen4exp/csrc/flash_graph.cpp#L3281) checks the active count before inserting another index. [The per-lane capacity](https://github.com/oxstack/oxe/blob/8f76eb438b2f25e3846583c85bf917a7427e8146/crates/qwen4exp/csrc/flash_graph.cpp#L3016-L3022) is 256. The trace identifies the failed check. It does not establish why the count reached the limit. GDB captured a separate waiting main thread. The worker trace above comes from `coredumpctl info 1412362`.

## Exact trigger

Use [the JSON receipt](V091-SNAPDRAGON-X-ELITE-FINAL.json) at `qwen_abort.replay` for all four request bodies including the input IDs. Use the `oxe-qwen-1` command in `scopes`, resolving the weight basename locally. Start a fresh 16,384-position Qwen4 UD-Q4_K_S server with native MTP depth 5, NPU prefill and two context checkpoints. All 40 layers finished prewarming at 256/256. POST each body to `/completion` with `Content-Type: application/json` and `X-Oxe-Session` set to its session field.

| Order | Session | Input / limit | cache_prompt | Outcome |
|---|---|---:|---|---|
| 1 | prose | 44 / 128 | false | completed |
| 2 | code | 53 / 160 | false | completed |
| 3 | edit | 985 / 192 | false | completed |
| 4 | edit | 985 / 192 | true | abort |

The last two prompts have SHA-256 `26095bcdb80277ac31ee7040a01696c48e21d595241caae530295c6907497f30` over Python's default JSON encoding of the ID list. All four requests used temperature 0, repeat penalty 1, nonstreaming output and token returns. The plain control completed this sequence. The failing configuration was observed once. We omitted warm edit from subsequent Qwen4 runs after the crash left the device under memory pressure.

## Scope and limitations

[oxe 8f76eb43](https://github.com/oxstack/oxe/commit/8f76eb438b2f25e3846583c85bf917a7427e8146) and [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) ran on a Lenovo Yoga Slim 7x with 12 Oryon cores, 32 GiB installed, Linux aarch64 and Hexagon v73 on 18 December 2026. **These diagnostics cannot certify zero regressions or support release claims.**

After the abort, debugfs reported 57 DMA buffers totaling 3,528,028,160 bytes across the system with no benchmark server active. A later snapshot showed buffers attached to FastRPC. We lack a pre-crash snapshot to attribute them conclusively. MiniCPM5 with DSpark required 27,437,617,792 bytes including reserve at 262,144 positions and saw 25,250,443,264. The Nanbeige plain control required 24,287,734,272 bytes at 131,072 positions and saw 23,635,922,944. Both refused startup. We kept the admission checks and measured separate 16,384-position runs.

A later default retry still failed. MiniCPM5 saw 24,014,757,888 bytes. Nanbeige with DFlash2 required 26,217,206,272 bytes and saw 25,486,610,432. After all servers exited, debugfs still showed 38 FastRPC compute attachments totaling 3,315,404,800 bytes across attachments. No DSP reset or reboot was performed.

## Text diagnostics

Each throughput cell is the median of three fresh servers in tok/s. 4K covers all 4,096 uncached prompt tokens. Other columns use server decode rates. Peak GiB is the maximum process VmHWM, including file-backed pages and excluding separate DSP allocations. A dash means unmeasured. The historical rows come from [v0.9.0](V090-SNAPDRAGON-X-ELITE-FINAL.md) and use its original contexts and residency.

| Model | Engine | 4K | Prose | Code | Cold edit | Warm edit | Sample | Peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 UD-Q4_K_S | oxe 8f76eb43 · partial residency | 202.15 | 20.01 | 22.24 | 27.22 | — | 26.07 | 18.58 |
| Qwen4 UD-Q4_K_S | llama.cpp 1.2.0 | 57.11 | 2.17 | 2.21 | 2.18 | 2.18 | 2.22 | 24.26 |
| Qwen4 UD-Q4_K_S | oxe 0.9.0 | 348.85 | 35.32 | 41.24 | 82.75 | 116.66 | 38.40 | 21.45 |
| MiniCPM5 Q4_K_M | oxe 8f76eb43 · 16K | 649.11 | 62.51 | 62.29 | 123.66 | 188.52 | — | 12.22 |
| MiniCPM5 Q4_K_M | llama.cpp 1.2.0 | 101.34 | 4.78 | 4.94 | 4.67 | 4.67 | — | 17.21 |
| MiniCPM5 Q4_K_M | oxe 0.9.0 | 563.00 | 63.88 | 55.97 | 70.31 | 161.27 | — | 17.00 |
| Nanbeige Q6_K | oxe 8f76eb43 · 16K | 252.91 | 23.17 | 20.03 | 43.02 | 73.67 | — | 7.98 |
| Nanbeige Q6_K | llama.cpp 1.2.0 | 49.94 | 5.38 | 5.26 | 4.67 | 4.66 | — | 9.11 |
| Nanbeige Q6_K | oxe 0.9.0 | 256.10 | 22.93 | 21.21 | 39.76 | 70.27 | — | 8.31 |

### Observed change from v0.9.0

Positive numbers mean higher throughput or greater RSS. These differences include the change in settings and available memory. The JSON retains unrounded values.

| Model | 4K | Prose | Code | Cold edit | Warm edit | Sample | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | -42.1% | -43.3% | -46.1% | -67.1% | — | -32.1% | -13.4% |
| MiniCPM5 16K | +15.3% | -2.2% | +11.3% | +75.9% | +16.9% | — | -28.1% |
| Nanbeige 16K | -1.2% | +1.1% | -5.6% | +8.2% | +4.8% | — | -4.0% |

The original full-residency timed attempt reached 32.52 prose, 42.19 code and 66.84 cold edit tok/s before aborting. It contributes no samples to the table. Qwen4 follow-ups admitted 200, 207 and 211 minimum expert slots per layer. The plain control admitted 256 and began before background prewarm completed. Qwen4 peaks for oxe exclude warm edit. The comparison with v0.9.0 cannot isolate a code change.

| Input / generated tokens | Prose | Code | Each edit | 4K | Sample | Warm input cached, oxe / llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 44 / 128 | 53 / 160 | 985 / 192 | 4096 / 16 | 44 / 128 | aborted / 981 |
| MiniCPM5-15B-A2.5B | 32 / 128 | 44 / 160 | 983 / 192 | 4096 / 16 | — | 983 / 982 |
| Nanbeige4.3-3B | 54 / 128 | 65 / 160 | 1066 / 192 | 4096 / 16 | — | 1066 / 1065 |

### Strictness gate

Compare each greedy output to a fresh oxe server with the draft removed and `--spec-type none`. Require the generated IDs and UTF-8 content SHA-256 to agree. No timed request enabled `exactness`.

| Model | Greedy matches | Interpretation |
|---|---:|---|
| Qwen4 | 12/12 | Four completed cases per follow-up. Warm edit remains unverified. The separate sampled case matched 3/3 at T=0.6, seed 42. One seed cannot establish distributional equivalence. |
| MiniCPM5 | 2/15 | Only pass 1 prose and code matched. On its cold edit the first difference was at zero-based index 32, plain 4816 versus speculative 2789. |
| Nanbeige | 15/15 | All five cases in each 16K run matched. |

The MiniCPM5 differences block qualification. These comparisons span processes and may include prefill differences. They do not isolate drafting as the cause.

## Qwen4 agent turns

The [agent-turn harness](../../tools/bench_agent_ttft.py) used a 20,480-position context, 64-token limit, frozen inputs and fresh cache directories per engine and size. We called its run function with server monitoring and a launcher supplying Qwen4 registration flags except context. The harness sets state and prefix paths, disables idle reprefill and turns reasoning off. The oxe launcher waited for prewarm. llama.cpp used one slot with explicit save after edit and restore before restart. Startup is excluded. The build includes the park-write change. This run does not isolate its effect.

One observation per cell, in milliseconds. TTFT ends at the first nonempty streamed content. The last column includes explicit restore time.

| Target | Turn | Input | Cached oxe / llama.cpp | oxe TTFT | llama.cpp TTFT | Restore | llama.cpp with restore |
|---|---|---:|---:|---:|---:|---:|---:|
| 8K | cold | 8192 | 0 / 0 | 38797.4 | 149308.0 | 0.0 | 149308.0 |
| 8K | append | 8246 | 8192 / 8188 | 1156.3 | 2168.2 | 0.0 | 2168.2 |
| 8K | edit | 8275 | 4096 / 0 | 22679.4 | 164170.6 | 0.0 | 164170.6 |
| 8K | restart | 8299 | 8275 / 8271 | 1486.8 | 1706.1 | 271.6 | 1977.6 |
| 16K | cold | 16373 | 0 / 0 | 74905.2 | 332079.1 | 0.0 | 332079.1 |
| 16K | append | 16427 | 16373 / 16369 | 1547.0 | 2386.5 | 0.0 | 2386.5 |
| 16K | edit | 16456 | 8192 / 0 | 41364.6 | 342556.3 | 0.0 | 342556.3 |
| 16K | restart | 16480 | 16456 / 16452 | 1589.7 | 2114.1 | 380.2 | 2494.3 |

Slot saves took 146.5 ms and 124.7 ms at 8K and 16K. The JSON includes wall times, token IDs and cross-engine comparisons. IDs and text agreed on the first three 8K turns and the 16K cold turn. They differed on both restarts and the 16K append and tool edit. This cross-engine comparison is separate from oxe strictness.

At 8K and 16K, respectively, logs showed one state-cache write of the outgoing session at 8,250 and 16,436 tokens, taking 160 and 229 ms. Each was followed by a RAM radix park. Restarts recovered 8,275 and 16,456 tokens from disk. oxe admitted 211/256 slots on the first 8K process, 208 on restart and 211 on both 16K processes.

## FLUX.2 Klein 4B Q8_0

**Placement and byte identity failed.** The manifest enabled NPU encoding and DiT, with a Qwen3-4B Q8_0 encoder and FLUX.2 VAE. The server logged 11 packing workers. Each pair started a fresh image server. The first request was cold at the process level. The second repeated the prompt on that server with stage caching available. The operating system file cache was left intact. The log shows VAE load time dropping from milliseconds to microseconds. We did not independently count conditioning hits.

Both requests used “A letterpress card reading OXE”, four steps, seed 7, 512×512 and `OXI_NPU_STATS=1`. HTTP time covers the complete JSON response before local base64 decoding. The base alias selected fast. The last pair used `klein:turbo`.

| Pair | Cold s | Warm s | Cold pack_s | Warm pack_s | HMX out of 80, cold / warm | SHA-256 prefixes, cold / warm |
|---|---:|---:|---:|---:|---:|---|
| fast-1 | 25.116 | 23.257 | 0.370485 | 0.552423 | 21 / 23 | c82bf02c79 / ca98cd9848 |
| fast-2 | 23.863 | 23.093 | 0.278746 | 0.393076 | 21 / 23 | c82bf02c79 / ca98cd9848 |
| fast-3 | 25.566 | 23.029 | 0.276292 | 0.417181 | 21 / 23 | c82bf02c79 / ca98cd9848 |
| turbo | 25.989 | 22.329 | 0.322062 | 0.503577 | 22 / 23 | 84aa19f56e / ca98cd9848 |

Fast medians were **25.116 s cold and 23.093 s warm**, including 0.278746 and 0.417181 s of packing respectively. All three fast cold images agreed byte for byte, as did the three warm images. No pair matched across cold and warm. No request reached the intended 72/80. The v0.9.0 image runs paired fast with turbo and omitted explicit NPU settings.

After all image servers exited, a fresh Nanbeige 16K server answered “What is 2+2? Give the number only.” with `4` in 662 ms. This checks chat availability after image exit. It does not verify restoration of a prior conversation.

## Resources and reproduction

All 33 benchmark scopes recorded `memory.swap.max=0` and `memory.swap.peak=0` bytes. The agent scope spans its eight sequential processes. This is a cgroup result. Host swap already contained unrelated pages. Of 35 measured processes, 33 recorded 0.00% idle CPU. Nonzero readings were oxe-qwen-skipwarm-1 PID 1479673 at 0.20%, llama.cpp 16K restart PID 1613260 at 0.20%. Sampling used user plus system ticks at 100 Hz for five seconds beginning three seconds after the final request. No idle value is assigned to startup failures or the abort.

1. Build the archived oxe commit on oscar-mini with Rust 1.100.1, the repository Oryon target and production ggml objects. Use `OX_BUILD_VERSION=0.9.1 FASTRPC_INC=/usr/include/fastrpc cargo build -j6 --locked --release -p server -p oxe-cli --bin oxe --bin oxe-server --features flash,flash-npu-device`. The transferred server reports 0.9.1.
2. Build llama.cpp with GCC 16.1.1 and CMake Release for native Oryon CPU using `-DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF` and target `llama-server`. The shallow tag checkout reported `1.2.0-dev (build 1, commit 7b923e6)`. Launch one slot at 16,384 positions for the text suite. Leave CPU thread selection automatic. Logs reported 12 threads.
3. Use private copies of all weights and sidecars. The JSON records staged hashes before server startup. The Qwen control rebuilt its private R4 sidecar. Its binary hash remained identical and its metadata hash changed. Register with bare `oxe models add`. The registered arguments matched v0.9.0. Supply the attended CDSP environment, system libcdsprpc and local then system v73 DSP search paths. Use separate private cache homes for each text process. Launch only one server at a time with `MemorySwapMax=0` and `SendSIGKILL=no`. Send SIGTERM after measurements and wait for exit.
4. Follow the [v0.9.0 templates and source slices](V090-SNAPDRAGON-X-ELITE-FINAL.md#reproduction). Freeze oxe's thinking-disabled `/apply-template` IDs for both servers. Use separate sessions except for the repeated edit. Only the warm edit sets `cache_prompt=true`. Run prose, code, cold edit, warm edit, sampled prose where applicable and 4K. The post-abort Qwen sequence excludes warm edit. For sampling use temperature 0.6 and seed 42 with engine sampler defaults. Hash content as UTF-8 and prompt IDs as Python JSON arrays with default separators.

Requalify on a clean device after addressing the abort and strictness discrepancies. Require registered contexts, Qwen full residency, complete greedy comparisons, 72/80 image placement, matching PNGs and idle and swap checks before publishing release numbers.
