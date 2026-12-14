# Apple M2 on Linux · oxe vs llama.cpp

14 December 2026 · Apple M2 (8c: 4P+4E, 16 GiB unified RAM, Linux aarch64) · [Raw timings, commands and SHA-256 digests](APPLE-M2-OXE-VS-LLAMACPP.json)

**CPU strict matched plain on 14/14 requests and all 1,728 generated token IDs.** Repeating the same Rust edit on a resident session raised strict decode from 21.9 to 36.9 tok/s on Nanbeige and from 57.5 to 76.2 on MiniCPM5. On the 4,061-token MiniCPM5 summary, plain decode led strict 21.6 to 16.7. Forced Vulkan attention changed both summary outputs.

## Throughput

PP measures uncached input tokens divided by server prompt seconds. TG measures the server's predicted tokens per second. Each cell is a single pass. Columns through llama VK are local. Plain uses CPU without a draft. Strict adds the named draft and WorkspaceSam. The same draft server then served `:fast` and `:turbo`, which can change output. All three aliases use strict prefill. llama CPU uses four performance cores. llama VK uses Borealis with 45/45 layers on Nanbeige and 16/29 on MiniCPM5.

Plus and Elite are published strict results from [Snapdragon X Plus 8c](V060-X-PLUS-SHOWCASE.md) and [Snapdragon X Elite 12c](V060-X-ELITE-SHOWCASE.md), both 32 GiB, device prefill enabled at [ef58578](https://github.com/oxstack/oxe/commit/ef58578164c8d682e246c060f50234125bac3530). These columns compare systems with different accelerators, builds and memory budgets. The local CPU control defines parity.

The cold summaries use 2,414 tokens on Nanbeige and 2,129 / 4,061 on MiniCPM5. Each turn 2 includes that run's actual answer, so histories can differ. Prose, Rust LRU and edit inputs use 54, 65 and 1,066 tokens on Nanbeige and 32, 44 and 983 on MiniCPM5. The warm edit repeats the cold prompt verbatim. oxe reused the full input and llama.cpp re-evaluated the last token.

### Nanbeige4.3-3B Q6_K + DFlash2 Q4_K_M

| tok/s | Plain | Strict | :fast | :turbo | llama CPU | llama VK | Plus | Elite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PP prefill2k | 47.7 | 49.0 | 47.2 | 46.8 | 24.2 | 71.5 | 354.5 | 413.6 |
| TG prefill2k | 6.6 | 10.7 | 7.9 | 10.2 | 4.0 | 8.2 | 25.5 | 31.1 |
| TG turn2_prefill2k | 6.7 | 11.0 | 7.5 | 8.2 | 3.6 | 8.1 | 24.8 | 25.9 |
| TG prose | 7.2 | 13.7 | 8.6 | 8.7 | 7.2 | 9.5 | 28.1 | 29.1 |
| TG rust_lru | 7.1 | 11.8 | 8.3 | 8.9 | 7.1 | 9.6 | 24.6 | 26.1 |
| TG cold_edit | 7.3 | 21.9 | 17.2 | 17.2 | 5.6 | 8.9 | 46.1 | 50.7 |
| TG warm_edit | 7.3 | 36.9 | 23.8 | 39.0 | 5.6 | 8.9 | 77.8 | 94.2 |

### MiniCPM5-15B-A2.5B Q4_K_M + DSpark

| tok/s | Plain | Strict | :fast | :turbo | llama CPU | llama VK | Plus | Elite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PP prefill2k | 124.4 | 123.4 | 113.2 | 114.3 | 55.6 | 85.1 | 562.8 | 692.4 |
| PP prefill4k | 97.2 | 96.1 | 94.9 | 95.1 | 46.7 | 72.7 | 506.4 | 664.0 |
| TG prefill2k | 20.9 | 21.5 | 22.3 | 26.8 | 15.1 | 17.6 | 44.9 | 39.8 |
| TG turn2_prefill2k | 20.8 | 17.7 | 23.9 | 23.9 | 15.0 | 18.8 | 49.2 | 45.1 |
| TG prefill4k | 21.6 | 16.7 | 18.3 | 21.0 | 11.2 | 15.7 | 35.3 | 44.8 |
| TG turn2_prefill4k | 23.1 | 17.2 | 18.8 | 26.3 | 10.9 | 15.3 | 37.1 | 46.5 |
| TG prose | 27.1 | 26.5 | 29.7 | 30.9 | 25.1 | 25.0 | 67.7 | 61.5 |
| TG rust_lru | 24.3 | 25.6 | 32.7 | 34.4 | 24.8 | 24.5 | 67.4 | 61.4 |
| TG cold_edit | 22.0 | 57.5 | 29.4 | 37.3 | 18.6 | 20.9 | 67.7 | 80.5 |
| TG warm_edit | 23.9 | 76.2 | 53.5 | 73.5 | 18.6 | 21.4 | 176.9 | 204.7 |

## Thread selection

Mean decode tok/s from two 48-token prose requests after an 8-token warm-up. The first sweep ran auto, four, six then eight. Explicit pools used CPUs 4–7, 2–7 and 0–7 respectively, via `--oxe-cpus` or `taskset` with matching `-t` and `-tb`. Choose the highest decode mean for each full run. This selection does not optimize long prefill separately.

Auto oxe selected the four Avalanche cores (CPUs 4–7). MiniCPM5's first auto pass included a newly built weight cache and slow first requests. A second auto sweep reached 28.17 tok/s, effectively matching explicit 4P. There is no clear decode gain from overriding oxe placement. llama.cpp selected eight threads by default. Even on repeat, MiniCPM5 auto reached 17.40 versus 25.35 on 4P. Test separate prefill and decode pools next. Adding the Blizzard cores helped some short oxe prefills but slowed decode.

| Model / server | Auto | 4P | 4P+2E | 4P+4E |
|---|---:|---:|---:|---:|
| Nanbeige oxe | 7.36 | 7.30 | 6.93 | 6.27 |
| Nanbeige llama.cpp | 6.74 | 7.17 | 6.28 | 6.69 |
| MiniCPM5 oxe | 26.25 | 28.21 | 26.41 | 22.06 |
| MiniCPM5 llama.cpp | 12.01 | 25.35 | 22.94 | 17.78 |

## Memory and idle CPU

Run IDs map to the JSON. `ox` is plain, `spec` covers all three draft aliases, `oxvk` is the attention probe, `ll` is llama.cpp CPU and `llvk` is llama.cpp Vulkan. Process maxima use /proc status after each response. VmHWM includes loading and can omit GPU allocations. Idle measures process ticks over ten seconds after settling for 1.5 seconds, as a percentage of one core.

Host delta is SwapFree before launch minus SwapFree after exit, in KiB. Other processes can swap. MiniCPM5 left little desktop headroom on this 16 GiB system, especially with DSpark. The host used about 1.09 GiB more swap across that run while the server used zero.

| Run | VmHWM GiB | VmSwap KiB | Host swap Δ KiB | Idle % |
|---|---:|---:|---:|---:|
| mini-ll-4-full | 12.17 | 0 | -174608 | 0.0 |
| mini-llvk-4-full | 9.19 | 0 | -640 | 0.0 |
| mini-ox-4-full | 10.77 | 0 | 534240 | 0.1 |
| mini-oxvk-4-probe | 10.15 | 0 | -1168 | — |
| mini-spec-4-full | 11.70 | 0 | 1139264 | 0.0 |
| nano-ll-4-full | 9.11 | 0 | 32 | 0.0 |
| nano-llvk-4-full | 5.27 | 0 | 0 | 0.0 |
| nano-ox-auto-full | 4.56 | 0 | 3072 | 0.0 |
| nano-oxvk-auto-probe | 5.12 | 0 | 0 | — |
| nano-spec-auto-full | 6.14 | 0 | 112 | 0.0 |

## Vulkan on Apple M2

`vulkaninfo --summary` identified Apple M2 (G14G B0), Vulkan 1.4.363, Mesa 26.3.0-devel (2ca4e495d9), Borealis derived from Honeykrisp. The loader exposed 7,822 MiB to llama.cpp. No standalone `vulkan` Cargo feature exists. The default server includes Vulkan attention. On the stock binary `--engine oxe --oxe-gpu-prefill vulkan` exited 2 with `oxe-server: --oxe-gpu-prefill needs engine=qwen4 (feature flash)`.

With `OXE_VK_ATTN=on`, a diagnostic marker confirmed a successful GPU wait for each model. These are separate plain-server probes on the first cold summary. Decode followed different outputs, so the small TG differences do not establish a decode benefit.

| Model | CPU PP | Vulkan PP | CPU TG | Vulkan TG | First different token (1-based) |
|---|---:|---:|---:|---:|---:|
| Nanbeige | 47.7 | 54.1 | 6.6 | 7.1 | 1 |
| MiniCPM5 | 124.4 | 146.1 | 20.9 | 21.2 | 2 |

All nine live attention tests passed their tolerances. **FP16 Vulkan attention failed 0-ULP agreement** against CPU `pfg_kq_f32`. The MiniCPM5 GQA8 fixture differed in 75,763/75,776 FP32 values (maximum absolute error 1.094e-4) and Nanbeige GQA6 in 227,283/227,328 (1.673e-4). The 5,600×1,024 MiniCPM5 fixture took 119.93 ms on eight CPU threads, 63.42 ms with Vulkan FP16 including transfers and 131.12 ms with Vulkan Q8. The test reported no external host memory import. Its historical Adreno labels refer to tests running on this M2.

For reproducing CPU outputs, explicitly set `OXE_VK_ATTN=0`. Unset selects auto. Investigate matching CPU accumulation and rounding before using these shader results as lossless acceleration. Profile long-context DSpark verification separately from edits. The 4K summary accepted 33 of 64 output tokens from drafts, compared with 186 of 192 on the warm edit.

The first llama.cpp Nanbeige configuration (16,384 context, 4,096 microbatch) failed during prompt evaluation with `vk::CommandBuffer::end: ErrorOutOfDeviceMemory`. At 8,192 / 512 the GPU model, KV and compute buffers were 3,029.41, 1,408 and 101.01 MiB. MiniCPM5 auto-fit at 8,192 / 512 planned 29 layers with nine partial spills, then failed to allocate 234,881,024 bytes for KV. The successful hybrid used `-ngl 16 --no-host` with 4,847.52 MiB on Vulkan, 3,682.50 MiB of CPU repacked weights and 158.65 MiB of other CPU weights.

## Reproduction and scope

- The [oxe base](https://github.com/oxstack/oxe/commit/6fa9eb5b6d528851ab0e864da7539d0767b1600f) built locally with `cargo build --release --locked --bin oxe --bin oxe-server`. Both report 0.6.0. The repository retains its Oryon Rust target flags. [llama.cpp](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) built with CMake Release, GGML_NATIVE and GGML_VULKAN enabled, targeting apple-m2. Vulkan and SPIR-V headers and vulkaninfo were staged temporarily. The CPU control used `-ngl 0 --device none --no-op-offload`.
- The JSON includes host details, model sizes and hashes, commands and responses summarized by request. The diagnostic executable was built separately from an archive of the same base. In `crates/server/src/api.rs`, add `"generated_ids": r.tokens,` to `usage_json` alongside completion_tokens. Log the first successful `mt_wait` in `crates/model/src/vk_attn.rs` and count bit differences in the two live fixtures using `to_bits()`. Run `cargo test --release --locked -p model --lib vk_attn_live_adreno_ -- --nocapture`. The diagnostic build adds response serialization outside token generation. The stock prose check is listed separately.
- Use the [pinned source](https://github.com/oxstack/oxe/blob/b019b8c8db4b0bbfcad5f2d2afaafa4f710d8d26/crates/server/src/workspace_sam.rs) and [X Plus recipe](V060-X-PLUS-SHOWCASE.md). Substitute the first 3,200, 7,200 or 14,500 Unicode characters for the edit, 2K or 4K source slice. Verify the user digests. POST to `/v1/chat/completions` with one user message, the recorded model alias, session in `X-Oxe-Session`, cache_prompt flag, temperature 0.0, stream false and chat_template_kwargs.enable_thinking false. Set max_tokens to 64 for summaries and follow-ups, 128 for prose, 160 for code and 192 for edits. Append assistant content then the turn2 user message for follow-ups.
- Compare plain and strict request hashes, generated ID arrays directly, content, finish and usage. Hash compact sorted-key UTF-8 JSON with literal Unicode for requests and ID arrays, raw UTF-8 for content. These checks cover greedy output only. They do not test full-logit equality, sampling or parity across engines. Each engine uses its own timing counters and templates.
- Run one server at a time under a user scope with MemorySwapMax=0, SendSIGKILL=no and infinite stop timeout. Use SIGTERM and wait for exit. CPU runs use context 16,384 and microbatch 4,096. Vulkan llama.cpp runs use 8,192 and 512. Keep OS caches intact. Model loading and weight repacking are outside server request timings.
