# Qwen4 agent turns on Yoga Slim 7x

On the 32 GiB Snapdragon X Elite, oxe delivered the first token sooner on all eight turns. **Text and token IDs matched on three turns** (both cold prompts and the 16K append). Frozen prompt IDs keep inputs equal after divergence. The [receipt](V091-YOGA-AGENT-TTFT.json) includes eight strict oxe exactness digests. These do not establish cross-engine equivalence.

One pass per size and engine on Linux aarch64 with Qwen4-35B-A3B UD-Q4_K_S, 20,480 context, greedy generation and up to 64 tokens. [oxe main](https://github.com/oxstack/oxe/commit/22d9b79cdce25fc3bfa121267ab152344378fa92) used flash-npu-device and [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) used native CPU Release. A temporary copy of tools/bench_agent_ttft.py with --exactness added idle sampling and progress logging. Each server recorded 0.00% CPU in a two-second idle window. Peak cgroup swap was 0 B.

TTFT starts after server readiness and ends with the first nonempty streamed content. Cold means empty KV. Edit changes a helper near the middle of the tool transcript. Restart uses a fresh process. Compare **Restore + TTFT** for restart, which includes llama.cpp slot loading and oxe’s in-request recovery. Process startup and prior slot save are excluded. Output lengths vary, so wall times cover different amounts of generation. Peak RSS is the process high-water mark through each turn.

Size | Turn | Server | Input | Cached | Output | TTFT ms | Restore + TTFT ms | Wall ms | Eval tok/s | Decode tok/s | Peak RSS MiB | IDs equal | Text equal
---|---|---|---|---|---|---|---|---|---|---|---|---|---
8192 | cold | oxe | 8192 | 0 | 10 | 43987.335 | 43987.335 | 44264.107 | 186.25 | 36.09 | 22271.0 | True | True
8192 | cold | llama | 8192 | 0 | 10 | 165908.23 | 165908.23 | 170013.569 | 49.38 | 2.19 | 28044.1 | True | True
8192 | append | oxe | 8246 | 8192 | 10 | 492.986 | 492.986 | 742.253 | 114.85 | 40.14 | 22351.9 | False | False
8192 | append | llama | 8246 | 8188 | 5 | 2472.976 | 2472.976 | 4172.281 | 23.48 | 2.35 | 28044.1 | False | False
8192 | edit | oxe | 8275 | 4096 | 13 | 24208.225 | 24208.225 | 24525.898 | 172.69 | 40.94 | 22865.5 | False | False
8192 | edit | llama | 8275 | 0 | 8 | 177343.304 | 177343.304 | 180379.708 | 46.66 | 2.31 | 28044.1 | False | False
8192 | restart | oxe | 8299 | 8275 | 64 | 505.394 | 505.394 | 2640.765 | 47.68 | 29.97 | 22059.7 | False | False
8192 | restart | llama | 8299 | 8271 | 48 | 1920.704 | 2175.163 | 24567.691 | 14.64 | 2.08 | 28541.2 | False | False
16384 | cold | oxe | 16373 | 0 | 10 | 96467.299 | 96467.299 | 96797.214 | 169.73 | 30.21 | 22342.7 | True | True
16384 | cold | llama | 16373 | 0 | 10 | 358661.724 | 358661.724 | 362679.753 | 45.66 | 2.21 | 28472.9 | True | True
16384 | append | oxe | 16427 | 16373 | 5 | 1133.757 | 1133.757 | 1271.581 | 53.98 | 36.43 | 22501.4 | True | True
16384 | append | llama | 16427 | 16369 | 5 | 3108.171 | 3108.171 | 4943.264 | 18.7 | 2.18 | 28472.9 | True | True
16384 | edit | oxe | 16456 | 8192 | 8 | 51789.304 | 51789.304 | 52092.802 | 159.62 | 26.87 | 23062.8 | False | False
16384 | edit | llama | 16456 | 0 | 13 | 368643.675 | 368643.675 | 373928.813 | 44.64 | 2.27 | 28472.9 | False | False
16384 | restart | oxe | 16480 | 16456 | 64 | 689.238 | 689.238 | 2920.855 | 34.95 | 28.68 | 22161.5 | False | False
16384 | restart | llama | 16480 | 16452 | 48 | 1935.57 | 2325.609 | 25139.189 | 14.52 | 2.03 | 28074.9 | False | False
