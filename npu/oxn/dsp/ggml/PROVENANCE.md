# Vendored ggml-hexagon files (MIT)

Source: llama.cpp `ggml/src/ggml-hexagon/htp/`, commit 104efec8f78f660593c7849d060661635e6a3a38
(https://github.com/ggml-org/llama.cpp). Licence: MIT, Copyright (c) 2023-2026 The ggml
authors, full text in `LICENSE-ggml`. The upstream files carry no per-file header; the notice applies to all.

Copied unchanged: hex-utils.h, hex-common.h, hex-fastdiv.h, hex-dump.h, hvx-base.h, hvx-types.h,
hmx-utils.h, dma-queue.h, dma-queue.c, htp-swiv.py.

Written for oxn: `htp-trace.h` (no-op stub; upstream's pulls in the whole op set).

`../oxn_gemm.c` adapts `core_dot_chunk_fp16` from upstream `hmx-mm-kernels-tiled.h` and the VTCM/HMX
acquisition and power votes from upstream `main.c` (`vtcm_alloc`, `htp_iface_start`).

These files include Hexagon SDK headers (qurt, HAP) at build time only; no SDK file is in this tree.
