# `oxe` Threat Model

This threat model complements [SECURITY.md](../SECURITY.md) and defines the trust boundaries, assets, and attacker capabilities relevant to security reviews of `oxe`.

## 1. System Architecture & Trust Boundaries

`oxe` consists of four runtime components on Linux `aarch64`:
1. **`oxe serve` (`crates/oxe-cli`) + `oxe-supervisor` (`crates/supervisor`)**: Local HTTP proxy and process supervisor that starts/stops `oxe-server` child processes under a systemd memory-cgroup scope (`MemorySwapMax=0`).
2. **`oxe-server` (`crates/server`)**: OpenAI-compatible HTTP/SSE server managing Jinja prompt rendering (`crates/chat`), BPE tokenization (`crates/tokenizer`), prefix/state caching (`StateStore`, `PrefixStore`, `WorkspaceSam`), and inference engines (`crates/model`, `crates/qwen4exp`).
3. **Native CPU / GPU / NPU Kernels (`crates/kernels-sys`, `crates/qwen4exp/csrc`, `crates/model/src/vk_attn.rs`, `crates/oxn`, `npu/oxn/dsp`)**: `unsafe` FFI boundaries into ARMv8.6 NEON C/C++, dynamically loaded Mesa Turnip Vulkan (`libvulkan.so.1`), and BYO-SDK Hexagon v73/v81 CDSP FastRPC (`libcdsprpc.so`).
4. **Local Setup & Packaging Scripts (`tools/setup-hexagon-npu.sh`, `tools/snapdragon-perf-tune.sh`, `packaging/systemd/oxe.service`, `crates/memlat`)**: Opt-in local host configuration and BYO-SDK compilation.

### Trust Boundaries
- **TB-1 (Network → `oxe serve` / `oxe-server`)**: Untrusted HTTP requests, headers (`Host`, `Authorization`, `X-Oxe-*`), JSON bodies, prompt strings, and tool-call payloads.
- **TB-2 (Multi-Tenant Clients → Shared Engine & Caches)**: Distinct API keys (`api_key_hash`) and sessions (`X-Oxe-Session`) sharing one resident `oxe-server` process and on-disk caches.
- **TB-3 (Untrusted Model Files → GGUF / Tokenizer / Kernel FFI)**: Locally downloaded third-party `.gguf` weights, draft heads, and embedded Jinja chat templates.
- **TB-4 (Supervisor → Child Engine / OS Devices)**: Process spawning, executable/argument validation, home-directory cache paths, `/dev/fastrpc-*`, and `/dev/cpu_dma_latency`.
- **TB-5 (Build / Release / Repo → Public Supply Chain)**: Git tree, CI tarballs, `SHA256SUMS`, attestations, and Qualcomm BYO-SDK legal separation.

## 2. Assets to Protect
- **Host memory safety & stability**: Prevent out-of-bounds reads/writes in C/C++/DSP kernels, integer overflows in GGUF/tensor sizing, and CMA/OOM denial of service.
- **API keys & local host boundary**: Prevent remote unauthenticated access, DNS rebinding (`Host` header bypass), or leaking `--api-key-file` / `OXE_API_KEY` into logs, errors, or process lists.
- **Cross-tenant prompt & KV confidentiality**: Prevent one tenant/session from reading, poisoning, or observing another tenant's `WorkspaceSam`, `StateStore`, or `PrefixStore` entries, and prevent `:fast`/`:turbo` speculative outputs from polluting `:strict` caches.
- **Filesystem containment**: Prevent arbitrary file reads/writes via `--state-cache`, `--prefix-cache`, `models.toml`, or setup scripts.
- **Supply-chain & IP compliance**: Prevent secrets, user paths/transcripts, or proprietary Qualcomm SDK binaries/headers from entering git or release artifacts.

## 3. High-Severity Threats & Required Mitigations

| Threat | Boundary | Required Mitigation |
|---|---|---|
| **Unauthenticated remote access or DNS rebinding** | TB-1 | Bind `127.0.0.1` by default; enforce loopback `Host` header check; refuse non-loopback `--allow-remote` unless an API key file is configured; constant-time API key comparison; never log or echo keys. |
| **Memory corruption / OOB in C/C++/NEON/Vulkan/DSP FFI** | TB-1, TB-3 | Validate all untrusted GGUF dimensions, tensor byte lengths, offsets, `n_ctx`, `n_vocab`, and batch sizes with checked arithmetic before `unsafe` slices, `mmap`, or FastRPC DMA mapping. |
| **Cross-tenant cache leakage or poisoning** | TB-2 | Scope `WorkspaceSam`, `StateStore`, and `PrefixStore` by `(api_key_hash, session)`; honor `ephemeral` bypass; enforce `fast_taint_pos` on `:fast`/`:turbo` -> `:strict` transitions. |
| **Path traversal / arbitrary disk write** | TB-2, TB-4 | Keep `StateStore` home-directory containment (`allow_outside_home = false` in production); validate `models.toml` binary/model paths and reject injected flags in `oxe-supervisor`. |
| **Request / Jinja / JSON DoS** | TB-1, TB-3 | Enforce HTTP body size limits, streaming cancellation on client disconnect, bounded Jinja/tokenizer/cache memory, and `MemorySwapMax=0` cgroup admission. |
| **FastRPC CMA exhaustion / privilege escalation** | TB-4 | Use `SIGTERM`-first teardown with grace before `SIGKILL`; restrict optional udev rules (`/dev/fastrpc-*`, `/dev/cpu_dma_latency`) to local seat/video group (`0660`, `TAG+="uaccess"`), never world-writable `0666`. |
| **Qualcomm SDK or secret leakage** | TB-5 | Enforce `tools/ci/scan_tree.py` (0 findings) in CI; never commit `.so`/ELF/IDL/headers from Hexagon SDK; require explicit user license confirmation in `tools/setup-hexagon-npu.sh --download`. |

## 4. Out of Scope by Design
- Same-user local processes reaching the loopback `127.0.0.1` endpoint when no API key is configured.
- Model semantic quality or hallucination (tracked as correctness, not security).
- Executing unverified third-party binaries or tampering with local root-owned system files.
