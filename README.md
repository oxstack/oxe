# oxe

High-throughput CPU + Hexagon NPU inference for large mixture-of-experts GGUF models on
Snapdragon X laptops and mini-PCs under Linux (aarch64), including native `Qwen4-35B-A3B` and
Flash SSD-streamed MoE execution.

## Snapdragon X `v0.4.1` Performance (`Qwen4-35B-A3B`)

Measured on real 6.8K–6.9K-token Rust source prompts (**CPU + Hexagon v73 HMX NPU prefill** via
`--oxe-npu-prefill device`, `--ctx-size 65536`, `--ubatch-size 2048`, SCMI MEMLAT active, zero
quality loss, zero fallbacks, zero errors):

| Machine (Snapdragon X) | Quant | `v0.4.0` Prefill (`ub=512`) | **`v0.4.1` Prefill (`ub=2048`)** | **Steady RSS (64K ctx)** | **Decode (6.8K / Code / Edit)** | **128K ctx Free RAM** |
|---|---|---:|---:|---:|---|---:|
| **Yoga Slim 7x** *(12c X Elite X1E80100, 32 GiB)* | `UD-Q4_K_S` | 327.7 tok/s | **373.8 tok/s** *(peak **377.4**, +14.1%)* | **21.10 GiB** *(−1.29 GiB)* | **54.2** / 59–66 / 50 tok/s | **10.9 GiB free** |
| **IdeaCentre Mini** *(8c X Plus X1P42100, 32 GiB)* | `UD-Q4_K_S` | 263.8 tok/s | **308.7 tok/s** *(peak **310.0**, +17.0%)* | **21.05 GiB** *(−0.51 GiB)* | **45–52** / **53.0** *(peak 84.5)* / **55.7** *(peak 71.8)* tok/s | **11.2 GiB free** |
| **IdeaCentre Mini** *(8c X Plus X1P42100, 32 GiB)* | `UD-IQ3_S` | 289.5 tok/s | **322.7 tok/s** *(peak **323.4**, +11.5%)* | **18.85 GiB** *(−1.28 GiB)* | 42.7 / 48.5 / 54.4 tok/s | — |

> **NPU activation (BYO-SDK, no rebuild required):** The public `linux-aarch64` release tarball
> already ships with Hexagon NPU host support compiled in (`--oxe-npu-prefill device`), and works
> CPU-only out of the box. To unlock the Hexagon HMX NPU prefill numbers above, users must download
> the [Qualcomm Hexagon SDK](https://softwarecenter.qualcomm.com/api/download/software/sdks/Hexagon_SDK/Linux/Debian/6.7.0.0/Hexagon_SDK_Linux_6.7.0.zip)
> themselves under Qualcomm's licence and activate it with [`tools/setup-hexagon-npu.sh`](tools/setup-hexagon-npu.sh)
> (see [step-by-step NPU setup](#replicating-qwen4-35b-a3b--memlat--hexagon-npu-prefill-on-snapdragon-x)
> below—no Qualcomm SDK files are bundled in this repo or its releases).

**Why `oxe` runs 3–4× faster than generic CPU engines on Snapdragon X:**
- **DualPipe two-microbatch CPU↔Hexagon HMX pipelining (`OXE_DUAL_MICROBATCH=1`)**: splits `ub=2048` into `1024 + 1024` halves across Layers 2..39, overlapping Hexagon HMX dense + routed-MoE batches directly against Oryon CPU GDN/QSA attention (+19% over unpipelined `ub=2048`).
- **In-VTCM Hexagon v73 `OXN_OP_HC_CHAIN` + zero-copy `rpcmem` hot experts**: chains `hc_down → scale·SiLU → hc_up` entirely inside Hexagon's 8 MiB VTCM (zero DRAM round-trips for intermediate activations) and maps 11–12 hottest experts/layer (~0.78 GiB) directly in zero-copy `rpcmem` (`MOE_F_PER_EXPERT_WSLOT`) at zero net extra RAM.
- **325 NPU dense linears + fused CPU ops**: offloads all 40 trunk layers plus `blk.40` MTP catch-up to Hexagon HMX, fuses `hc_norm + hc_inject` and `hc_up` FP16 tile unpack, and uses ARMv8.6 `i8mm` `SMMLA` kernels (`Q4_K`/`Q5_K`/`IQ4_XS`/`IQ3_S`) with a 2-level per-cluster spin barrier for 12-core X Elite.
- **Async `io_uring` `O_DIRECT` PLE & 4-worker expert I/O**: streams the 11.5 GiB n-gram embedding table via QD=128 `io_uring` `O_DIRECT` into a bounded 64 MiB Clock row cache (eliminating OS page-cache bloat) and prefetches cold experts across 4 parallel `io_uring` workers.
- **Compact zero-loss KV & scratch reclamation**: `Q8_0` K + `Q4_0` V + eliminated dead QSA `ik_l` cuts KV RAM by ~30% (`12.7 KiB/tok`, saving 352 MiB @ 64K / 704 MiB @ 128K / 1.38 GiB @ 256K), while post-prefill scratch reclamation and 128 MiB NPU staging free up to 1.5 GiB steady RAM.
- **Hybrid `blk.40` MTP + 32K prompt-lookup speculative tree decoding**: adaptive expert-aware tree cost model drives 45–55 tok/s sustained decode and 55–85 tok/s on code/edit workloads with zero quality loss.

### Snapdragon X Hardware Sizing (16 GiB vs 32 GiB Shared RAM)

| Machine RAM | Recommended `Qwen4-35B-A3B` Setup | Typical Context | Notes |
|---|---|---|---|
| **32 GiB** *(X Plus / X Elite)* | **`UD-Q4_K_S`** (highest quality) or **`UD-IQ3_S`** (fastest, ~18.9 GiB RSS) | **64K – 128K+** | 100% resident routed experts (256/256) + Hexagon HMX + `blk.40` MTP + SSD prefix cache; `--ubatch-size 2048` recommended with NPU. |
| **16 GiB** *(X Plus / X Elite)* | **`UD-IQ2_M`** (with Dec-7 refreshed `blk.40` MTP) or SSD-streamed **`UD-IQ3_S`** | **16K – 32K** | `oxe`'s bounded `O_DIRECT` PLE cache + compact `12.7 KiB/tok` KV + LFU expert streaming keep RSS strictly within no-swap admission limits. |

This repository is the engine, split out of [oxstack/ox-llm](https://github.com/oxstack/ox-llm)
at tag `final-monorepo`. History before the split is in oxstack/ox-llm and, earlier,
oxstack/snapdragon-engine.

## What is in the repository

| Binary / crate | What it is |
|---|---|
| `oxe` (`crates/oxe-cli`) | The command-line tool: `oxe serve` and `oxe models add` (see [docs/SERVE.md](docs/SERVE.md)), plus `gen`, `trace`, `compare`, `verify`, `bench` and `cache`. |
| `oxe-server` (`crates/server`) | An OpenAI-compatible HTTP server in llama-server shapes, over an `Engine` trait. |
| `local-ai-memlat-boot` (`crates/memlat`) | The MEMLAT boot-default tool; see [crates/memlat/README.md](crates/memlat/README.md). |

The following CPU engines run behind `oxe-server`:

- **`--engine oxe`** (`crates/model`, with `crates/kernels-sys` and `crates/sched`): Ornith-1.5-35B-A3B
  and Qwen3.6-35B-A3B. A static per-model plan, repacked int8 `i8mm` kernels, tiled attention,
  batched prefill, MTP speculation depth 1 and prefix/session reuse.
- **`--engine flash`** (`crates/qwen4exp`): Qwen3.8-Flash-Next (125B MoE). Dense weights in RAM,
  experts streamed from NVMe through a cache, `O_DIRECT` reads on a dedicated IO core, memory
  admission measured before start.

- **`--engine qwen4`** (also built by the `flash` feature): Qwen4-35B-A3B text inference with
  mapped experts and SSD-backed n-gram embeddings. See [registering the GGUF](docs/SERVE.md#qwen4-35b-a3b-on-snapdragon).

`--engine stub` serves the tokenizer and chat template only, with no weights; the model-free tests
and `tools/openai-contract` use it.

## Requirements

- Linux on aarch64. The packaged binaries target ARMv8.6-A cores with dotprod, i8mm, fp16 and
  bf16. The Snapdragon X Elite (X1E80100) is the original performance baseline. Native
  Qwen4-35B-A3B text inference at 16K context is also verified on the Lenovo IdeaCentre Mini
  01Q8X10 (Snapdragon X Plus X1P42100).
- CPU by default. The release binaries also include an opt-in zero-dependency Vulkan 1.2 W8
  block-32 prefill path (`--oxe-gpu-prefill vulkan`, dynamically loading `libvulkan.so.1`) for
  Adreno GPUs, and opt-in BYO-SDK Hexagon v73 HMX host support (`--oxe-npu-prefill device`,
  dynamically loading open-source `libcdsprpc.so`; no Qualcomm Hexagon SDK binaries are bundled).
- Model weights are not part of this repository: bring your own GGUF files.

## Install from a release tarball

Each [release](https://github.com/oxstack/oxe/releases) has one Linux aarch64 tarball, built by
GitHub Actions from the tagged source (`.github/workflows/release.yml`). It unpacks to a directory
named after the tarball, holding `usr/bin/oxe`, `usr/bin/oxe-server` and
`usr/bin/local-ai-memlat-boot`, the licences and a `README.txt` that records the source commit,
the workflow run, the toolchain and the minimum glibc.

```sh
sha256sum -c SHA256SUMS
gh attestation verify oxe-vX.Y.Z-linux-aarch64.tar.gz --repo oxstack/oxe \
  --signer-workflow oxstack/oxe/.github/workflows/release.yml
tar xzf oxe-vX.Y.Z-linux-aarch64.tar.gz
cd oxe-vX.Y.Z-linux-aarch64
./usr/bin/oxe --version
```

The attestation states that this repository's release workflow built the tarball and from which
commit and tag; it needs GitHub CLI 2.49 or newer. `SHA256SUMS` lists the tarball's SHA-256, and
`README.txt` inside it lists the SHA-256 of each binary.

**Rolling dev builds.** Every push to main publishes a `dev` prerelease
(`.github/workflows/dev-build.yml`), signed and sum-checked the same way.
`tools/lab/dev-update.sh` installs the newest one under `~/.local/state/oxe/dev-builds/default/`
and switches its `current` symlink; it does not touch `PATH` or any stable install.

## Build from source

Linux aarch64, Rust (CI pins 1.99.1 in `tools/ci/setup_toolchain.sh`) and GCC 16 for the vendored C
kernels. `.cargo/config.toml` sets `target-cpu=oryon-1`; change it for another core (the per-target
setting and the owner gate are in [docs/CPU-TARGET-AND-PLACEMENT.md](docs/CPU-TARGET-AND-PLACEMENT.md)).

```sh
cargo build --release --locked -p server --bin oxe-server
cargo build --release --locked -p oxe-cli --bin oxe
```

The model-free tests are the workspace minus the Flash crate:

```sh
cargo test --release --locked --workspace --exclude qwen4exp
```

The ARM64 release includes the native Flash and Qwen4 CPU engines. To reproduce that
server from public sources, install CMake and Ninja alongside GCC and Rust, then run:

```sh
export OXF_GGML_PROD="$PWD/target/ggml-prod"
tools/ci/build_ggml_prod.sh "$(mktemp -d)"
cargo build --release --locked -p server --bin oxe-server --features flash
```

## Quick start

Register a model, then serve it:

```sh
oxe models add            # register a GGUF file; see docs/SERVE.md
oxe serve                 # OpenAI-compatible server on 127.0.0.1:8090
```

Model arguments, cache and API-key handling are in [docs/SERVE.md](docs/SERVE.md). Use it from
`ox` as a local provider:

```sh
ox provider add oxe --base-url http://127.0.0.1:8090/v1 --wire chat_completions --env-key OXE_API_KEY
```

`oxe-server` binds `127.0.0.1` by default, accepts only loopback `Host` names and refuses a
non-loopback bind without an API key file (`--api-key-file` or `OXE_API_KEY_FILE`).

## MEMLAT boot tool

`local-ai-memlat-boot` selects and falls back between a MEMLAT device-tree overlay and the stock
boot default, and rebuilds the overlay across kernel updates. It is a native binary with no Python
runtime dependency; installation, the policy file and the hooks are described in
[crates/memlat/README.md](crates/memlat/README.md). Selecting MEMLAT changes how the laptop boots,
so install it only with the policy you mean to run.

## NPU crates and the Hexagon SDK

The NPU host transport (`crates/oxn`, `npu/oxn/host/oxn_host.{c,h}`, `crates/image-npu`) is MIT
licensed and compiles against the open-source BSD-3
[`qualcomm/fastrpc`](https://github.com/qualcomm/fastrpc) ABI headers (`FASTRPC_INC`, fetched via
`tools/ci/fetch_fastrpc_inc.sh` in release builds). The release `oxe-server` binary ships with
`flash-npu-device` host support precompiled so users who already hold a Qualcomm Hexagon SDK
installation can enable `--oxe-npu-prefill device` without rebuilding from source. `libcdsprpc.so`
is loaded lazily via `dlopen()` only when `--oxe-npu-prefill device` is explicitly passed. No
Qualcomm Hexagon SDK, QAIRT headers, IDL, stubs, shells, or DSP skeletons are part of this
repository or its release tarballs.

### Replicating Qwen4-35B-A3B + MEMLAT + Hexagon NPU prefill on Snapdragon X

On a 32 GiB Snapdragon X machine (e.g. Lenovo IdeaCentre Mini 01Q8X10, X1P42100 Purwa) running
Linux aarch64:

1. **Install `oxe` + `oxe-server` and the user systemd service.**
   Extract the `linux-aarch64` release tarball into `~/.local/bin/` (or build from source), then
   install the user unit so `oxe serve` runs in the background with `MemorySwapMax=0`:

   ```sh
   install -Dm644 packaging/systemd/oxe.service ~/.config/systemd/user/oxe.service
   systemctl --user daemon-reload
   ```

2. **Enable MEMLAT (SCMI `protocol@80`) for full LPDDR5X bandwidth.**
   Without SCMI memory-latency scaling (`ddr` / `llcc` / `ddr-qos` devfreq devices), LPDDR5X
   bandwidth is capped well below hardware limits (~90 GB/s vs ~127 GB/s on Purwa). On supported
   Hamoa laptops use `local-ai-memlat-boot` ([crates/memlat/README.md](crates/memlat/README.md));
   on Purwa boards whose upstream DTB does not yet include `/firmware/scmi/protocol@80`, apply a
   matching MEMLAT DTB overlay (or boot pre-hook that regenerates it on kernel updates) and verify
   `/sys/class/devfreq/{ddr,llcc,ddr-qos}` are active.

3. **Register `UD-Q4_K_S` (or `UD-IQ3_S` / `UD-IQ2_M`) with `--engine qwen4`.**
   The `qwen4` engine stores compact K/V (`Q8_0` K + `Q4_0` V, `kv_bytes_per_position = 11520` /
   ~`12.7 KiB/tok` total, saving ~1.0 GiB at 64K context vs F16), streams the 11.5 GiB n-gram
   embedding table via async `io_uring` `O_DIRECT` with a bounded 64 MiB Clock row cache,
   auto-sizes an in-RAM routed-expert LFU cache (with zero-barrier L1-fused decode, LPT-sorted
   lock-free prefill waves, ARMv8.6 `i8mm` `SMMLA` kernels for `Q4_K`/`Q5_K`/`IQ4_XS`/`IQ3_S`,
   and 4-worker `io_uring` `O_DIRECT` reads for misses), and enables built-in `blk.40` MTP
   speculative tree decoding (with expert-aware tree cost model, fused catch-up + draft `i=0`,
   32K cross-turn prompt-lookup drafting, and persisted `blk.40` KV inside SSD prefix-cache
   snapshots) by default. Register the GGUF with `oxe models add` (see
   [docs/SERVE.md](docs/SERVE.md#qwen4-35b-a3b-on-snapdragon)), use `--ubatch-size 2048` (with
   Hexagon NPU DualPipe) or `--ubatch-size 512` (CPU-only) plus `--prefix-cache` for fast repeat
   TTFT, and start the service:

   ```sh
   systemctl --user enable --now oxe.service
   ```

4. **Optional: enable Adreno Vulkan W8 prefill (`--oxe-gpu-prefill vulkan`).**
   Built into the public `flash` binary with zero build-time Vulkan SDK dependencies (dynamically
   loads `libvulkan.so.1`, embeds its SPIR-V W8 block-32 shader at `1.0625 B/weight` — 1.9× less
   RAM than FP16, zero-dequant direct `Q8_0` transpose — and uses
   `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC` so every linear stays within Adreno Turnip's 128 MiB
   `maxStorageBufferRange`). Pass `--oxe-gpu-prefill vulkan` (or `auto`) to run Adreno concurrently
   with the Oryon CPU cores — or combine with `--oxe-npu-prefill device` for simultaneous
   **tri-heterogeneous CPU + Hexagon HMX + Adreno Vulkan** prefill while keeping 256/256 experts
   100% resident (`0.33 GiB` W8 in TRI mode, `0.66 GiB` standalone). Note that on smaller Adreno
   X1-45 parts (Purwa X1P-42-100), `--oxe-npu-prefill device` alone is typically fastest due to
   shared LPDDR5X/TDP contention with Oryon + Hexagon HMX. Any Vulkan error latches permanent CPU
   fallback.

5. **Optional: enable Hexagon v73 HMX prefill offload (`--oxe-npu-prefill`).**
   The public `linux-aarch64` release tarball already builds `oxe-server` with
   `--features flash,flash-npu-device` (MIT host code + BSD-3 `qualcomm/fastrpc` ABI headers; no
   Qualcomm SDK binaries are bundled). For the CPU emulator test path (no SDK needed):

   ```sh
   export OXF_GGML_PROD="$PWD/target/ggml-prod"
   cargo test --locked -p qwen4exp --features npu-prefill --lib
   ```

   For live CDSP hardware offload, install your distro's open-source `fastrpc` package
   (`libcdsprpc.so`), obtain `fastrpc_shell_unsigned_3` (matching your device's booted
   `qccdsp8380.mbn` firmware build ID) and your v73 DSP skeleton (`liboxn_skel_v73.so`) under your
   own Qualcomm Hexagon SDK licence, and run the BYO-SDK helper script:

   ```sh
   tools/setup-hexagon-npu.sh \
     --shell /path/to/fastrpc_shell_unsigned_3 \
     --skel  /path/to/liboxn_skel_v73.so
   ```

   **Building DSP skeletons directly on ARM64 Linux (`qemu-x86_64`):** Qualcomm's official
   [Hexagon SDK 6.7.0.0 Linux archive](https://softwarecenter.qualcomm.com/api/download/software/sdks/Hexagon_SDK/Linux/Debian/6.7.0.0/Hexagon_SDK_Linux_6.7.0.zip)
   ships x86_64 `hexagon-clang` / `hexagon-sim` toolchains under Qualcomm's licence. On an ARM64
   Snapdragon Linux host with `qemu-user-static` + `binfmt_misc` and an x86_64 sysroot
   (`QEMU_LD_PREFIX`), `hexagon-clang` and `hexagon-sim` run transparently on-device to compile and
   simulate v73 DSP skeletons against `npu/oxn/common/{oxn_proto.h,oxn_check.h,oxn_moe_check.h}`
   with zero x86_64 build machine required. To load a user-local skeleton without touching
   `/usr/share/qcom/hexagon/v73`, place `liboxn_skel_v73.so` in `~/.local/lib/oxe/dsp/` and add
   `DSP_LIBRARY_PATH = "/home/$USER/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"` under
   `[environment]` in `~/.config/oxe/models.toml`.

   (To build `oxe-server` from source with Hexagon device prefill enabled instead of using the
   release tarball:)

   ```sh
   export OXF_GGML_PROD="$PWD/target/ggml-prod"
   tools/ci/fetch_fastrpc_inc.sh /tmp/fastrpc
   export FASTRPC_INC=/tmp/fastrpc/inc
   cargo build --release --locked -p server --bin oxe-server --features flash,flash-npu-device
   ```

   Add `--oxe-npu-prefill device` to the model's `arguments` in `~/.config/oxe/models.toml`, and
   add an `[environment]` table (since `oxe serve` clears ambient environment variables when
   spawning `oxe-server`):

   ```toml
   [environment]
   OXN_ATTENDED = "1"
   FASTRPC_LIB = "/usr/lib/libcdsprpc.so"
   ```

   Then run `systemctl --user restart oxe.service`.

   - `device` (or `device:w8`): fuses GDN `attn_qkv + attn_gate` and shared-expert
     `ffn_gate_shexp + ffn_up_shexp`, packs 325 dense trunk / HyperConnection / shared-expert /
     `blk.40` MTP projections in W8 (~1.82 GiB DMA-buf), and runs **DualPipe two-microbatch
     CPU↔HMX prefill** (`OXE_DUAL_MICROBATCH=1`, optimal at `--ubatch-size 2048` = `1024 + 1024`
     halves) alongside:
     - **In-VTCM `OXN_OP_HC_CHAIN` (op 16, capability bit 2)**: chains `hc_down → scale(0.25)·SiLU
       → hc_up` keeping intermediate activations 100% inside Hexagon's 8 MiB VTCM (eliminating
       redundant DRAM round-trips and halving Phase-1 HMX RPCs; safely falls back on v0.4.0 skels).
     - **Fused routed-MoE Hexagon HMX offload (`OXN_OP_MOE_FFN = 15`) + zero-copy `rpcmem` hot
       experts (`MOE_F_PER_EXPERT_WSLOT`, capability bit 1)**: maps 11–12 hottest experts/layer
       (~0.78 GiB in 128 MiB slabs within a 3.0 GiB safe PD cap, 0 net extra RAM) directly in
       zero-copy `rpcmem` while staging remaining experts in 2-batch pipelined buffers, supporting
       `ub=2048` via multi-descriptor splitting across `block_lut4_r4`, `Q4_K_8x8`, and `Q5_K_8x8`.
       Optional hot-slab refusal cleanly rolls back without poisoning the live NPU session.
     - **Lossless decode, verify & memory optimizations**: fused `hc_norm + hc_inject` and `hc_up`
       FP16 unpack, row-slab fused multi-step GDN (`fg_gdn_steps_x4_{linear,tree}`), inline
       zero-futex PLE decode cache hits, expert-aware speculative tree cost model, 2-level
       per-cluster spin barrier for 12-core X Elite, reclaimed prefill scratch, trimmed 128 MiB NPU
       staging, and dead QSA `ik_l` elimination (`12.7 KiB/tok` KV).

     Measured `v0.4.1` steady-state (6.8K–6.9K real Rust source prompts, `--ctx-size 65536`,
     `--ubatch-size 2048`, MEMLAT active, 0 fallbacks, 0 errors):
     - **Snapdragon X Elite (Lenovo Yoga Slim 7x, 12-core Hamoa, 32 GiB LPDDR5X-8448, `UD-Q4_K_S`, CPU + Hexagon HMX)**:
       **`373.8 tok/s`** mean prefill (**`377.4 tok/s`** peak, **`+14.1%`** vs `v0.4.0` `327.7`
       and **`+38%`** vs `v0.3.4`), **`336.7 tok/s`** cold prefill (`+19.8%`), **`54.2 tok/s`**
       mean 6.8K decode, **`21.10 GiB`** steady RSS (**`−1.29 GiB`** vs `v0.4.0`); **`128K`**
       context verified live with **`10.9 GiB`** system RAM free.
     - **Snapdragon X Plus (Lenovo IdeaCentre Mini 01Q8X10, 8-core Purwa, 32 GiB LPDDR5X-8448, CPU + Hexagon HMX)**:
       - **`UD-Q4_K_S`**: **`308.7 tok/s`** mean prefill (**`310.0 tok/s`** peak, **`+17.0%`** vs
         `v0.4.0` `263.8`), **`45–52 tok/s`** 6.9K decode, **`53.0 tok/s`** Rust code (peak
         **`84.5 tok/s`**), **`55.7 tok/s`** Rust edit (peak **`71.8 tok/s`**), **`21.05 GiB`**
         steady RSS (**`−0.51 GiB`**); **`128K`** context verified live with **`11.2 GiB`** free.
       - **`UD-IQ3_S` (`block_lut4_r4`)**: **`322.7 tok/s`** mean prefill (**`323.4 tok/s`** peak,
         **`+11.5%`** vs `v0.4.0` `289.5`), **`295.5 tok/s`** cold prefill (`+15.7%`),
         **`18.85 GiB`** steady RSS (**`−1.28 GiB`** vs `v0.4.0`), **`43–54 tok/s`** decode.
   - `device:fp16`: stores priority trunk projections in FP16 (up to 3.0 GiB budget) for slightly
     higher prefill throughput at ~1 GiB less expert-cache headroom.
   - **Licensing note for end users**: `oxe-server` and `crates/oxn` are MIT-licensed and use only
     the open-source BSD-3 [`qualcomm/fastrpc`](https://github.com/qualcomm/fastrpc) headers/runtime
     (`libcdsprpc.so`). Qualcomm's proprietary `fastrpc_shell_unsigned_3` and any Hexagon DSP
     skeleton compiled against the Qualcomm Hexagon SDK (`liboxn_skel_v73.so`) are **never**
     redistributed here — install the Qualcomm Hexagon SDK under Qualcomm's own terms and supply
     those two files locally.
   - Any CDSP/FastRPC error latches permanent CPU fallback for that session without failing
     requests.

## Layout

```
crates/
  kernels-sys/        cc build of the vendored ggml kernel subset, FFI and reference tests
  gguf/               mmap GGUF reader
  sched/              pinned thread pool, spin barrier, LPT balancer
  model/              MoE descriptor, load-time repack, static plan, MTP, attention
  tokenizer/ chat/    GGUF BPE tokenizer; chat templates and tool-call parser
  server/             oxe-server (engines: stub, oxe, flash)
  oxe-cli/            oxe: serve, models, gen, trace, compare, verify, bench, cache
  qwen4exp/           Flash graph, expert cache, IO queue (feature flash)
  memlat/             local-ai-memlat-boot
  int8-gemm/ image-*/ oxi image engine work (experimental)
  oxn/                NPU host API and CPU emulation of the HMX GEMM contract
vendor/               verbatim extracts, each with its own PROVENANCE.md
docs/                 environment table, portability probes, engine notes
```

The environment variables of the engine are documented in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).
The local HTTP completion backend design is [docs/EXTERNAL-ENGINE-CONTRACT.md](docs/EXTERNAL-ENGINE-CONTRACT.md)
(design only). Historical engine notes are in [docs/lab-notes/](docs/lab-notes/).

## Correctness

Every change declares its class before it is measured: **lossless** (bit-identical logits or state
against the reference or the previous path), **reorder** (different float order, mean KLD within
twice the reference's own batch noise) or **lossy** (opt-in only). Bit identity is the bug
detector. [CONTRIBUTING.md](CONTRIBUTING.md) states the measurement rules and the checks a pull
request runs.

## Issues

Open work is tracked as issues: #27 for local model handling and #28 for engine performance and
hardware. Report security problems as described in [SECURITY.md](SECURITY.md).

## Licence

MIT; see [LICENSE](LICENSE). Copyright (c) 2026 Oscar Nordström (n0rpan).

Vendored code keeps the licence of its source: `vendor/ggml-subset/` and `vendor/ggml-flash/` are
MIT, and the image crates port code from stable-diffusion.cpp (MIT). Code ported from llama.cpp is
named in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights, vendor runtimes and the Hexagon
SDK are not included and have their own terms.

Snapdragon and Hexagon are trademarks of Qualcomm Incorporated. This is an independent project,
not affiliated with, sponsored by, or endorsed by Qualcomm.
