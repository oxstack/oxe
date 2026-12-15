# Hexagon v73 prefill on Snapdragon X Linux

On an ARM64 Linux system with FastRPC and the matching unsigned device
shell installed, use the ordinary installer. It verifies the release
checksum and GitHub attestation before extracting the binaries and optional
open LLVM skeleton. It requires the GitHub CLI.

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh -s -- --model "/path/to/model.gguf"
```

The service selects prefill automatically. The model name defaults to the
GGUF basename without its extension. The base model runs in strict mode.
On Linux ARM64, standalone servers and new `oxe models add` entries for
Nanbeige omit automatic `:fast` and `:turbo` aliases. The
[tier measurements](lab-notes/V072-REAL-FAST-TURBO-TIERS.md) did not show
consistent gains. Existing catalog entries keep their settings. Set
`fast_mode = false` and `turbo_mode = false` and remove explicit mode aliases
to hide them in an existing entry. Check the model list with
`curl -fsS http://127.0.0.1:8090/v1/models`. Check the startup log with
`journalctl --user -u oxe.service -b` to see which backend loaded.

The v73 runtime needs access to `/dev/fastrpc-cdsp`, open-source
`libcdsprpc.so`, CDSP firmware and a matching `fastrpc_shell_unsigned_3`
from the device installation. The shell normally lives under
`/usr/share/qcom/hexagon/v73`. The installer supplies none of those
components. Auto mode can use CPU when the device is unavailable.

## Installation layout

Releases built with the new workflow include
`usr/lib/oxe/dsp/liboxn_skel_v73.so`. The installer places it under
`<prefix>/lib/oxe/<tag>/dsp` beside the versioned server. Existing
`~/.local/lib/oxe/dsp` overrides have priority. The system v73 directory
comes last. If setting `DSP_LIBRARY_PATH` explicitly, include both the
skeleton and shell directories, separated by a semicolon. For supervised
servers see [SERVE.md](SERVE.md). Older release archives still install.

## Build from source without an SDK

Use a checkout on Linux with Git, CMake, Ninja, a C++ compiler, Bash,
Python 3, GNU binutils and coreutils. The first command below builds the
pinned compiler if missing and installs the DSP under your home directory.
Stop a running inference service before replacing a skeleton it uses.

```bash
tools/setup-hexagon-npu.sh --open-llvm --build-llvm --dest "$HOME/.local/lib/oxe/dsp"
```

For build hosts without a device, use the following command instead.

```bash
tools/setup-hexagon-npu.sh --open-llvm --build-llvm --build-only --out /tmp/oxn-open
```

The compiler prefix is `~/.local/opt/oxe-open-llvm-hexagon`. The helper
checks the upstream revision on reuse and refuses to merge into an
incompatible installation. The cold build defaults to three parallel jobs
and one link job. Adjust `CMAKE_BUILD_PARALLEL_LEVEL` to suit the host.
For an existing toolchain omit `--build-llvm` and optionally pass
`--llvm-bin /absolute/path/to/bin`. The DSP link checks the v73 ELF,
firmware imports, HMX packets and T0 disassembly on every build.

The [release workflow](../.github/workflows/release-build.yml) uses
`ubuntu-24.04-arm` with the pinned Fedora container. It caches only the
compiler prefix under the platform and build script hash for this step.
Main seeds that cache. Packaging always recompiles the MIT sources in
fresh staging. No SDK headers, IDL, stubs, shell, cached skeleton or host
LLVM executable goes into the release. See the [ABI notes](lab-notes/ZERO-SDK-OPEN-LLVM-HEXAGON.md)
and [Wave 21 measurements](lab-notes/WAVE21-EXACT-Q4K-HMX-AND-DOORBELL.md).
