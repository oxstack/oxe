# Qwen4 conversation across a Klein generation

14 December 2026 · Snapdragon X Plus 8c (X1P42100), 32 GiB, Linux aarch64, cma=2G

## Live result

**The same chat process reused all 39 live tokens.** Turn two returned `resume_src=live`, `cache_n=39`, `prompt_n=23` and `resume_ms=0` for a 62-token rendered prompt. The 23 tokens are the appended suffix. Turn one reported 37 prompt tokens and three generated tokens. The engine held 39 positions at hibernation, so the reuse denominator is the live position count. The response was “Astra.”.

| Event | HTTP wall time or control duration | Chat RSS (KiB) | System CmaFree (KiB) |
| --- | ---: | ---: | ---: |
| Before first request | — | — | 581,400 |
| Turn one including startup | 26.4114 s | 10,053,064 | 1,408 |
| After 12 s of background loading | — | 15,627,096 | 0 |
| Hibernation complete | 1,389.24 ms | 3,603,784 | 566,416 |
| Generation including hibernation | 348.7998 s | 3,679,700 | 544,000 |
| 300 ms after PNG delivery, image process gone | — | 3,679,704 | 544,000 |
| Turn two including wake | 18.6312 s | 8,934,248 | 1,408 |
| Four seconds later | — | 13,290,256 | 1,368 |

The supervisor measured 16,002,146,304 → 3,690,274,816 bytes of chat RSS, a 76.94% reduction (14.90 → 3.44 GiB). The initial auto-sized expert cache held 198 of 256 experts per layer. The repacked anonymous dense arena alone occupied 2,381,824 KiB during sleep. This run missed the 1–2 GiB target. Reopening the accelerator and loading cold expert weights still cost time. Turn two spent 11,338.77 ms on the suffix and 5,719.08 ms on four output tokens. The server reported 0.014375 ms for restore. The control duration includes the authenticated call and memory probes.

The image was a 256×256 PNG of a red fox among snowy trees. SHA-256 was `e04d1dc6738736e4502823ed78f6bd3dbd47c2fef83abd8d8d9e0738edd45611`. Observed peak VmHWM was 15,689,392 KiB for chat and 6,021,716 KiB for the image worker.

The monitor sampled procfs and the test cgroup every 50 ms. All 7,984 samples showed `memory.swap.max=0`, zero bytes of cgroup swap and 0 KiB per-process VmSwap. Chat closed its CDSP descriptor before the image worker opened its own. The image process released its descriptor after text encoding. Chat opened the device again on wake. There was no observed overlap. System-wide CmaFree varied between 0 and 566,652 KiB during the image job. Those readings do not establish complete recovery of the 2 GiB pool. After test shutdown and restoration of the installed service a later reading was 1,949,056 KiB and `GET /v1/models` returned HTTP 200.

## Repeat with a larger resident cache

The checked-in live test passed with `--warmup 35 --steps 1`. This separate run used the same prompt, model aliases and seed. The expert cache held 241 of 256 experts per layer. The supervisor measured 19,801,808,896 → 4,168,232,960 bytes of chat RSS (18.44 → 3.88 GiB) in **552.05 ms**. Turn one took 9.8638 s, the one-step image request took 116.1991 s and turn two took 9.9028 s. The same PID returned `resume_src=live`, `cache_n=39` and `prompt_n=23` again. Chat RSS was 9,603,376 KiB at the second response. The 256×256 PNG SHA-256 was `4f9518a1c70cc8158c7d03cd404bda54dcd6de890898f090c45d3bbf8f80876b`.

CmaFree started at 1,953,152 KiB, fell to 3,456 KiB before the switch and reached 1,820,032 KiB during image execution. The test observed the CDSP descriptor move from chat to the image worker and back. The encoder recorded 24 NPU calls and 31,219 µs of DSP time. Cgroup peak swap stayed zero. Immediately after restoring the service CmaFree was 1,877,376 KiB and the model list returned HTTP 200.

## Scope

This is a development build. The test used a dedicated user service with `MemorySwapMax=0` and no hard memory limit. The regular service was stopped with systemd first. A local wrapper passed the packaged DSP directory and the platform shell directory to FastRPC and captured worker stderr. The HTTP client used one session header on `127.0.0.1:8090`. Workspace builds overlapped this run, so the wall times describe this run only.

The strict chat alias used Qwen4-35B-A3B UD-Q4_K_S with the BF16 DFlash2 GGUF, 65,536 context slots, ubatch 2048, device prefill and eight checkpoints. The empty prefix store had a 256-token save threshold. The first user asked for the single project name Astra. The next request appended the assistant message and a question about that name. This tests a short live prefix. Long prompts and 16 GiB hosts remain unmeasured.

The image request used `klein:fast`, four steps, seed 7 and the prompt “A red fox in snowy pine trees, watercolor”. The local manifest enabled `npu_encoder`. Hexagon v73 ran 24 W8 text projections with 296,222,720 placed weight bytes, 31,240 µs reported DSP time and zero activation range fallbacks. CPU handled 165 other encoder calls, the reference transformer and the VAE. The encoder releases the device before denoising. These counts come from the encoder's own backend statistics.

## Files

All three public files were downloaded without credentials and checked against their Hugging Face LFS SHA-256 values. The VAE reader maps Diffusers tensor names to the decoder's native format without rewriting the file.

| Component | SHA-256 |
| --- | --- |
| [Klein Q8_0](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF/blob/main/flux-2-klein-4b-Q8_0.gguf) | `24a812e8f9b640e21c784164ea48571d8017ca22873696f4badeeabb006d509c` |
| [Qwen3-4B Q8_0](https://huggingface.co/unsloth/Qwen3-4B-GGUF/blob/main/Qwen3-4B-Q8_0.gguf) | `eed555233267a33c7e8ee31682762cc7751b3f6d224039086e0e846f05fffa5d` |
| [FLUX.2 VAE](https://huggingface.co/unsloth/FLUX.2-VAE/blob/main/split_files/vae/flux2-vae.safetensors) | `d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5` |

## Local package smoke test

The workspace reports version 0.6.0, so the local packaging test used that version. No release was published. With the production ggml build and public FastRPC headers and license set as in the release workflow, the build used `flash-npu-device` and the following packaging command.

```sh
BUNDLE_OPEN_LLVM=1 tools/ci/package.sh oxe v0.6.0 "$dist" target oxe oxe-server local-ai-memlat-boot
sh install.sh --check
sh install.sh --dry-run
sh tools/ci/test_install.sh
```

The archive SHA-256 was `0c5bee1b720a4569402aa462e862c1139be8ad9ce31e11eda42b9bfecdc97767`. The open LLVM build checked 100 T0 symbols and found zero HVX instructions. The bundled `liboxn_skel_v73.so` SHA-256 was `bce6b743e57d75f063c1c13c03ca596d7fa022cd63d15d1393ea6125022b4edc`. The hardware probe, dry run and installer fixtures passed. A separate isolated `--no-service` install used the real archive with the installer tests' offline download and attestation doubles. The staged binaries matched the build byte for byte and reported version 0.6.0. A local archive has no GitHub release attestation. The build needs no proprietary SDK. Runtime still requires device firmware, a compatible platform shell and FastRPC.

## Repeating the HTTP test

Use a dedicated config pointing to this build, an empty prefix store and the models above. Start with the normal service active and reserve the device for the run. The test checks the live process, RSS drop, swap policy, PNG dimensions and prefix reuse. CMA is a system-wide observation and can fluctuate as other processes allocate memory.

```sh
(
  set -e
  trap 'systemctl --user start oxe' EXIT
  systemctl --user stop oxe
  systemd-run --user --scope -p MemorySwapMax=0 \
    python3 -I tools/ci/test_chat_image_live.py "$config" chat klein:fast /tmp/fox.png
)
curl --retry 8 --retry-connrefused -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8090/v1/models
```
