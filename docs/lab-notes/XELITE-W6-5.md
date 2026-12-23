# W6-5 · Snapdragon X Elite

Measured on physical hardware from base `aea675f8` with the changes in this branch.
All probes ran attended with `OXN_ATTENDED=1`, a 24 GiB memory limit and
`MemorySwapMax=0`. The workloads are synthetic. No model downloads were needed.

## Hexagon v73

The native open LLVM build audited 248 Thread 0 symbols and found zero HVX
instructions. Both opcodes already had DSP stream handlers. Each 64-byte
command carries 14 argument words. The 64-entry ring separates command,
request, response and acknowledgement into four cache lines per entry.
The host publishes the request after the command. The DSP drains DMA and
cleans the response before acknowledging. The host acquires the sequence
before reading the response and checks the opcode, magic and status.
The DSP exits on a command error. The existing host path distinguishes
argument rejection from sticky failures and only retries an unconsumed
command after a clean idle expiry. No fault injection was performed.
Nano admission still covers packing through readback on the shared bank.

The ignored `oxn` integration test `nemo_ring_abba` uses one session with
`OXN_DOORBELL=auto`. Each block warms once, poisons the output and times
256 synchronous API completions, including four full turns of the ring
in B. A disables streaming. The measured invoke deltas were 256, 0, 0, 256
for each opcode. Worker startup and shutdown are outside the timing.

| µs/op | A sync | B ring | B ring | A sync |
|---|---:|---:|---:|---:|
| 27 · MXFP4 MoE, K=FF=64, one expert and route | 86.067 | 22.510 | 22.348 | 83.703 |
| 28 · GDP, T=2, H=1, DK=64, DV=32 | 96.259 | 33.959 | 37.277 | 93.624 |

Final FP32 output bits matched across all four blocks for each operation,
including GDP state. Process DMA-BUF descriptor bytes from
`/proc/self/fdinfo` were 0 before open, 86,016 live and **0 after explicit
close**. The session reported 73,728 mapped bytes. This tracks process
descriptors only and cannot exclude retained references elsewhere in the kernel.

## Adreno KV8

The installed driver did not advertise `VK_EXT_external_memory_host`.
The engine used coherent staging. Direct import latency and end-to-end
zero-copy speed remain unmeasured. On supporting drivers both full layer
ranges must import successfully. Misalignment, unsupported memory types,
pipeline failure or an oversized range retain the staged path.
`OXE_VK_ZEROCOPY=0` disables import.

The ignored `packed_verify_abba` test uses eight queries, 16 heads, two KV
heads and D=128. A splits KV8 on each iteration. B preloads the packed rows
into ordinary Vulkan buffers before timing to exercise the same shader and
bindings as direct import. Each block warms once and times 32 passes including
submission, fence and CPU suffix merge. Q staging and descriptor setup are
excluded. The packed and split outputs were finite and bit-identical.

| Attention ms/layer | A staged | B preloaded | B preloaded | A staged |
|---|---:|---:|---:|---:|
| 257 prefix tokens | 0.3529 | 0.3449 | 0.4523 | 0.4504 |
| 8,193 prefix tokens | 4.2645 | 3.9832 | 3.9874 | 4.2947 |

A separate staged tree test at 4,103 and 4,096 tokens measured maximum
absolute Q8 errors of 3.353e-8 and 4.098e-8 against the FP64 reference.
Against the CPU Q8 kernel, the differences were 2.494e-4 and 2.737e-4,
above 1e-5. The strict guard below keeps that difference out of strict decoding.

Regenerate the packed loader with `python3 tools/gen_vk_verify_kv8.py`.
It changes the scale and payload addressing in the embedded verify shader
and runs SPIR-V validation for Vulkan 1.2.

## Verify scheduling and strict isolation

The ignored `live_verify_schedule` test runs with `OXE_VK_ATTN=1` and
`OXE_VK_VERIFY=1`. It uses four CPU threads and a six-layer synthetic MoE
fixture with eight heads, one KV head, D=128 and a 64-token vocabulary.
Before the strict guard, forcing staged GPU verify disagreed with plain
CPU decoding on two of eight greedy IDs at 257 and one at 3,073. Strict
KV8 now stays on CPU even with the override. All eight IDs matched plain
steps at both lengths after the change.

Fast-mode A writes local KV before staging. B defers those writes to the
interval between the staging barrier and the final fence barrier. The GPU
only reads the prefix. Full logits were finite and bit-identical between
schedules. Each block warms once and verifies 48 eight-lane batches,
restoring the same prefix each time. Rates count verified lanes including
restore time. They do not measure sustained generated tokens.

| Verify tok/s | A serial | B overlap | B overlap | A serial |
|---|---:|---:|---:|---:|
| 257 prefix tokens | 2944.148 | 4411.553 | 4555.607 | 3576.002 |
| 3,073 prefix tokens | 783.196 | 785.019 | 810.125 | 819.291 |

The short run was noisy across repeats and long-context overlap did not
consistently win. The alternate schedule remains test-only.

## Split greedy head

The base still ran the callback before submitting the GPU prefix for
6–16 rows with a CPU suffix. The prefix now starts first. The callback
and suffix still use the same CPU team in sequence. The attended
`native_rotated_head_parity_split` test checks ties, suffix winners,
callback count and plan reuse after callback failure.
