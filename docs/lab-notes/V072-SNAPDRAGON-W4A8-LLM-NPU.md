# Ideogram 4.6 repeated-prompt embeddings on Snapdragon X Elite

This [confirmation run](V072-SNAPDRAGON-W4A8-LLM-NPU.json) comes from
[87fe4f9](https://github.com/oxstack/oxe/commit/87fe4f931724c235902205291950fe155adaa3a6).
It predates the port to `a06d6c6`. The four runs used the same binary and
balanced query tiles on Linux aarch64, Snapdragon X Elite (12 cores, 32 GiB),
Hexagon v73. The shared-query switch in the receipt belonged to that lab build.

Each run generated three 512×512 turbo PNGs with five steps, seed 7 and
“A letterpress card reading OXE”. The packed W4A8 weight cache started warm
with group size 128 for the transformer and 64 for the Qwen3-VL-8B encoder.
Timings include PNG response creation and exclude saving the file.

| Shared queries | Median without embeddings | Median with warm embeddings |
|---|---:|---:|
| Off | 50.43 s | 48.14 s |
| On | 50.67 s | 47.89 s |

All 12 PNGs had the same SHA-256. This comparison covers one turbo workload.
With shared queries off, the first encoder call including model hashing took
13.67 s. Three subsequent calls returned all 798,720 finite FP32 values
bit-for-bit with a median of 66.3 ms. Warm reuse saved 2.30 s (4.6%) per image
on that schedule. The cgroup peaked at 9.18 GiB including file cache with zero swap.

Set `OXE_IDEOGRAM_EMBEDDINGS=1` to enable one process-local entry for the
native W4 encoder on Unix. The key includes the immutable encoder GGUF SHA-256,
framed token IDs, backend and precision version, and thread count. The digest
is reused while file identity, size, change time and modification time match.
The entry holds up to 128 framed tokens (26 MiB). No embeddings go to disk.

The [letterpress example](../../crates/image-flow/examples/letterpress.rs)
checks encoder bits before timing images when built with `npu-device` and the
cache enabled. The [original A/B runner](https://github.com/oxstack/oxe/blob/87fe4f931724c235902205291950fe155adaa3a6/tools/lab/snapdragon/letterpress.py)
compares PNG hashes with caching off and on.
