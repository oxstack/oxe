# Wave 3B | Fish speech on Snapdragon X Elite

The experimental Q4 path beat real time on eight of ten live WebSocket
turns. Both prompts had median RTF below one. Keep the socket open and
allow playback buffering for the slower turns.

| Prompt | Median RTF | Range | Median ms/frame | Median TTFA, server / client | Under 1.0 |
|---|---:|---:|---:|---:|---:|
| Hello world! | 0.967 | 0.947–1.057 | 44.93 | 129.2 / 129.8 ms | 4/5 |
| The sun is shining. Let's go for a walk. | 0.985 | 0.975–1.006 | 45.76 | 196.2 / 196.6 ms | 4/5 |

## Try it

Use the [Wave 2 research assets and catalog](V071-FISH-AUDIO-REALTIME-WAVE2.md).
Set `OXE_FISH_Q4=1` on the listener before starting it. Omit it for the
ten-book Q8 and FP32 reference. Both use the same HTTP and WebSocket
requests. A fresh socket or HTTP request still loads and checks the weights.
Reuse the socket to amortize that cost.

For a local check on Linux ARM64 with I8MM and dot product, systemd user
services, Rust, Node 22+ and port 18090 free, run

```sh
sh tools/audio/wave2.sh "$HOME/.cache/oxe/s2-pro-1de9996" q4
```

The runner checks discovery and fixture transport, then requires each
WebSocket result to match a separate HTTP WAV sample for sample. It prints
the private WAV directory. The transcript delta echoes the input. Check
intelligibility separately with a speech recognizer.

## What changed

* S2-Pro uses signed four-bit transformer weights with one FP32 scale per
  128 weights and Q8 activations. The packed halves feed SDOT directly.
  Embeddings and heads stay Q8. This is a custom in-memory layout.
* The experimental mode predicts eight of ten books and uses those same
  eight for feedback and synthesis. It prevents a fourth consecutive
  identical semantic ID. EOS remains eligible. These choices change speech.
  Four books gave fast frames but an unintelligible short utterance.
* The learned causal DAC uses row-scaled INT8 projections and SMMLA
  convolution tiles. A one-frame queue feeds a separate decoder pool on
  up to four spare CPUs. With no spare CPU decoding runs inline.
* Session setup precomputes KV for the fixed 14-token instruction only.
  Each response starts with fresh user KV, audio history and filter phase.
  The 128-frame cap still limits speech to 5.94 seconds.

## Checks

The FP32 reference still matches the Wave 2 contiguous NumPy samples
within 6.56 × 10⁻⁷ on the two-frame split test. That bound applies only to
the reference. Tests also check the signed nibble order, a packed
convolution against FP32, and exact grouped attention across thread counts.
The default Q8 path reproduced the [Wave 2 WAV digest](V071-FISH-AUDIO-REALTIME-WAVE2.md)
for “Hello world!” on both transports.

## Measurement

[Measured code](https://github.com/oxstack/oxe/tree/e524af590621b8392197a78bc64a315258270cf9),
Linux ARM64 on Snapdragon X Elite X1E-80-100, 32 GiB, CPU only, release
build with LTO off and 16 codegen units. The listener uses eight S2 cores
and four DAC cores. Each learned frame spans 2,048 samples at 44.1 kHz,
or 46.44 ms. Streaming PCM is mono 24 kHz signed 16-bit.

RTF divides elapsed generation time through completion by delivered audio
duration. It includes the first frame. TTFA starts at response creation on
a prepared socket. HTTP time includes another cold model load and the full
WAV download. File cache state was uncontrolled.

Each row covers five consecutive responses on one freshly opened socket.
Session creation took 8.98 and 8.82 s. Separate HTTP WAV requests took
10.37 and 13.82 s. Every response matched its prompt’s HTTP PCM exactly.
Both discovery routes returned 200. The listener ran under
`MemorySwapMax=0` with 0 B swap, 2.87 GiB VmHWM and a 2.91 GiB cgroup
peak. After three seconds it held 116.9 MiB RSS and used zero CPU ticks
over the next three seconds. These figures cover the isolated service only.

A separate single-turn check gave 1.054 and 0.948 RTF in prompt order.
The direct generation probe including DAC gave 0.947 and 0.974 at 8+4
cores, 1.057 and 0.976 at 9+3, and 1.021 and 1.040 at 10+2. All probes
used zero-swap units. There is little margin for scheduling delays.

Independent local Whisper base.en on the HTTP WAVs resampled to 16 kHz
returned “Hello World!” and “The sun is shining. Let's go for a walk.”
The same PCM arrived via WebSocket. The two samples establish word
recovery on these inputs. They give no guarantee of naturalness, voice
identity or general accuracy.

| Input | Frames | PCM samples | RMS | Peak (PCM16) | Full scale |
|---|---:|---:|---:|---:|---:|
| Hello world! | 32 | 35,665 | 0.1741 | 25,635 | 0 |
| The sun is shining. Let's go for a walk. | 97 | 108,112 | 0.2458 | 30,833 | 0 |
