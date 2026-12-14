# v0.7.1 research | Fish Audio Realtime1-Mini

**Use this branch to test Oxa transport and measure S2-Pro code generation.**
The server returns a deterministic test signal. It cannot recognize speech or
synthesize a speaking voice. Keep device playback muted during loopback.
The [blueprint](V071-FISH-AUDIO-REALTIME1-MINI-BLUEPRINT.md) gives the model
split, original memory requirements, licenses and release gates.

## Run the loopback

Build on ARM64 Linux or macOS with `cargo build --release --locked -p oxe-cli`.
Save this as `voice.toml`, or add the model table to a copy of the chat catalog.

```toml
version = 1
listen = "127.0.0.1:18090"

[models.voice-test]
kind = "realtime"
model = "dual-ar-fixture-v1"
```

Start `target/release/oxe serve --config voice.toml`. In another terminal run
`node tools/audio/loopback.mjs 18090` with Node 22+. The client checks discovery,
WAV and PCM equality, multipart transcription, invalid audio, clear, commit,
transcript and PCM replay, cancellation and stale audio. It uses no microphone.
Node is only used for the test client.

For a full-width **synthetic** bandwidth run change the model value to
`s2-q8-fixture-v1`. On Linux start it with
`systemd-run --user --scope -p MemorySwapMax=0 "$PWD/target/release/oxe" serve --config "$PWD/voice.toml"`.
Allow 6 GiB of available headroom after chat sleep. The full worker builds
weights before each speech request or WebSocket upgrade. Reuse the socket
across turns. Use `kind = "audio"` for HTTP only. Both kinds reject mode aliases
and arbitrary weights. A voice session owns the existing exclusive operation
lease. Switching uses the image path's hibernate and transient admission,
which can unload a child if sleep fails or frees too little. The next chat
request triggers wake. Clients should close the socket before switching back.

## Oxa contract

The routes live on the authenticated `oxe serve` listener. The private chat
child does not take audio requests. Use the normal bearer key when configured.
Discovery returns `kind` and `oxe_hints` on each audio row in `GET /v1/models`.
`GET /props` lists the same rows in `oxe_hints.audio_models`. Check
`synthetic:true`, `speech:false`, `asr:false`, `realtime`, `backend`,
`sample_rate:24000`, `channels:1`, `format:"pcm16"` and `voice:"fixture"`.
Exclude these rows from automatic speech selection.

* `POST /v1/audio/speech` accepts
  `{"model":"voice-test","voice":"fixture","input":"Timer set.","response_format":"wav"}`.
  Use `pcm` for headerless signed little-endian samples. Both responses stream
  with a known length. Input is 1–128 UTF-8 bytes without control characters.
* `POST /v1/audio/transcriptions` accepts multipart `model`, `file` (the
  canonical 44-byte-header WAV from speech) and optional `response_format`
  of `json` or `text`. Returns `{"text":"Timer set."}` or plain text by
  decoding the fixture pilot. HTTP uploads are limited to 320 KiB and 5 s.
* Native clients connect to `ws://127.0.0.1:18090/v1/realtime?model=voice-test`
  without Origin. This subset uses the beta audio event names. Use plain
  ASCII model IDs. Sessions expire after 300 s, with one active response,
  one committed input, one pending capture and one queued output frame.

After `session.created`, send the following JSON messages individually.
Use base64 PCM from the fixture in place of the placeholder, repeating
append as needed. Each message may contain a client `event_id`.

```jsonl
{"type":"session.update","session":{"turn_detection":null,"input_audio_format":"pcm16","output_audio_format":"pcm16","voice":"fixture"}}
{"type":"input_audio_buffer.append","audio":"<base64>"}
{"type":"input_audio_buffer.commit"}
{"type":"response.create"}
```

Update acknowledges fixed settings with `session.updated`. Append takes
whole samples, with a 64 KiB WebSocket message limit and 128 frames total.
Clear pending data with `input_audio_buffer.clear` → `input_audio_buffer.cleared`.
Commit emits `input_audio_buffer.committed` with an item ID and
`oxe.mel_frames` and `oxe.ticks`. Generation requires
a separate create. For a direct test use
`{"type":"response.create","response":{"instructions":"Timer set."}}`.
Only the fixture treats instructions as literal signal data.

Expect `response.created`, `response.audio_transcript.delta` (one text chunk),
`response.audio_transcript.done`, repeated `response.audio.delta` (base64
in `delta`), `response.audio.done` and `response.done`. Deltas carry
`event_id`, `response_id`, `item_id`, `output_index` and `content_index`.
On interruption flush playout locally and send
`{"type":"response.cancel","response_id":"resp_5"}` using the active ID.
Discard already buffered deltas for that ID. Terminal `response.status` is
`completed`, `cancelled` or `failed`. Read `response.usage.output_audio_samples`
and `response.oxe.{synthetic,ttfa_ms,rtf}`. TTFA runs from create handling
through the first socket send. RTF divides response wall time by emitted
sample duration. Both can be null before any audio. Recoverable errors use
`type:"error"` and `error.{code,message,event_id}`. No server VAD, tool
execution, conversation history or truncation is implemented.

## Native execution and limits

The small fixture uses width 16 and ten additive books. It verifies runs of
up to three previous-frame candidates against causal greedy target rows,
rewinding depth KV on a mismatch. Tests compare every forced rejection
position to serial output. The full runner offers serial, paired and verified depth. Paired batches
the known seed and primary code. Verify also drafts up to two additional
positions from the last frame, dropping speculative KV after a correction.
The full WebSocket fixture uses paired execution. Its fixed
36 + 4 layers, width 2,560, FFN 9,728, 32/8 GQA, slow QK normalization,
RoPE and 4,096-way heads follow the pinned S2-Pro geometry. A slow step
selects among semantic rows and message end. Each frame resets fast KV,
seeds it with slow state, consumes the primary code and emits nine
dependent residuals. Projected rows use signed Q8 weights and activations,
i32 dot reductions and the existing pinned worker pool. Quantization changes
the target. No sampled verifier or reference-quality equivalence is claimed.

Both test profiles decode synthetic vectors through six causal overlap-add
stages (2, 2, 8, 8, 4, 2), carrying history across 2,048-sample native hops.
The test encoder searches residual books. Rate conversion carries fractional
phase. A frequency pilot carries one UTF-8 byte per frame. The full fixture
uses a fixed one-token seed, with input determining duration and pilot.
None of this validates the learned Fish DAC, ATD turn detection,
Thinker embeddings, a speech recognizer or conversational audio quality.

The ATD frontend uses a persistent 24 → 16 kHz polyphase filter, 400-sample
periodic Hann windows with a 160-sample hop and no centering, and 128
area-normalized Slaney filters. The [pinned calibration](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/86d58f08907d3c9f304eff936109f586516fb2d2/mel_calibration.json)
sets the log-power floor and normalization. A 300-frame ring advances
every 32 finalized rows. First tick at 5,360 resampled samples, then every
5,120. Clear and successful commit start new fixture utterances. Tests cover
silence, filter history, arbitrary packet splits and ring wrap. Upstream
feature parity and the learned listener are still open.

## Research weights

On 14 December 2026 the three pinned repositories reported ungated access.
Original weights total 84.93 GiB before the codec on a 30 GiB usable test
host. Read the [S2-Pro license](https://huggingface.co/fishaudio/s2-pro/blob/1de9996b6be38b745688de084d87a5633f714e4e/LICENSE.md)
and the [distribution notes](V071-FISH-AUDIO-REALTIME1-MINI-BLUEPRINT.md#distribution-boundary)
before fetching. Use a private directory outside Git. Allow 10 GB free
disk and at least 6 GiB available memory. Keep research artifacts local.

```sh
sh tools/audio/fetch-s2.sh "$HOME/.cache/oxe/s2-pro-1de9996" && cargo run --release --locked -p audio-realtime --example s2 -- "$HOME/.cache/oxe/s2-pro-1de9996" 8 151673
```

This is a code-generation probe seeded with the voice special token. It
takes pretokenized IDs, caps the total sequence at 1,024 positions and
checks every output code against serial Q8. Pass `--synthetic` instead of
the directory to generate the same tensor shapes deterministically.
The native loader checks both pinned header digests before parsing, checks
BF16 dimensions and contiguous spans against the compiled graph, converts
one row at a time, and verifies whole-shard SHA-256 before use.
No Python, pickle, downloaded code, codec archive or model assets enter
the server. There is no real-weight speech command yet.

## X Elite measurements

Snapdragon X Elite X1E-80-100, 32 GiB, Linux ARM64. Release optimization,
LTO disabled, 16 codegen units. No NPU or GPU. Isolated loopback listener
under `MemorySwapMax=0`. Host swap is separate from service swap.
All TTFA figures below measure first data, excluding microphone time, model
loading, hibernation and playout. These are single runs.

* The small fixture returned 98,081 samples across 88 frames. Server TTFA
  0.43 ms, client 0.68 ms, RTF 0.0067, VmHWM 35.2 MiB. These numbers only
  exercise the test signal and transport.
* Before pairing the two known depth inputs, the full synthetic profile
  measured 83.08 ms server TTFA, 84.02 ms client, RTF 1.814 and 0.26 ms
  cancel acknowledgment over 88 frames. Socket preparation took 4.31 s.
  The listener used zero additional CPU ticks over a three-second idle sample.

### Real S2-Pro acoustic codes

[Build f8e765f](https://github.com/oxstack/oxe/tree/f8e765f2b7d34f19689f441abb99d2fd485f9d58)
on the same X Elite, eight CPU workers. Both original S2-Pro shards
[at 1de9996](https://huggingface.co/fishaudio/s2-pro/tree/1de9996b6be38b745688de084d87a5633f714e4e)
passed SHA-256. The one-token probe produced eight frames. Mean wall
time including the first frame was 84.56 ms serial, 80.88 ms paired and
87.22 ms verified. All 80 code indices matched.

Repeat the longer run with these arguments after the shard directory.

```text
24 151644 872 198 9707 1879 0 151645 198 151644 77091 198 151673
```

This is a 12-ID test sequence containing “Hello world!” and assistant
voice mode. Load, digest and Q8 conversion took 28.992 s. The process
reached 4,490,564 KiB VmHWM (4.28 GiB, sampled every 250 ms), with a
6.1 GiB cgroup peak including file cache, 7 GiB limit and 0 B swap.
All 240 indices matched the serial Q8 path in both comparisons. This
checks internal consistency only. It does not establish upstream BF16
parity, intelligibility or exactness under sampling.

| Execution order | Prompt through first code frame | Mean of next 23 frames | Code-only RTF |
|---|---:|---:|---:|
| Serial | 511.04 ms | 95.75 ms | 2.06 |
| Batched prompt and paired depth seed | 189.08 ms | 80.17 ms | 1.73 |
| Batched prompt and previous-frame drafts | 192.86 ms | 82.08 ms | 1.77 |

The three passes reused the loaded weights with fresh KV. Workspace tests
were running concurrently. RTF here divides the mean subsequent frame
time by 2,048 / 44,100 seconds. No PCM was generated by this probe.
Even the fastest path misses the 46.44 ms budget before the learned
decoder. Do not use these numbers to promise live Fish playback.

### Full synthetic round trip with Qwen4

Final run on f8e765f after workspace tests finished. The isolated listener
used the existing v0.7.0 Qwen4-35B-A3B CPU child at 4,096 context.
Each strict chat request used the same 28-token prompt and 8-token
completion, temperature 0. Between requests the loopback client synthesized
88 UTF-8 bytes (“Timer set. ” repeated eight times) twice over HTTP, checked
WAV against PCM, transcribed the fixture signal, then submitted 100 ms chunks
over WebSocket and committed. It checked the 98,081 returned samples
(4.087 s) byte for byte and cancelled a second response.

| Observation | Measured |
|---|---:|
| Qwen4 RSS before and after sleep | 14.67 → 1.19 GiB |
| Hibernate wall time and retained positions | 95.35 ms, 35 positions |
| WebSocket connect through session.created, including weight generation | 4.276 s |
| Create through first audio delta, server / client | 78.88 / 79.78 ms |
| Full-width paired Q8 synthetic RTF | 1.771 |
| Cancel request through terminal event at client | 0.22 ms |
| Listener VmHWM and post-run VmRSS | 4.33 GiB and 57.1 MiB |
| Service cgroup peak across chat and voice, including file cache | 20.08 GiB |
| Listener VmSwap and cgroup swap current | 0 B |
| Listener CPU ticks added during 3 s after chat resumed | 0 |
| Returned chat prompt cache hit | 24 of 28 from RAM |

The host had about 7.7 MiB of swap in use outside the isolated service.
Cancel latency measures protocol acknowledgment. A running CPU frame can
finish before worker release. This test excludes microphone latency,
speech recognition, Thinker and a learned DAC. The ordinary listener
stayed online during the benchmark.
