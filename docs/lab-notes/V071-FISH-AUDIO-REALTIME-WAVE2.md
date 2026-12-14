# Wave 2 | Local Fish speech on Snapdragon X Elite

The [Wave 2 build](https://github.com/oxstack/oxe/tree/88474b5be429ac60b02192242c18f9f0bdd624c1)
synthesizes speech from text over HTTP and WebSocket. It still misses
real time. Use short utterances and reuse an open socket to amortize loading.

## Reproduce

Review the [pinned Fish research license](https://huggingface.co/fishaudio/s2-pro/blob/1de9996b6be38b745688de084d87a5633f714e4e/LICENSE.md)
before downloading. On Linux ARM64 with systemd user services, Rust, Node 22+,
12 GB free for private assets plus build space, and port 18090 free, run

```sh
sh tools/audio/fetch-s2.sh "$HOME/.cache/oxe/s2-pro-1de9996" && sh tools/audio/wave2.sh "$HOME/.cache/oxe/s2-pro-1de9996"
```

The runner compares 24 frames in three modes, tests fixture transport and
discovery, compares learned HTTP WAV with WebSocket PCM, and prints the
private output directory. Keep generated audio and weights outside Git.

For an existing catalog, set the absolute directory containing the two
safetensors shards, tokenizer.json and codec.pth as the model value.

```toml
[models.fish]
kind = "realtime"
model = "/absolute/path/to/s2-pro"
```

Use `kind = "audio"` for HTTP only. The worker requires 8 GiB available
after admission, including the supervisor headroom check. Linux requires
a zero-swap cgroup with no current swap. A new HTTP request or socket
loads and verifies the assets anew. Explicit fixture names still opt into
the [synthetic protocol](V071-FISH-AUDIO-REALTIME.md). Asset failures never
select a fixture.

* POST `/v1/audio/speech` with
  `{"model":"fish","voice":"fish","input":"Hello world!","response_format":"wav"}`.
  WAV buffers through EOS for an exact header. Use `pcm` for streamed PCM16LE.
* Connect to `/v1/realtime?model=fish` and after session creation send
  `{"type":"response.create","response":{"instructions":"Hello world!"}}`.
  Instructions are literal speech text. Input is 1–128 printable UTF-8 bytes.
  Output is capped at 128 native frames (5.94 s), so long text can truncate.
  Transcript events echo the text. Microphone input and ASR are unsupported.
* GET `/props` and `/_local/status` return authenticated discovery without
  launching a child. Read `model_limits[id].capabilities.snapshot_hint`
  or `oxe_hints.snapshot_keep`. The default chat model can be unloaded.
  Check `active_model` and `hibernated_models` for residency. RSS and KV
  counts are sampled at successful sleep and tied to that child PID.

## Measurement

Linux ARM64, X1E-80-100, 32 GiB, eight pinned CPU workers, release build
with LTO disabled and 16 codegen units. No GPU or NPU. The Wave 1 probe
uses the same 12 prompt IDs and original unscaled Q8 feedback. A frame is
2,048 samples at 44,100 Hz (46.44 ms). First frame includes prompt processing,
and steady timing averages the remaining 23. Weight loading is excluded.

| Q8 probe | First frame | Subsequent mean | Code RTF | Match to serial |
|---|---:|---:|---:|---:|
| Serial | 480.31 ms | 79.22 ms | 1.706 | reference |
| Paired | 148.16 ms | 74.56 ms | 1.605 | 240/240 |
| Verify | 147.46 ms | 71.50 ms | 1.540 | 240/240 |

The optimized run loaded and checked both shards in 28.50 s. Cgroup
peak was 4.2 GiB with 0 B swap. The [Wave 1](V071-FISH-AUDIO-REALTIME.md)
paired mean was 80.17 ms during workspace tests. These single runs used
different background loads. The 240 indices check internal consistency,
not fidelity to BF16 or sampled decoding.

### Speech

“Hello world!” used the learned backend, paired depth and dynamic EOS.
RTF includes generation through final audio divided by output duration.
WebSocket TTFA starts with response creation after socket preparation.
HTTP wall time includes a separate load and complete WAV download.

| Observation | Result |
|---|---:|
| WebSocket connect through session creation | 11.144 s |
| Server / client TTFA | 332.50 / 334.09 ms |
| Speech RTF / mean including first frame | 3.056 / 141.92 ms |
| HTTP 200 WAV, including reload | 15.497 s |
| Audio | 32 frames, 35,665 samples, 1.486 s |
| RMS / absolute peak / full-scale samples | 0.54979 / 0.95013 / 0 |
| Listener VmHWM / VmRSS after 3 s | 5.035 GiB / 45.27 MiB |
| Listener cgroup peak / swap current | 5.047 GiB / 0 B |
| Listener CPU ticks during next 3 s | 0 |

The two transports produced identical 24 kHz mono PCM16. Before glibc
arena trimming, an earlier run held 1,785,836 KiB RSS after worker exit.
The Linux worker now requests page release before relinquishing its
operation lease. Swap figures apply only to the measured services.
Fixture-only checks also passed, including clear, commit and cancellation.

An independent local Whisper base.en pass after conversion to mono
16 kHz returned “Hello world!”. The unwindowed FFT placed 99.57% of
energy in 80–4,000 Hz. RMS across 16 equal time slices ranged from
0.0007 to 0.7004. Input to PCM conversion was finite. This one short
English example establishes neither multilingual quality nor long-turn
reliability. WAV SHA-256 was
`a3ada364e88e832e9bff110cf8294408ce9409236289c69feaa8be87979f47f6`.

### Chat handoff

A separate loopback run used the installed v0.7.0 Qwen4 CPU child,
4,096 context, temperature 0 and the same 29-token prompt with an
eight-token completion before and after real HTTP speech. The
`kind = "audio"` row produced the same WAV digest. Both discovery
routes returned 200. The status sequence went from stopped to ready,
hibernated and ready. Sleep took 101.61 ms, child RSS fell from
13.43 to 1.20 GiB, and status reported 36 retained positions.
The second request reused 25 of 29 prompt tokens. Combined cgroup
peak was 13.59 GiB with zero swap. The ordinary listener stayed up.

## Implementation and limits

* Runtime-gated SDOT retains signed integer reductions. The portable path
  uses scalar Rust. S2 allocates its activation buffers and per-layer KV
  capacity once per generation. W1 and W3 share activation quantization
  and a worker dispatch. The DAC and transport still allocate per frame.
* Paired execution touches roughly 7.37 GB of projected Q8 weights per frame
  (36 slow layers, nine four-layer depth passes, ten heads). Reading that
  volume in 46.44 ms would require about 159 GB/s without reuse. Instruction
  throughput alone cannot guarantee that rate. Q4_0 or Q4_K at 4.5 bits
  per weight would take about 2.39 GiB for the 4.56B S2 parameters alone,
  before KV and the FP32 DAC. Requantization changes the reference.
  Neither Q4 nor HMX was benchmarked.
* The speech path adds the Fish system instruction and divides the combined
  text and ten code embeddings by √11. The tokenizer uses NFC and byte BPE.
  The pinned codec archive is SHA-256 checked before accessing raw tensor
  storage. No pickle execution. The ten learned books feed an eight-layer
  causal transformer, two ConvNeXt upsamplers and four Snake/residual
  decoder stages. The stride sequence is 2, 2, 8, 8, 4, 2. The output
  filter carries history and fractional phase into the next hop.
* Two consecutive frames with code rows all zero then all one were decoded
  separately. At 16 samples spaced 257 positions apart, maximum absolute
  deviation from independent contiguous NumPy FP32 inference was
  6.56 × 10⁻⁷. A model-free test separately compares causal convolution
  and overlap state across splits. This is limited numerical coverage.
* Public [ATD](https://huggingface.co/fishaudio/realtime1-mini-atd) and
  [Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker)
  repositories were ungated at inspection. Their listed files total
  9.75 GB and 72.36 GB respectively. The complete loop exceeds host RAM.
  No learned listener, turn detection or Thinker was loaded. The existing
  mel frontend alone cannot provide speech recognition.
