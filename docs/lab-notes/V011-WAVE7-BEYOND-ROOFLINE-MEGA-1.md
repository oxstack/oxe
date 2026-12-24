# Wave 7 experiments on compressed weights, drafting and prefill

V011-WAVE7-BEYOND-ROOFLINE-LUTH-OXS2-HETERO-MEGA-1 combines Wave 6 at
`6b446d6c` and the Wave 5 audit at `bef2fc37`. These are development
measurements from x86-64 Linux and AArch64 QEMU. No production checkpoint
or physical accelerator was used. No above-bandwidth inference result has
been established.

## W7A — OXEZ-LUTH

Each tile stores a four-byte header and 32 independent padded streams.
One lane holds a Q4_K or Q6_K block, one Q8_0 block or 256 BF16 values.
The static canonical code covers four-byte bitplanes and has a maximum
length of five. The 10-bit Metal table repeats every 32 entries. NEON folds
those aliases into one two-register TBL lookup per 16 symbols, with two
groups per tile. Positions advance independently within each stream.
A lookup count does not establish single-cycle latency.

The deterministic byte generator in `luth::exact` uses seed 9. Mask 7
keeps only the low three bits of each byte. Mask 255 is a high-entropy
control. Both include scale and metadata bytes. This tests arbitrary bit
patterns, including nonfinite BF16. Savings are 100 × (1 − serialized
bytes / raw bytes), including padding and guards. Negative savings mean
expansion. The throughput column counts decoded bytes, with output
allocation, over 200 warm tile decodes per row using standalone
`rustc --edition 2021 --test -O crates/oxez/src/luth.rs` on x86-64.
These small working sets measure CPU decode, not DRAM bandwidth.

| Format | Mask | Bytes coded / raw | Saved | GB/s |
|---|---:|---:|---:|---:|
| Q4_K | 7 | 3524 / 4608 | 23.5243% | 0.0848 |
| Q4_K | 255 | 5412 / 4608 | −17.4479% | 0.0829 |
| Q6_K | 7 | 5124 / 6720 | 23.7500% | 0.0824 |
| Q6_K | 255 | 7876 / 6720 | −17.2024% | 0.0815 |
| Q8_0 | 7 | 964 / 1088 | 11.3971% | 0.0773 |
| Q8_0 | 255 | 1412 / 1088 | −29.7794% | 0.0767 |
| BF16 | 7 | 12228 / 16384 | 25.3662% | 0.0840 |
| BF16 | 255 | 18724 / 16384 | −14.2822% | 0.0829 |

All eight byte comparisons passed on x86-64 and AArch64 QEMU. Use
`cargo run --release -p oxez --example luth_census -- MODEL.gguf`
for local tensor data. Incomplete tiles count at native size.

Run the following from the repository root for Apple M4 Pro ABBA.
The standalone macOS 15 harness checks every output byte and discards
one warm-up per arm. Each buffer repeats the same synthetic tile.
The harness has not been built or timed on macOS.

```sh
cargo run --release -p oxez --example luth_fixture > /tmp/luth.fixture
cd crates/oxez/bench
clang++ -std=c++17 -fobjc-arc -framework Metal -framework Foundation luth_q6.mm -o /tmp/luth
/tmp/luth < /tmp/luth.fixture
```

## W7B — MiniCPM5 MoE

```sh
oxe cache calibrate MODEL.gguf --prompts prompts.txt --out H.oxh
oxe cache pack-turbo MODEL.gguf --hessian H.oxh
```

Use one UTF-8 prompt per line, up to 2048 tokens each and 1 MiB total.
The strict fused CPU path accumulates mean squared post-norm inputs
over all tokens. OXH1 binds the model digest and retains the first eight
activation and route rows per layer for probes. Treat this file as
sensitive. The existing raw diagonal format still selects legacy pruning.

For each ranked expert group, the trellis metric uses the 16-wide
principal blocks of the rotated diagonal. Down inputs use balanced
SwiGLU activations reconstructed from probe rows. The gate checks SQNR
for gate, balanced up and full expert output. The experimental floor
is 8 dB on each and worst-row KL must be at most 0.01 nat. Retry Cpm25
failures with Cpm31, then retain the original GGUF expert. The profile
names are existing preset labels. Actual bits per weight depend on shape,
row scales, padding and fallback frequency.

The packer combines expert outputs with recorded routing weights.
If worst-row KL exceeds 0.01 nat the entire routed layer falls back.
Both KL checks apply softmax to FFN output channels. They cannot certify
vocabulary KL or coherent generation. These probes reuse calibration
rows. Check held-out prompts before deployment.

The seeded 192-neuron, 16-channel SwiGLU test uses a single active input
of amplitude 10 and compares the same Cpm25 trellis with and without
weighting. Both use the same rank and FP32 reference.

| Metric | Unweighted | Weighted |
|---|---:|---:|
| Gate SQNR (dB) | 12.590204 | 51.200350 |
| Up SQNR (dB) | 13.050932 | 50.164234 |
| Output SQNR (dB) | 7.133201 | 9.550217 |
| Output KL (nat) | 0.000385436 | 0.000229710 |

Reproduce with `cargo test --locked -p oxq2h outlier -- --nocapture`.
A separate AArch64 QEMU run of `wave7_mini_calibration` captured four
tokens across two routed layers of a generated three-layer MiniCPM5
GGUF. The test used the internal capture hook with 256 channels and eight
experts. The first selected Q4_K expert packed and reopened successfully.
Its gate, up and output SQNR were 10.6072, 9.5906 and 16.9468 dB.
The KL gate rejected this Cpm25 candidate at 20.2011 nats despite
passing all three SQNR floors. The fixture exercises one candidate.
Full-size capture and packing still need a MiniCPM5 checkpoint.

## W7C — OXS2

```sh
oxe spec-train MODEL.gguf --prompts prompts.txt --heads 4 --out draft.oxs2
OXE_OXS2_SPECULATOR=draft.oxs2 oxe serve --model MODEL.gguf
```

Models need exclusive layer 8 and 10 taps. Fixed-tap backends remain
excluded. Each line starts a new causal window. Trace storage is capped at
128 MiB and 8192 rows. The trainer fits one to four INT8 heads over a
fixed two-layer trunk. The high vocabulary bit identifies the sparse
format. The 7168 highest cumulative teacher probability IDs form a
shared map. For large vocabularies this gives 2.154–7.404 MiB. Smaller
vocabularies use fewer rows. Loss is conditional KL on the map, with
top-k scored against the full teacher winner. Live use is advisory.
The server monitors the first horizon in turbo mode and skips router
prefetch for token-only heads. No proposal changes target acceptance.

For offline traces, `oxe-speculator-train VOCAB OUTPUT --heads K` reads
a 32-byte model SHA256 followed by fixed records. Each has a one-byte
prompt-start flag, four oldest-first pairs of projected INT8 rows of
width 256 and VOCAB little-endian FP32 logits.

AArch64 QEMU ran `wave7_teacher_replay` on a generated 12-layer tied
Llama GGUF, vocabulary 64, tokens 3 through 10. All checked logits
matched untapped decoding bit for bit. Epochs 0–3 report online losses
during updates. Epoch 4 freezes the heads and scores the same examples.
The final columns measure agreement on this tiny training set.

| K | 0 | 1 | 2 | 3 | 4 | Top 1 | Top 5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | .061343 | .035214 | .025205 | .021927 | .017903 | 4/8 | 6/8 |
| 2 | .061475 | .036734 | .024184 | .020003 | .015340 | 3/7 | 6/7 |
| 3 | .065083 | .038208 | .025244 | .021552 | .017250 | 4/6 | 6/6 |
| 4 | .068047 | .040840 | .030090 | .021366 | .020501 | 4/5 | 4/5 |

## W7D — Prefill

`OXE_HETERO_PREFILL=on` opts eligible NPU-prefill builds into a
history-dependent split of the existing DualPipe slots. Auto mode reserves
HMX for projections and FFN while Vulkan and the CPU handle attention.
The CPU retains normalization, RoPE, residuals and staging. Existing
capacity checks, explicit attention modes, fences and failure paths remain
in force. The default is off pending physical Snapdragon X Elite ABBA.

The CPU fixture uses 1024 rows × 256 channels and four layers. Slot A has
640 rows. Its completed 256-row prefix can stage the next layer while
the remaining rows finish FFN and B consumes A's causal history. The
fixture uses a running-sum attention surrogate and a tanh residual.
Sequential and pipelined outputs matched bitwise. Wall intervals in ms
from one `cargo test -p sched causal_pipeline -- --nocapture` run follow.

| Layer | FFN A tail | Attention B | CPU staging A prefix |
|---:|---:|---:|---:|
| 0 | 6.072–7.232 | 6.067–6.212 | 6.072–6.441 |
| 1 | 13.514–14.686 | 13.507–13.669 | 13.508–13.784 |
| 2 | 30.168–31.440 | 30.163–30.320 | 30.170–30.534 |
| 3 | 40.218–41.406 | 40.214–40.360 | 40.218–40.594 |

These are host-thread intervals. Physical device overlap, strict replay,
memory peaks and sustained performance require separate hardware runs.

The AArch64 QEMU MiniCPM5 cross-layer DualPipe test passed with
`OXE_HETERO_PREFILL=on` and `npu-prefill` enabled. It uses emulated HMX,
forces the CPU Vulkan stand-in and pins NPU attention off. The 512-token
initial and append comparisons check parity against the corresponding
DualPipe reference. The separate single-batch comparison uses cosine
similarity. This test does not exercise physical Vulkan or the auto-mode
device selection.
