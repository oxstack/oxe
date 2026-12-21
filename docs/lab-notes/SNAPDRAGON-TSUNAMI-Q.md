# MiniCPM5 dynamic tiles on Snapdragon X Elite

The [implementation](https://github.com/oxstack/oxe/commit/4f9553d49edc322e2bce70664f7048d7596c6255)
stacks [Tsunami O](https://github.com/oxstack/oxe/commit/ce76b2167f990f8dc8a322a4ebb9ad74de0699df) on
[main](https://github.com/oxstack/oxe/commit/d1db3e2d40a3846db1337e5ee307737d9414bf96).
These are preview measurements on a physical 12-core Linux system.

## Strict parity

The CPU F16 KV run used MiniCPM5-15B-A2.5B Q4_K_M with a Rust prompt,
then restored the same snapshot for each width from 1 through 16 and
verified that many edit tokens. Each file contains 136 lanes × 130,560
finite FP32 logits, or 71,024,640 bytes in little-endian lane order.
All 20 files (8 fast, 9, 10, 11 and 12 workers × static, 64, 128 and
256 rows) matched byte for byte, including signed zero. Main at 11
workers matched too. The SHA-256 digest was
`15ab929c7a42190dfe4699663ba78bbf0d3b5d5bf1c00e1feb4ed02e3062c307`.
This checks the original model. The diet pack changes weights.

## Router quality (Section 2.5)

The offline converter writes a half scale and 32 signed bytes per
Q8_0 block. The loader repacks four rows together. Decode passed scalar
expert ranges to the packed kernels. For example, 160 experts on 11
workers gave the first worker 14 rows and the next a start at row 14,
inside a panel. Packed routers now partition the panel count and
convert the boundaries back to rows. Float routers keep scalar ranges.

The regression packs a fixture and compares single-step and four-lane
logits with one worker at 8 through 12 workers. A fresh
`cpm5-diet-pack --router-q8` run on the physical target also converted
Q6_K expert down weights to Q4_K. At 11 workers the 64-token prose,
Rust and edit samples showed no degenerate repetition and both edit
passes and the other DSpark samples matched plain greedy generation.
A separate full-vocabulary replay on this converted model at one and
11 workers matched bitwise across the same 136 lanes. Both dumps had
SHA-256 `004d9346fdeb9411eb8a244a252fb95a6e703398c4212b8eb7b6edce5d2a6fe8`.
This small smoke test cannot isolate every effect of quantization or
establish general quality. Router conversion remains explicitly opt-in.

## Timing protocol

Build `cargo build --release -p model --example minicpm5_wave2`.
Pass target GGUF, DSpark GGUF, worker count and `strict` or `profile`.
For `parity`, replace the draft path with a new output filename.
Use `8f` for CPUs 4–11. Counts from 9 to 12 take the first N entries
of `4,8,1,5,9,2,6,10,3,7,11,0`. Main parity used the same benchmark harness
with the placement and profile changes. Set `OXE_MOE_CLUSTER_STEAL=on`
and enable `OXE_MOE_SPLIT_WAVE2=on` on both timing arms. A uses
`OXE_DYNAMIC_TILES=off`. B sets the chosen row count explicitly (`on` means 128). At eight workers
all 16 experts fit whole waves. Dense gate/up always claims complete
256-row activation blocks.

Each fresh process uses the repack cache. Timings exclude prefill.
Plain uses 32 input tokens. Prose and Rust use 25 each, edits use 983.
Strict greedy decode charges the entire final speculative block for 64
tokens. Cold edit is the first speculative pass after plain decode.
Warm edit restores the prefix and rewinds the draft. The separate
profile sums phase wait ticks including internal waits, divides by the
counter frequency, worker count and 64, and converts to ms/token.
Mean worker wait can overlap useful work on other cores.

## Results

The service was stopped and builds were idle. After a discarded 11-worker
warm-up, each placement ran a separate profile sweep in the order
static, 64, 128, 256, 256, 128, 64, static. B uses the smallest median
wait among the three dynamic sizes. This selection favors low wait time.
Independent strict runs in A B B A order measure the throughput trade-off.
All medians use two samples per arm, with no outlier removal. The earlier
3.063 ms/token reference is historical. The paired baseline here includes
Tsunami O and uses the same executable as B.

### Barriers in ms/token

| Workers | Static | 64 | 128 | 256 | Chosen rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | 2.4173140 | 1.3779080 | 1.6036980 | 3.2171330 | 64 |
| 8f | 1.6204605 | 1.7261120 | 1.3141990 | 1.7435215 | 128 |
| 12 | 2.6777870 | 5.3260735 | 2.4645340 | 3.4053725 | 128 |
| 10 | 4.7121585 | 0.9551705 | 1.2957690 | 2.3798290 | 64 |

### Strict decode in tokens/s

| Workers | Rows | Plain T=1 | Prose | Rust | Cold edit | Warm edit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 11 | static | 43.167 | 60.436 | 85.4045 | 47.642 | 71.9375 |
| 11 | 64 | 54.5615 | 58.5775 | 89.259 | 55.8635 | 65.475 |
| 8f | static | 55.956 | 54.5145 | 84.719 | 59.170 | 70.9975 |
| 8f | 128 | 53.9085 | 49.843 | 80.6685 | 51.2755 | 67.927 |
| 12 | static | 48.3995 | 58.832 | 90.1155 | 54.881 | 53.048 |
| 12 | 128 | 35.387 | 58.085 | 75.849 | 55.815 | 66.2115 |
| 10 | static | 46.4835 | 58.1085 | 90.1455 | 64.4115 | 75.6465 |
| 10 | 64 | 53.6015 | 57.144 | 85.0615 | 64.9095 | 74.7025 |

All 64 ABBA speculative outputs matched plain greedy decode. The plain
token IDs also agreed across placements and policies. See the [individual
samples](SNAPDRAGON-TSUNAMI-Q.csv). At 10 workers the two static waits
were 7.255555 and 2.168762 ms/token. At 11 workers the static plain
runs were 34.531 and 51.803 tokens/s. The small sample and this spread
limit any speedup claim. At 8f every throughput median fell despite lower
wait. Keep `OXE_DYNAMIC_TILES=auto` static.

### Gate 0 on 11 workers

The 11-worker dynamic arm led the dynamic placements on plain, prose
and Rust. Each pair below ran `OXE_PLANE_HEAD=off` then `auto` once
with the same harness. Values are tokens/s.

| Rows | Plane head | Plain T=1 | Rust | Warm edit |
| ---: | ---: | ---: | ---: | ---: |
| 64 | off | 55.333 | 90.534 | 74.845 |
| 64 | auto | 35.110 | 90.878 | 75.663 |
| static | off | 53.725 | 88.498 | 82.027 |
| static | auto | 56.062 | 86.420 | 79.203 |

The dynamic full scan claims exhaustive head tiles before plane
dispatch. That pair measures the switch with tiling active and cannot
isolate the plane kernel. The static pair allows the 146-byte plane
path for eligible single-lane calls. Plain gained 4.35% against
exhaustive Q6_K. Rust and warm edit lost 2.35% and 3.44% respectively.
Auto still prefers wide Q6_K for multi-lane verification. These are
end-to-end decode samples with variable draft budgets. Keep the head
policy unchanged.
