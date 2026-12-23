# NEXT-0C · Routing locality and image latency

Measured on Snapdragon X Elite, 12 cores, 30 GiB, Linux AArch64, Hexagon v73.
Base revision `8dfc2c72`. The tools are examples so the workspace and lockfile
stay unchanged. The measurements are local experiments, not release claims.

## 2 · Nano-95B routing

**No-go for eviction alone on a cold start.** At eight committed tokens per
round the routed experts alone would read 474.559488 MB/token. Even ideal
reuse inside the round leaves a 210.72 tok/s bandwidth ceiling at 100 GB/s.
At the same extent size, 500 tok/s needs an average union of at most 478.71
experts (478 for a single round capped at 1.60 GB). The measured mean is
1,135.875. That requires at least 57.86% less traffic before accounting for
attention, shared experts, the head, KV or copies. For fixed A, precision,
architecture and one DRAM read per union member, routing must become more
local. The experiment cannot establish that co-training is the only way
to change locality or rule out smaller extents or greater amortization.

### Capture and accounting

One continuous strict CPU session, 16 successive eight-token prefill calls
with synthetic token IDs and real checkpoint routing. These are measured
router selections and a hypothetical A=8 acceptance schedule. They do not
measure speculative acceptance or represent a natural-language traffic mix.
The short-tail trace emits 10 selections per token in each of 28 routed
blocks, 35,840 rows total. Each (physical block, expert) has a 3,342,336-byte
MXFP4 extent (two 768 × 4,096 matrices at 17 bytes per 32 values).
Ignore observed residency when replaying an independent slab. There were
4,885 distinct keys and 18,174 round-local keys. Their compulsory cold reads
cost 127.557120 MB/token even with all keys retained. Across 128 tokens the
40 and 120 MB/token budgets allow 1,531 and 4,595 such reads, respectively.

| Pass | Union | Bytes | Pass | Union | Bytes |
|---:|---:|---:|---:|---:|---:|
|0|1174|3923902464|8|1121|3746758656|
|1|1107|3699965952|9|1227|4101046272|
|2|1179|3940614144|10|1122|3750100992|
|3|896|2994733056|11|1179|3940614144|
|4|1129|3773497344|12|1061|3546218496|
|5|1057|3532849152|13|1088|3636461568|
|6|1217|4067622912|14|1185|3960668160|
|7|1207|4034199552|15|1225|4094361600|

D counts a single expert-weight read per union member, including hits.
S counts demand misses plus every speculative read, including unused ones.
Both are modeled lower-level payloads in decimal MB per committed token,
without filesystem amplification or transfer overlap. Regrouping the same
ordered selections at A=1, 2, 4 and 8 gives D/A of 935.854080, 763.462656,
610.080768 and 474.559488 respectively.

MIN retains bytes in nearest-next-use order with bypass. It is exact for
equal extents and integral slots here. For mixed sizes it gives a divisible-byte
upper bound on hits, potentially optimistic for indivisible extents. The
online model refreshes its protected quarter from resident LFU counts at
round boundaries and breaks ties by recency. It approximates the policy,
without engine scheduling or asynchronous I/O. H>0 reserves 64 slots out
of the same budget for a FIFO. Each source predicts its most frequent
co-activation exactly H physical layers ahead from previous rounds. A
prefetch never displaces demand entries. Assume immediate completion.

| Slots | Slab GiB | Cold MIN hit | Cold LFU hit | Cold MIN S/A | Cold LFU S/A | Repeat MIN S/A | Repeat LFU S/A |
|---:|---:|---:|---:|---:|---:|---:|---:|
|1024|3.19|59.701%|40.486%|191.244288|282.427392|167.612928|222.030336|
|2048|6.38|71.476%|59.552%|135.364608|191.949312|86.195712|127.426560|
|4096|12.75|73.121%|72.323%|127.557120|131.343360|20.602368|49.952256|
|8192|25.50|73.121%|73.121%|127.557120|127.557120|0|0|

Repeat is the incremental second copy of the identical ordered trace,
with monotonically renumbered passes and policy state carried through.
These are slab capacities, not whole-model fits. **Go for eviction research**
on this warm proxy at 2,048 slots for Gen5 and 4,096 for Gen4. MIN clears
the relevant bandwidth gate while LFU misses it. This is headroom, not
a guarantee of achievable throughput. At 1,024 slots even warm MIN fails both.

| Cold 4096 slots | Demand byte hit | Prefetched bytes | S/A |
|---|---:|---:|---:|
|H=1|72.230%|20054016|131.943936|
|H=2|72.230%|13369344|131.891712|
|H=3|72.230%|23396352|131.970048|
|H=4|72.235%|26738688|131.970048|

No tested horizon reduced SSD traffic. A demand hit on prefetched data
still costs a read. No claim about hiding latency follows from these counts.

### Reproduction

Set `OXE_NEMO_ROUTE_TRACE` to a fresh local CSV. The capture used this
driver body with the existing `nemoexp` release library, a local checkpoint
directory and a 24 GiB zero-swap scope. The 10 GiB admission trial failed.
Keep prompt-derived traces local.

```rust
let mut session = nemoexp::NemoSession::open(checkpoint, 512, 21 << 30)?;
for round in 0..16 {
    let tokens = (8*round..8*round+8).map(|i| 1000+i*73%2400).collect::<Vec<_>>();
    assert!(session.prefill(&tokens)?.iter().all(|x| x.is_finite()));
}
```

```sh
awk -F, 'NR>1 {print $1 "," $2 "," $3 ",3342336"}' "$OXE_NEMO_ROUTE_TRACE" > trace.csv
cargo run --offline --locked --release -p gguf --example oxe-trace-sim -- \
  $((4096*3342336)) 8 $((1024*3342336)) $((64*3342336)) < trace.csv
```

Input is headerless step, layer, expert, extent bytes in nondecreasing
(step, layer) order. First use fixes demand order inside each union.
CLI arguments are slab bytes, committed tokens per step, protected bytes
and ring bytes. Input limits are 128 bytes per line, one million rows
and two million training pairs per horizon.

## 4 · Image generation

**No-go for a denoiser-only two-second target.** All 30 fast/turbo
requests exceeded 2,000 ms even after subtracting all denoising. Text alone
took at least 2,508 ms. Prioritize uncached text encoding and weight
placement. At 1024² the VAE also independently exceeds budget (3,973–4,103
ms). At 512² it leaves roughly one second for everything else. Klein fast
already uses four steps. Reducing Ideogram to four steps cannot rescue
this path even if those steps were free.

| Model | Mode | Steps | Median total ms | Median DiT ms | Median non-DiT ms | Under 2 s without DiT |
|---|---|---:|---:|---:|---:|---:|
| Ideogram 4.6 512² | fast | 8 | 75875 | 59393 | 7121 | 0/5 |
| Ideogram 4.6 512² | turbo | 6 | 48562 | 41822 | 8071 | 0/5 |
| FLUX.2 Klein 512² | fast | 4 | 11678 | 7238 | 4521 | 0/5 |
| FLUX.2 Klein 512² | turbo | 3 | 9261 | 4752 | 4494 | 0/5 |
| FLUX.2 Klein 1024² | fast | 4 | 38020 | 27418 | 10644 | 0/5 |
| FLUX.2 Klein 1024² | turbo | 3 | 26673 | 18878 | 7629 | 0/5 |

**No-go for assuming matched-seed fidelity.** All 15 turbo images tripped
the proposed screen against fast. Klein 1024² landscape had mean SSIM
0.961 but a minimum patch of 0.013. On the same model's signage test,
OCR recovered the requested string from fast only. A failure indicates
a review is needed. It can reflect a different composition as well as
damaged lettering. Neither pixel agreement nor OCR establishes human
preference, correct anatomy or semantic accuracy.

### Protocol and limitations

One request per cell in a fresh process, no queue backlog, cache miss
verified for every conditioning. The frozen prompts live in the example.
Indices in these tables are one-based. Seeds 1729 through 1733 correspond
to (1) storefront MARKET 247, (2) price 38.95, (3) adult portrait with
hands, (4) station lattice and railings, (5) misty lake gradients.
For each seed the order was K512, I512, K1024, fast then turbo. I denotes
Ideogram 4.6 with streamed transformer shards and W8A8 HMX. K denotes
FLUX.2 Klein 4B Q8_0 with Q8_0 text weights and HMX. Fast and turbo used
their native encoders. Strict CPU conditioning was measured separately
on K512 signage after the sweep. No other strict comparisons are claimed.

These are cold application requests with uncontrolled OS page cache,
one sample each. A separate 24 GiB scope per request enforced zero swap.
Ideogram used 1–4 sessions depending on available memory. Its text time
varied from 3 to 51 seconds, including up to 49 seconds of pack/copy.
Some initial runs overlapped offline compilation. Interpret the numbers
as observed cost and lower bounds on what must be removed, not isolated
mode speedups. Medians are computed independently after per-run subtraction.

Time starts before local manifest and JSON parsing and ends with the
in-memory API response including base64. It excludes process startup,
network, writing output, scoring and OCR. Parse includes admission. Text
includes tokenization, loading and conditioning. Load is DiT setup.
Klein denoising sums step wall times. Ideogram uses receipt timestamps
from the DiT-ready event to the VAE-ready event minus VAE load, so
includes device setup and teardown between these events. This slightly
favors the denoiser-only ceiling. Mean step divides by scheduled steps.
The public profile has no separate Ideogram step clock. HMX, attention
(including fused projection where used), packing and unpacking are
nested counters, not additive stages. Klein packing belongs to load.
A zero counter can mean uninstrumented CPU work. The VAE timer includes
RGB conversion on Klein. Ideogram color conversion, VAE setup and
unattributed work remain in non-DiT. PNG is the exposed encoding timer.
For each run `non_denoiser_ms = total_ms - denoiser_ms` and the maximum
speedup is total divided by non-denoiser time.

### Full path in ms

Modes f, t and s denote fast, turbo and strict respectively.

| Run | Parse | Text | Load | DiT | Mean step | HMX | Attn | Pack | Unpack | VAE | PNG | Total | Non-DiT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I512 1 f | 0.30 | 6043 | 1.16 | 68753 | 8594 | 25969 | 6561 | 23815 | 2276 | 975 | 2.49 | 75875 | 7121 |
| I512 1 t | 0.34 | 50843 | 1.38 | 52954 | 8826 | 17671 | 4944 | 24435 | 1510 | 978 | 2.44 | 104896 | 51943 |
| I512 2 f | 1.35 | 50169 | 1.81 | 114771 | 14346 | 26898 | 11084 | 76298 | 1442 | 957 | 2.49 | 166001 | 51230 |
| I512 2 t | 0.11 | 3052 | 1.12 | 43002 | 7167 | 18375 | 4207 | 17569 | 1026 | 959 | 2.50 | 47069 | 4067 |
| I512 3 f | 1.25 | 42941 | 0.97 | 59393 | 7424 | 26410 | 5646 | 19440 | 1581 | 951 | 2.48 | 103391 | 43998 |
| I512 3 t | 0.43 | 6409 | 1.06 | 41822 | 6970 | 15445 | 3988 | 20958 | 841 | 958 | 2.48 | 49302 | 7481 |
| I512 4 f | 0.73 | 5985 | 1.58 | 59021 | 7378 | 25765 | 5694 | 18399 | 1543 | 948 | 2.46 | 66071 | 7050 |
| I512 4 t | 0.35 | 7065 | 1.27 | 39044 | 6507 | 14801 | 3705 | 18108 | 834 | 973 | 2.47 | 47218 | 8174 |
| I512 5 f | 0.81 | 5255 | 0.42 | 56979 | 7122 | 26404 | 5749 | 18737 | 1581 | 952 | 2.49 | 63292 | 6313 |
| I512 5 t | 0.28 | 6992 | 0.99 | 40491 | 6748 | 15417 | 4008 | 19404 | 873 | 955 | 2.48 | 48562 | 8071 |
| K1024 1 f | 0.84 | 3601 | 2594 | 27418 | 6855 | 9252 | 9445 | 1856 | 2567 | 4103 | 9.94 | 38062 | 10644 |
| K1024 1 t | 3.68 | 2975 | 1733 | 18878 | 6293 | 8242 | 7026 | 1091 | 2173 | 4071 | 9.98 | 27936 | 9058 |
| K1024 2 f | 0.12 | 5139 | 1592 | 26920 | 6730 | 9261 | 9210 | 898 | 2584 | 3973 | 9.87 | 37736 | 10815 |
| K1024 2 t | 0.12 | 2573 | 830 | 18719 | 6240 | 8271 | 6956 | 505 | 2275 | 4006 | 9.95 | 26245 | 7526 |
| K1024 3 f | 0.32 | 3410 | 2814 | 27446 | 6862 | 9275 | 9220 | 1829 | 2642 | 4048 | 10 | 38097 | 10651 |
| K1024 3 t | 0.53 | 2696 | 860 | 18986 | 6329 | 8277 | 6899 | 517 | 2371 | 4015 | 9.88 | 26673 | 7687 |
| K1024 4 f | 0.30 | 3274 | 2451 | 27154 | 6788 | 9272 | 9276 | 1807 | 2586 | 4014 | 9.95 | 37244 | 10091 |
| K1024 4 t | 0.12 | 2546 | 740 | 18633 | 6211 | 8278 | 6879 | 507 | 2284 | 4022 | 9.95 | 26049 | 7417 |
| K1024 5 f | 0.70 | 3334 | 2530 | 27828 | 6957 | 9276 | 9298 | 1820 | 2549 | 3984 | 9.90 | 38020 | 10192 |
| K1024 5 t | 0.83 | 2711 | 781 | 19165 | 6388 | 8280 | 6945 | 511 | 2340 | 4019 | 9.93 | 26793 | 7629 |
| K512 1 f | 2.47 | 4130 | 3794 | 7383 | 1846 | 3083 | 1178 | 2133 | 923 | 1013 | 2.47 | 16641 | 9258 |
| K512 1 s | 0.28 | 16085 | 49 | 364119 | 91030 | 0.00 | 0.00 | 0.00 | 0.00 | 5534 | 2.43 | 385920 | 21801 |
| K512 1 t | 0.32 | 2899 | 1118 | 4947 | 1649 | 2744 | 896 | 806 | 804 | 1026 | 2.47 | 10102 | 5155 |
| K512 2 f | 0.12 | 2613 | 772 | 6960 | 1740 | 3089 | 1138 | 472 | 811 | 1032 | 2.47 | 11460 | 4500 |
| K512 2 t | 0.12 | 2584 | 807 | 4750 | 1583 | 2757 | 848 | 508 | 761 | 1007 | 2.46 | 9238 | 4488 |
| K512 3 f | 0.10 | 2570 | 854 | 7012 | 1753 | 3093 | 1119 | 528 | 893 | 1008 | 2.68 | 11533 | 4521 |
| K512 3 t | 0.13 | 2575 | 833 | 4915 | 1638 | 2753 | 906 | 505 | 796 | 997 | 2.47 | 9410 | 4494 |
| K512 4 f | 1.27 | 2580 | 875 | 7238 | 1810 | 3097 | 1162 | 468 | 932 | 1215 | 2.58 | 12028 | 4790 |
| K512 4 t | 0.11 | 2568 | 844 | 4752 | 1584 | 2762 | 866 | 529 | 739 | 1003 | 2.48 | 9261 | 4509 |
| K512 5 f | 0.13 | 2576 | 699 | 7273 | 1818 | 3091 | 1183 | 466 | 881 | 1045 | 2.47 | 11678 | 4405 |
| K512 5 t | 0.13 | 2508 | 746 | 4739 | 1580 | 2760 | 836 | 512 | 769 | 1008 | 2.46 | 9077 | 4338 |

### Turbo versus fast

PSNR uses RGB squared error and peak 255 in dB. SSIM uses population
luma statistics with constants 6.5025 and 58.5225. Patches are aligned
nonoverlapping 64×64 tiles. SSIM is the tile mean. Minima are independent.
Sobel retention divides the sum of pointwise minimum gradient magnitudes
by the reference sum, excluding the outer pixel. The proposed experimental
veto triggers below 20 dB minimum PSNR or 0.80 minimum SSIM, below 0.80
Sobel on 1, 2 or 4, or when either available OCR check fails. Local
Tesseract sparse text recognition checks the literal substring after
uppercasing and removing whitespace. The decimal point matters.
These thresholds are screening choices, without human calibration.

| Run | PSNR | Min PSNR | SSIM | Min SSIM | Sobel | OCR fast / turbo | Veto |
|---|---:|---:|---:|---:|---:|---|---|
| K1024 1 | 13.328 | 6.867 | 0.457 | -0.667 | 0.467 | Y / N | Y |
| K1024 2 | 21.376 | 11.124 | 0.885 | 0.116 | 0.720 | N / N | Y |
| K1024 3 | 25.198 | 11.862 | 0.920 | 0.344 | 0.752 | — / — | Y |
| K1024 4 | 15.222 | 7.491 | 0.635 | -0.042 | 0.629 | — / — | Y |
| K1024 5 | 28.796 | 17.199 | 0.961 | 0.013 | 0.735 | — / — | Y |
| K512 1 | 13.804 | 8.340 | 0.638 | -0.024 | 0.587 | N / N | Y |
| K512 2 | 17.292 | 11.798 | 0.631 | 0.057 | 0.530 | Y / Y | Y |
| K512 3 | 29.053 | 18.964 | 0.978 | 0.810 | 0.813 | — / — | Y |
| K512 4 | 14.742 | 10.718 | 0.613 | 0.002 | 0.633 | — / — | Y |
| K512 5 | 31.583 | 21.829 | 0.981 | 0.737 | 0.782 | — / — | Y |
| I512 1 | 14.848 | 9.223 | 0.656 | -0.097 | 0.538 | N / N | Y |
| I512 2 | 15.878 | 6.810 | 0.678 | -0.058 | 0.348 | Y / Y | Y |
| I512 3 | 19.171 | 11.896 | 0.845 | 0.151 | 0.711 | — / — | Y |
| I512 4 | 10.221 | 4.049 | 0.174 | -0.204 | 0.173 | — / — | Y |
| I512 5 | 16.360 | 12.575 | 0.834 | 0.253 | 0.458 | — / — | Y |

### Completed strict reference check

| Run | PSNR | Min PSNR | SSIM | Min SSIM | Sobel | OCR ref / run | Veto |
|---|---:|---:|---:|---:|---:|---|---|
| K512 1 f | 15.177 | 8.727 | 0.749 | 0.067 | 0.668 | N / N | Y |
| K512 1 t | 15.780 | 9.348 | 0.748 | 0.062 | 0.614 | N / N | Y |

### Reproduction

Use an attended device shell with the installed FastRPC runtime, local
skeleton and ABI includes configured. ROOT contains the local
`flux2-klein` and `ideogram-46` directories with their manifests.
The suite removes temporary images when done. The optional scoped mode
needs a user systemd session. Check device and HMX counters for fallback.

```sh
cargo build --offline --locked --release -p image-flow --features npu-device \
  --example amdahl_typography_veto
bench=target/release/examples/amdahl_typography_veto
"$bench" --scoped "$ROOT"
```

The recorded sweep used the single-request entry point with an external
queue timestamping stderr lines (monotonic seconds, space, line) and the
same per-request scopes. The suite command incorporates that collection.
For a single strict check use the zero-based index and identical seed.
Keep the matched images in a temporary directory for comparison.

```sh
OXE_IMAGE_PROFILE=1 "$bench" "$ROOT" flux2-klein 512 0 strict "$tmp/ref.png"
"$bench" compare "$tmp/ref.png" "$tmp/fast.png" 0
"$bench" profile "$tmp/meta.json" "$tmp/timestamped.log"
```
