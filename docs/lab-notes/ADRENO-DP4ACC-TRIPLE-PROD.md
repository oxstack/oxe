# Adreno mixed dot, shared suffix index and strict parity

**Silicon only · Snapdragon X Elite X1E80100 · 13 December 2026**

This branch experiment started at `519a724` on one 12-core Oryon, 30.72 GiB, Adreno X1-85 (6 SP) and Hexagon v73 machine. It covers Linux aarch64, Turnip 26.3.1, USB PD, schedutil and boost disabled. X Plus verification is separate. All live runs used a user scope with `MemorySwapMax=0`. The existing service stayed up.

## What runs

The optional sibling `oxe-triple --draft-v1` still receives a 256-token prompt index and eight-token keys. Only proposals cross back to the strict verifier. The usual auto eligibility, measured cost per committed token, stale-key and timeout checks still apply. Both accelerators work on the **draft**. Only the target can commit a token or write target KV.

* When Vulkan 1.3 has integer dot enabled and reports accelerated packed mixed 4×8 but no accelerated packed signed 4×8, the helper selects [the mixed shader](../../crates/triple/src/suffix.comp). It shifts each signed query byte by XOR with `0x80`, including masked zeros. Each row starts at `−128 × sum(w)`, computed once at upload. Thus every signed score equals `sum((a + 128) × w) − 128 × sum(w)`. The shader computes all eight suffix lengths and votes over the same 233 continuations. The integer score is exact. Floating-point vote reduction can differ for near ties, so the strict logit check is separate.
* One immutable 274,432-byte system-heap allocation holds 270,336 bytes of existing HMX W8A8 records, 256 signed GPU corrections and 256 eight-byte continuations. The GPU reads 16 of the 128 bipolar features per token directly from those records. The CDSP reads the whole fingerprint. There is no second copy of the weights or a device-to-device transfer on the shared path. Query and result buffers remain private.
* The helper brackets CPU writes with DMA-BUF sync, seals the allocation and imports it into CDSP and Vulkan. Vulkan takes a duplicate fd on successful import. Only read-only weights are shared. A failed import retries a staged upload. Unsupported dot features or failed mixed setup fall back to the previous FP16 ensemble. A failed helper leaves the CPU verifier in charge.

## Device checks

`suffix-check` ran the same compute pipeline as the pipe with 233 deterministic keys. For **each** upload path, every one of 477,184 raw integer scores matched a signed CPU dot, and 233/233 eight-token vote tails matched the FP16 helper. Staged and shared HMX outputs matched bitwise across 59,648 finite f32 values. The packing test also covers signed extremes, padding, all eight masks, duplicate IDs and every interleaved tile.

With `MESA_SHADER_CACHE_DISABLE=true MESA_LOG_LEVEL=info IR3_SHADER_DEBUG=cs,disasm,nocache`, the two suffix shader listings each had 128 `dp4acc.mixed.low` instructions. A separate trace restricted to `/dev/dma_heap/system` confirmed successful `DMA_HEAP_IOCTL_ALLOC` calls. The timings below exclude tracing. Each cell is the median of three per-process medians, 233 synchronous queries each, with a corresponding FP16 query in every iteration.

| Upload | FP16 µs | Mixed µs | FP16 / mixed |
|---|---:|---:|---:|
| Staged | 590.22 | 109.69 | 5.38× |
| Shared DMA-BUF | 580.79 | 108.60 | 5.35× |

The query comparison includes FP16 attention and host vote reconstruction versus integer scoring and GPU vote reduction. It does not isolate the instruction cost. The small staged/shared difference alone cannot establish a DMA-BUF speedup.

For the production pipe, four processes per mode each took ten warmup keys and two passes over those 233 keys. Every 466-frame payload matched SHA-256 `bd95f18c19cf8f4593dfec30f32d8af849dd8ef6a9c39d3a9a686949d3826537`. Median setup fell from 53.40 ms (FP16) to 46.63 ms (staged) and 43.19 ms (shared). Median first response took 56.43, 49.53 and 45.80 ms. Sustained round trips were noisy and regressed in this run. The median of process medians was 302, 346 and 612 µs respectively. The pipe includes concurrent CDSP work and worker wakeups.

## MiniCPM5 strict 10+2

MiniCPM5-15B-A2.5B Q4_K_M with DSpark used Oryon cores 0–9 for verification, 10 for Hexagon and 11 for Vulkan. The [HTTP harness](../../tools/lab/triple_prod.py) used `--ctx-size 1024`, depth 7, CPU prefill, one sequence, greedy strict decoding and no prefix reuse. The helper-off, FP16 and mixed-DMA-BUF processes produced identical SHA-256 digests of all 65 × 130,560 prediction logits for each input. Only the late-conflict case started the helper under the default eligibility policy, with three jobs on each audit. Every timed completion also matched all 65 output IDs.

These are medians of five requests per case with audit off. The rows give wall time in ms followed by server decode tok/s. Wall includes prefill, helper startup if eligible, and the loopback response. Model load is excluded.

| Input | Helper off | FP16 | Auto mixed + DMA-BUF |
|---|---:|---:|---:|
| Late conflict, 261 tokens | 935.05 / 179.47 | 955.21 / 167.85 | 954.69 / 172.57 |
| Earlier conflict, 257 tokens | 802.42 / 262.25 | 817.75 / 261.65 | 812.53 / 260.07 |
| Repeat, 257 tokens | 812.88 / 264.51 | 807.88 / 260.77 | 813.18 / 260.62 |

On the eligible input the change gave **1.028× decode** versus FP16. The 0.52 ms wall difference was within run variation. Helper-off was faster overall. The two bypass rows measure ordinary CPU variance. A kernel gain alone does not justify dispatching on every request.

| HTTP fixture | SHA-256 of strict logit rows |
|---|---|
| Late conflict | `227441a731e2ddbdca08f2a6370986346a77c8391b86c8dd64c65ee7f1e913c9` |
| Earlier conflict | `2a820733c7ebd795c71a6a34257f94af112076598f340323197a13c4c24608d3` |
| Repeat | `040ae5d60a72758ec5a45b56a0f779fbfb9cc8ccb8ab451e05a27c4a4e358baf` |

The separate `conflict` replay uses a restored 256-token prefix and 64 new tokens. Both implementations matched step decoding bitwise on **8,355,840/8,355,840** logits, including a forced rejection and stale lookahead discard. Both triple runs needed four verifier calls. Setup fell from 50.26 to 39.16 ms. With setup excluded, median triple decode over five rotated runs took **258.53 ms FP16 and 280.15 ms shared**. This was a slowdown. The corresponding single-step controls took 1,082.04 and 1,087.65 ms. These replay results are separate from the HTTP comparison.

## Native Wave 4

[All 180 timings with raw 4B samples](ADRENO-DP4ACC-TRIPLE-PROD.csv) use Oryon core 4. Wins count individual timers where the median off time exceeded the median on time. The correctness checks compare output bytes. Every timed 4B replay also matched 14,906,688 bytes, with the stack and loop checks enabled.

| Suite | Faster | Byte-identical output | Protocol |
|---|---:|---:|---|
| 4A | 11/11 | 6,040,576 bytes | `taskset -c 4 crates/kernels-sys/tests/asm_wave4_fused.sh 20000` |
| 4B | 125/125 | 7,626,960 bytes | `CPU=4 REPS=100 ATTN_REPS=1000 crates/kernels-sys/tests/asm_wave4_oryon.sh native` |
| 4C | 44/44 | 56,008,492 bytes | `crates/kernels-sys/tests/asm_wave4_kv_quant.sh 4`, five alternating pairs |

`oxe_w4_decode8` streams four-row panels in one call with separate, aligned activation codes and scales (8.5 KiB scratch). It handles two adjacent 136-byte blocks at a time, with independent loads in the first, paired loads in the second and L1 prefetch four blocks ahead. The FMLA order stays fixed. Odd block counts use the existing direct loop. The IQ4_XS leaf keeps its four streams three blocks ahead in L1.

**180/180 on pooled medians for the final kernels, 179/180 on each of the last two suites.** Every tested output matched at zero ULP. The one-lane Q8_0 case is timing-sensitive. A repeatable 180/180 in individual suites remains unproven.

Each 4B round ran off/on/on/off. The harness builds separate GEMV, attention and V executables. The CSV pools every round since the respective executable's kernel source last changed. GEMV and attention have nine rounds (18 samples per side). The V executable, which also links IQ4_XS, has six (12 per side) following the IQ4_XS prefetch change. The last two suites used SHA-256-identical executables. The first set below predates the IQ4_XS change and uses the same final GEMV code.

| Three-round set | Q8_0 off µs | Q8_0 on µs | Ratio | 4B wins |
|---|---:|---:|---:|---:|
| Two-block GEMV, earlier IQ4_XS | 308.9565 | 295.5075 | 1.0455× | 124/125 |
| Final IQ4_XS | 302.0215 | 316.1275 | 0.9554× | 124/125 |
| Confirmation | 315.1045 | 317.1860 | 0.9934× | 124/125 |
| Last two sets only | 303.0210 | 316.1275 | 0.9585× | 124/125 |
| All samples of each final kernel | 306.6975 | 300.2525 | 1.0215× | 125/125 |

The Q8_0 shape is type 80, one lane, 8,192 × 2,048. The earlier single-block candidate took 328.2425 µs against 318.1490 µs off. The final IQ4_XS median was 374.6725 µs against 522.1085 µs off (1.394×). Its earlier version took 532.2830 µs against 500.2705 µs off.

## Qwen4 R4, output 52

On Qwen4-35B-A3B UD-Q4_K_S, the 5,504-token Rust input had little-endian u32 SHA-256 `ffeb241560cb4df5a70c3a4281a4a636f35db176211a7c5d772879a31d8d90c8`. The main comparison used `--ctx-size 16384 --ubatch-size 2048 --oxe-npu-prefill device`, one session, 331 dense W8 linears and 12 hot slots per layer. The replay used 129 strict tokens each on lighthouse prose, fresh Rust and the warm edit before a fresh 65-token run with reuse off. The long MoE calls were 4,096 and 1,408 tokens in both traces.

An instrumented control on the original planner capped the cache at or below normal admission and logged expert IDs and prediction rows. Both outcomes from the previous gate reproduced with drafting disabled. The logits already differed on row one. Token 52 was the first winner change. The two values were well over one ULP apart.

| Actual slots per layer | HMX experts, first layer | Logit 850 at 52 | Logit 17667 at 52 | Winner |
|---:|---:|---:|---:|---:|
| 235 | 65 | 22.215147 | 22.126518 | 850 |
| 244 | 66 | 22.112215 | 22.002138 | 850 |
| 243 | 66 | 21.937733 | 22.094944 | 17667 |

Residency changed both the order and size of the first I/O wave. Taking a percentage of just that wave changed which experts used HMX arithmetic. Equal counts could still select different IDs. The exact original pairing of counts and winners varied with the cache contents.

The new planner orders all active experts by decreasing routed pair count, then increasing expert ID, before splitting the I/O work. It sizes the HMX share from the whole layer and keeps that prefix together in wave zero when it fits alongside the next prefetch. CPU work can still prefer resident experts. The ready slice bounds access to slots. A fully HMX-covered wave cannot also be claimed by the CPU. Smaller pools that cannot fit the prefix plus prefetch retain the previous bounded streaming behavior.

With the fix, actual quotas 223, 235 and 243 in the instrumented replays selected 67 HMX experts on the first layer. At token 52 the two logits were 22.086443 and 22.194094, so 17667 won. All 65 × 248,320 logit values matched by SHA-256. The ranking regression test exercises 250 active experts, tied counts, different arrival orders, full residency, 235 and 244 slots, and insufficient room for the next prefetch.

**Production confirmation.** The uninstrumented release server admitted 222 experts with DFlash2-BF16 and 242 with `--spec-type none`. All four requests matched across processes, both token IDs and full prediction-row hashes. The long output token SHA-256 was `26601e6e6c5acf38d2e9e52d598e2e81be6861a9f653b12d1175e75af569963d`. Its logit SHA-256 was `787b80c08c97ef4a1fa8a56abd2804696867409610161f45ce57cfc969e4554a`, also matching the three instrumented replays. This resolves the observed long-input discrepancy for these runs. It changes which arithmetic partial residency uses to follow the full-residency plan. It cannot preserve both conflicting historical token streams.

Two more instrumented plain runs at context 8,192 admitted 235 and 236 slots. Both matched the same full long logit hash. The exact 235/244 pair was covered in the regression test. Post-fix live admissions varied with available memory.

One instrumented draft run at 223 slots gave a different 129-token prose output (`fc7bd07376` versus `434eed19d8`, SHA-256 prefixes). That prompt had only 24 tokens and no HMX MoE dispatch. A fresh process at the same 223 slots reproduced the expected `434eed19d8` tokens and full logit hash. The discrepancy did not occur in the production pair. Its cause remains unresolved.

For this comparison set `OXE_TRIPLE_SILICON=off OXE_TRIPLE_AUDIT=1 OXE_PREWARM=1 OXE_NPU_STRICT=1 OXE_BATCH_MAX_SEQS=1`. Use the [wave3 HTTP harness](../../tools/lab/wave3_http.py) long Qwen prompt and the port 18372 completion API at temperature zero with EOS ignored. The draft process uses depth 7. The diagnostic quota cap and tracing code were removed before building the production server.

## Reproduction

Use the installed open-source FastRPC headers, glslang and a compatible separately installed skeleton. From the repository root, in a fresh attended no-swap scope, run the following. The helper and HTTP server need to be siblings.

```bash
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/freedreno_icd.json OXN_ATTENDED=1
export OXE_VK_ATTN=0 OXE_VK_VERIFY=0 OXE_VK_ZEROCOPY=0 OXE_VK_QSA=0 OXE_PREWARM=0
cargo build --locked --release -p server --bin oxe-server --features flash-npu-device
cargo build --locked --release --manifest-path crates/triple/Cargo.toml --features x-elite
d=$(mktemp -d)
cp target/release/oxe-server "$d/"
cp crates/triple/target/release/triple "$d/oxe-triple"
OXE_TRIPLE_SILICON=1 "$d/oxe-triple" suffix-check
model=/var/lib/local-ai-models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
for gpu in f16 auto; do
    OXE_TRIPLE_SILICON=1 OXE_TRIPLE_GPU="$gpu" "$d/oxe-triple" conflict "$model"
done
python3 -B tools/lab/triple_prod.py mini "$d/logs" --elite-gpu --server "$d/oxe-server" --models /var/lib/local-ai-models
```
