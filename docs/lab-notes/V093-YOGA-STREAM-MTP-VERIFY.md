# Yoga · Qwen4 cold reads and native MTP

**Keep whole reads and the 0.45/0.35 floors. Leave native MTP lane dropping off.** On December 18, 2026, no candidate consistently improved streamed decode without losing resident throughput. Splitting an isolated encrypted read cut its median from 3.987 ms to 1.300 ms, but the single-ring split reduced streamed decode from 10.383 to 8.680 tok/s. These are single-prompt engineering measurements.

## Direct reads

Yoga X1 Elite, 12 cores, 32 GiB, Linux 7.3.6-47-omarchy, Micron MTFDKCD1T0TGE-1BK1AABLA. Initially `df -h / /home` showed the same 800G LUKS2 root with 216G used and 579G available. The GGUF volume is plain ext4 on nvme0n1p2 with 17G available. Its existing Qwen4-35B-A3B-UD-Q4_K_S R4 sidecar has a v4 manifest. [bd6274a6](https://github.com/oxstack/oxe/commit/bd6274a6f3f6969bc1fd04a672a0034f3c0328e3) requires v5, so the server built a separate 19,394,461,696-byte sidecar on encrypted root from the same two shards. Only v5 served live requests.

Median latency in µs for one 2 MiB range, with each pass shown in order.

| Rings × reads per ring | Part | ext4 passes | Median | LUKS passes | Median |
|---|---:|---|---:|---|---:|
| 1 × 1 | 2 MiB | 855.16, 940.36, 923.75 | 923.75 | 3367.45, 4002.81, 3986.61 | 3986.61 |
| 1 × 2 | 1 MiB | 857.03, 804.79, 857.24 | 857.03 | 2999.58, 2928.75, 1438.91 | 2928.75 |
| 1 × 4 | 512 KiB | 836.41, 799.74, 841.56 | 836.41 | 1300.26, 1271.04, 1309.22 | 1300.26 |
| 2 × 1 | 1 MiB | 938.28, 961.67, 775.31 | 938.28 | 2540.16, 2124.43, 2485.26 | 2485.26 |
| 4 × 1 | 512 KiB | 1105.62, 1107.19, 1089.38 | 1105.62 | 2043.65, 2308.54, 2379.06 | 2308.54 |

Read-only `O_DIRECT`, plain liburing rings of depth 8, 4 KiB aligned buffers. Each pass used 20 warmups then 300 reads at offsets `((2591*i + 137) % 9200) * 2 MiB`, starting at i=0 for warmup. Rotate starting configuration by two each pass. One submit per ring, one range outstanding. Workers used CPUs 3, 7, 10, 11 in order. Timing on worker zero includes start and finish barriers for multiple workers. All completions returned the requested bytes. Differences between volumes include filesystem, file placement and device state. The timings cannot isolate AES cost.

## Strict decode

Release server with `flash`, CPU prefill and decode, 8 decode and 10 batch threads, context 2048, ubatch 512, reasoning and idle reprefill off. Native MTP with `--spec-draft-n-max 5` (startup reported depth 4 for the controlled sweep). Set `OXE_MTP_TREE=0` to exercise the same floor logic at both quotas. The default resident planner can bypass those constants. Set `OXE_QWEN4_EXPERT_LIMIT_MIB=6214` for 86 and leave it unset for 256. Wait for prewarm and check the reported quota on every launch.

One fresh process per row, three consecutive ephemeral `/completion` requests with temperature 0, cache_prompt=false, 25 prompt tokens, 48 output tokens. Expert cache carries over within each row. The fourth request adds `"verify": true` and is excluded from throughput. The prompt includes one newline.

```text
Question: How does a Linux filesystem handle a random read from an NVMe drive? Give a concrete example.
Answer:
```

The temporary test binary used runtime switches for these comparisons. Base uses the 0.45 step and 0.35 cumulative floors. High uses 0.65 and 0.50. Drop supplies cumulative MTP probabilities, including the runner-up child’s joint probability, to both greedy argmax and receipt verification. It clears the graph setting after the call and bounds the tree walk by surviving rows. Prompt-copy, triple, calibrated tree and sampled routes were excluded from dropping.

Split divides demand reads of at least 1 MiB into four aligned parts on one worker. Pin 1 and Pin 4 use the existing `OXF_IO=cpus=3,7,10,11;rocket=1;split=N` as a separate matched pair. The normal Qwen4 queue already spreads whole records across up to four workers.

| Slots | Variant | Decode tok/s, passes 1–3 | Median tok/s | Shrinks, timed / receipt |
|---:|---|---|---:|---:|
| 86 | Base | 10.383, 8.671, 13.973 | 10.383 | 0 / 0 |
| 86 | Drop | 7.371, 13.248, 14.333 | 13.248 | 18 / 4 |
| 86 | High | 7.783, 9.580, 13.620 | 9.580 | 0 / 0 |
| 86 | Drop + High | 10.361, 12.032, 13.330 | 12.032 | 1 / 1 |
| 86 | Split | 7.986, 8.680, 13.380 | 8.680 | 0 / 0 |
| 86 | Pin 1 | 4.932, 6.028, 7.289 | 6.028 | 0 / 0 |
| 86 | Pin 4 | 2.686, 3.023, 4.652 | 3.023 | 0 / 0 |
| 256 | Base | 36.952, 41.790, 41.099 | 41.099 | 0 / 0 |
| 256 | Drop | 36.229, 42.438, 41.557 | 41.557 | 0 / 0 |
| 256 | High | 37.662, 41.857, 34.092 | 37.662 | 0 / 0 |
| 256 | Drop + High | 32.206, 42.305, 41.545 | 41.545 | 0 / 0 |
| 256 | Split | 31.270, 41.109, 34.223 | 34.223 | 0 / 0 |
| 256 | Pin 1 | 30.267, 38.402, 40.628 | 38.402 | 0 / 0 |
| 256 | Pin 4 | 35.925, 41.866, 42.274 | 41.866 | 0 / 0 |

The two promising MTP variants and their control were repeated in reverse order within each quota.

| Slots | Variant | Decode tok/s, passes 1–3 | Median tok/s | Shrinks, timed / receipt |
|---:|---|---|---:|---:|
| 86 | Base | 8.947, 10.696, 13.891 | 10.696 | 0 / 0 |
| 86 | Drop | 8.637, 11.051, 14.022 | 11.051 | 12 / 5 |
| 86 | Drop + High | 9.456, 12.163, 14.160 | 12.163 | 0 / 0 |
| 256 | Base | 35.841, 41.934, 41.954 | 41.934 | 0 / 0 |
| 256 | Drop | 38.169, 32.643, 26.608 | 32.643 | 0 / 0 |
| 256 | Drop + High | 36.117, 41.590, 41.354 | 41.354 | 0 / 0 |

The last column counts calls finishing with fewer active lanes than planned, summed over the three timed requests and separately for the receipt. No resident call shrank. Resident rates varied even when the expert reads under test were absent. Both unrestricted MTP variants fell below resident baseline in the repeat. Neither split strategy justified changing the I/O defaults. The higher floors alone lost at both quotas.

## Final gate with default planning

Separate release builds of unmodified main and a candidate restricted to Linux ARM strict greedy native MTP with partial expert residency. Both used the original floors. The candidate accounted for surviving lanes and the first drop layer in verification cost estimates. Unset `OXE_MTP_TREE` restored depth 5 on both builds. The order was base then candidate at 86, candidate then base at 256. The same prewarm, request and replay protocol applied.

| Slots | Build | Decode tok/s, passes 1–3 | Median tok/s |
|---:|---|---|---:|
| 86 | Main | 8.623, 11.268, 14.109 | 11.268 |
| 86 | Streamed only | 7.655, 8.966, 8.681 | 8.681 |
| 256 | Main | 34.201, 37.347, 36.751 | 36.751 |
| 256 | Streamed only | 34.480, 35.440, 33.599 | 34.480 |

Neither median cleared the gate. The resident guard excluded dropping at 256. Three passes cannot establish the cause of that slowdown. All experimental source changes were removed.

## Exactness receipts

All 24 rows passed the separate `"verify": true` replay against plain decoding on the same CPU backend. Every one of the 72 timed responses returned the identical 48 IDs with nonzero draft counts. The shared receipt covers positions, tokens and FP32 winning scores at zero ULP on the verified requests. The timed argmax requests were checked for ID equality only. No full-vocabulary or sampled parity claim.

```json
{
  "exactness_verified": true,
  "exactness_scope": "pos_token_top1_f32",
  "exactness_tokens": 48,
  "exactness_sha256": "73e6ab0e884f2db36ce043126cc70cc021cbbf7714b7a9984710a0f18d0d8574"
}
```

SHA-256 of the returned ID array encoded with Python `json.dumps(ids).encode()` was `b1482942a5240f70afc3fa1aff25fe4e6469642762a3ac5346106d1375d84c31`.
