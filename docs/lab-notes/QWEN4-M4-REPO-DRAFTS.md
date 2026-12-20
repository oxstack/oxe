# Qwen4 Metal repository drafts on M4 Pro

This experiment uses [af3da0a2](https://github.com/oxstack/oxe/commit/af3da0a27a95106c613ff0fe276e428653bd4341), based on 11d67a54. All new switches default to off. Hardware was a physical Apple M4 Pro with 48 GiB on macOS 27.3. One Rust 1.100.1 release server with the flash feature ran every comparison. Both Qwen4-35B-A3B UD-Q4_K_S shards and the R4 sidecars were APFS clones. The server used a 16,384-token context, native blk.40 MTP, 256/256 resident experts per layer, and strict Metal. Plain used the same binary with `--spec-type none`.

The [request evidence](QWEN4-M4-REPO-DRAFTS.json) records the exact user messages, process order, binary checksum, verification counts, timings and peak RSS. Token digests use little-endian uint32 IDs. Text digests use compact JSON strings encoded in UTF-8. The reference process was launched with the local model path, loopback host, port and `--spec-type none`. Each speculative run omitted that final option.

## Cold coding runs

Each arm ran in a fresh loopback process with an isolated home and cache. Each prompt used a separate session, thinking disabled, temperature zero, cache disabled and up to 160 tokens. Coding tasks used the checkout at the linked revision. They cover implementing GGUF tensor bounds checks, changing nm diagnostics in the Apple build script, reviewing header parsing for overflow and documenting the M1 fallback. The four outputs contained 115, 160, 160 and 160 tokens. The table divides all 595 tokens by total server decode time. It excludes indexing, startup and prefill.

R indexes the checkout with `OXE_WORKSPACE_SAM`. F enables `OXE_ONLINE_FAST_WEIGHTS` and A enables `OXE_ASYNC_DRAFT_OVERLAP`. A dash means off. Existing session history keeps its default. All coding runs set `OXE_MTP_TREE_TRACE=1`. Accepted counts exclude the target anchor. Repo use is the percentage of rounds selecting a repository chain after comparison with local candidates. Prepared counts a post-commit proposal matching the verified path and next anchor. RSS is macOS wait4 peak in GiB and excludes some unified memory costs.

| RFA | tok/s | vs off | Accepted/round | Repo use | Online rounds | Callbacks | Prepared | Peak RSS | Plain parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| --- | 79.69 | 1.000× | 2.21 | 0/185 (0.0%) | 0 | 0 | 0 | 18.10 | 4/4 |
| --A | 80.22 | 1.007× | 2.23 | 0/184 (0.0%) | 0 | 184 | 40 | 17.36 | 4/4 |
| -F- | 75.23 | 0.944× | 2.23 | 0/184 (0.0%) | 0 | 0 | 0 | 17.04 | 4/4 |
| -FA | 79.75 | 1.001× | 2.23 | 0/184 (0.0%) | 0 | 184 | 40 | 17.51 | 4/4 |
| R-- | 74.43 | 0.934× | 2.21 | 11/185 (5.9%) | 0 | 0 | 0 | 17.44 | 4/4 |
| R-A | 77.31 | 0.970× | 2.19 | 11/186 (5.9%) | 0 | 186 | 40 | 17.70 | 4/4 |
| RF- | 73.88 | 0.927× | 2.18 | 11/187 (5.9%) | 0 | 0 | 0 | 18.10 | 4/4 |
| RFA | 77.87 | 0.977× | 2.21 | 11/185 (5.9%) | 0 | 185 | 39 | 18.25 | 4/4 |

All 32 outputs matched plain Metal. All-on lost 2.3% relative to all-off. Of its 11 repository selections, five accepted no draft tokens. No session transition chain was selected on these cold prompts. The source index reached the two-million-token limit.

One pass per arm cannot distinguish small changes from timing noise. The callback counts establish execution between commit and wait. They do not measure the fraction hidden by GPU work. CPU test processes were active during parts of the experiment. Clocks and OS caches were uncontrolled.

| Task | Off tok/s | All on tok/s | Change |
|---|---:|---:|---:|
| code | 78.89 | 65.66 | -16.77% |
| refactor | 101.81 | 99.10 | -2.66% |
| review | 72.94 | 71.70 | -1.69% |
| edit | 71.31 | 78.28 | +9.77% |

## Default regression check

The [standard schedule](V091-APPLE-M4-PRO-FINAL.md) used the v0.5.18 workspace source, 4,096 and 16,320 input tokens, 64 outputs for each prefill, 128 prose, 160 code, 192 per edit and 48 sampled tokens at temperature 0.6 with seed 42. Each warm edit reused 985 tokens. Three fresh default processes matched one fresh plain replay on 21/21 requests for prompt and output ID hashes, text hashes, lengths, cache counts, stop type and truncation. All seven plain prompt and output ID hashes also matched the historical Q4 reference. This is same-backend token parity. A single seed cannot establish sampling distribution equivalence.

| Workload | [v0.9.3 preview](V093-APPLE-M4-PRO-FINAL.md) | Default median | Change |
|---|---:|---:|---:|
| 4K prefill | 618.90 | 626.25 | +1.19% |
| 16K prefill | 641.05 | 657.18 | +2.52% |
| Prose | 67.49 | 67.43 | -0.09% |
| Code | 71.33 | 71.16 | -0.23% |
| Cold edit | 116.88 | 116.66 | -0.19% |
| Warm edit | 149.61 | 151.90 | +1.53% |
| Sampled | 75.27 | 78.89 | +4.81% |

Rates are tokens per second. Peak default RSS was 17.99 GiB. The comparison is historical and cannot establish zero regression. The switches remain opt-in.

## Online table diagnostics

With only fast weights enabled, three 160-token requests for JSONL records sharing file paths, expert counts, dispatch variants and review statuses used one named session. They matched plain on all three outputs, but the online table won none of 104 rounds.

A separate synthetic test used fragments of the “quick brown fox” pangram to isolate short transitions. Equal repetitions yielded no online selections. With increasing repetition counts for successive four-token fragments and the first two answer tokens supplied as a prefix, the online table supplied two of five rounds. Both accepted four drafts. Both synthetic runs matched their plain replays. These diagnostics establish that the online path can contribute, without demonstrating a benefit on ordinary coding requests.
