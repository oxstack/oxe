# Qwen4 fixed-seed replay on Snapdragon X Elite

**The sampled regression starts at `66c8a151` (#246).** Native MTP draws from sparse proposals and consumes additional random numbers for acceptance and residual sampling. Proposal depth and copy selection depend on timing and history. That changed the sequence for an identical seed, so a later pass could seldom copy the earlier sampled answer. All four intermediate builds through #244 returned the same seed-42 token hash as `f8b0d76a`. The first differing hash came from #246. A change in hash alone says nothing about distribution bias.

`b024ec4e` routes fixed seeds through deterministic proposals and the existing point-mass Leviathan verifier. Each target row consumes one target CDF draw. A miss samples the conditional residual. Random seeds retain sparse proposals. Cold seeded acceptance can differ from sparse sampling.

**The apparent greedy collapse came from mixing session schedules.** The earlier baseline used three passes in one session. The interleaved singleton test used fresh processes running `6d3ed4c8` based on `6d053895`. On the original binary, rotating sessions on one server gave short-suite prose/code/sampled medians of 32/50/43 tok/s. Sharing one session gave 101/91/87. Prose accepted 49/101 drafts on the first shared pass and 84/88 on its second. Both had zero reused KV. Workspace and prompt history supply verified copy candidates even with prompt caching off.

## Yoga measurements

Linux aarch64, X1E-80-100, 32 GiB, Qwen4-35B-A3B-UD-Q4_K_S, read-only model and R4 sidecar, v73 HMX prefill, strict native MTP depth 3. Each timed process prewarmed 40 layers at 256/256. Context 17,408 and ubatch 2,048. The [receipt](V090-X-ELITE-MTP-REGRESSION-FIX.json) lists binary digests, hot slots, per-pass rates, draft counters where collected, output hashes and resources.

Three-pass medians in tok/s include the first pass and two repeats on one fresh server per revision. 4K and 16K measure whole-prompt prefill with eight output tokens. Other columns measure 96-token decode. Edit prefills 828 tokens. Warm reuses all 828. Both may reuse draft history.

| Revision | 4K | 16K | Prose | Code | Edit | Warm | T=0.6 | Peak RSS GiB | Idle % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f8b0d76a | 368.1 | 321.4 | 95.1 | 99.9 | 38.9 | 38.7 | 91.3 | 21.96 | 0.10 |
| 6d053895 | 335.0 | 315.5 | 116.7 | 92.8 | 121.2 | 97.7 | 38.6 | 21.94 | 0.00 |
| e71461ed | 368.0 | 310.3 | 96.8 | 95.0 | 99.4 | 100.9 | 39.9 | 21.98 | 0.00 |
| b024ec4e | 351.6 | 310.3 | 91.8 | 80.7 | 79.6 | 99.0 | 79.4 | 22.04 | 0.00 |

First-pass prose/code/edit/warm/sampled were 37.8/50.5/57.8/81.0/40.6 on the fix. Single-pass #244 → #246 was 39.8/47.5/31.3/44.4/41.4 → 38.6/51.2/58.9/107.0/41.9 in the short suite. These runs retain the edit gain. The primary medians miss the code and sampled thresholds. The higher rates require repeat history. Both `6d053895` and the first fixed run used nine hot RPC slots per layer. The earlier baseline and `e71461ed` had ten.

### Separate ten-slot confirmation

With ten hot slots and `--passes 4`, medians over **repeats only** (passes 2–4) reached 89.7 prose, 102.6 code, 120.8 edit, 132.6 warm edit and 94.7 sampled tok/s. Prefill was 366.2/314.8 tok/s. Peak RSS was 22.01 GiB and idle CPU was 0.00%. All 24 greedy and four sampled hashes matched plain. Including the first pass instead (passes 1–3) gave 37.3/85.0/120.8/129.3/90.0 for decode. Prose varied from 32 to 114 tok/s on consecutive repeats with 88/89 and 87/88 accepted drafts. The hot-slot count alone cannot explain this variance.

## Checks and limits

The primary fixed run matched the same binary with speculation disabled on 18/18 greedy token hashes (six cases × three passes) and 3/3 seed-42 samples. Both `6d053895` and `e71461ed` matched 18/18 greedy and 0/3 samples. A fixed seed is a reproducibility check. The independent sampling tests cover the probability law.

- Run `python3 tools/lab/snapdragon/mtp_replay.py --port PORT --check-replay` once per dedicated fresh server. Use `--short --rotate` for the session control. Sampling uses seed 42, top-k 32 and top-p 0.9. Use `--spec-type none` for the plain reference.
- Each unit used `MemorySwapMax=0` and graceful shutdown. Full runs recorded zero peak swap. Idle covers ten seconds. The host already had swap in use. Admission needs about 20.72 GiB available at sizing for 18.06 GiB of experts and 2.66 GiB of reserve (2,304 MiB OS, 191 MiB KV, 224 MiB verification). #244 admitted 250 at 20.31 GiB and 256 at 20.80 GiB. No floor was lowered. Lookahead is inactive for fully warm pools.
- The opt-in device test `native_mtp_full_row_replay` checks dense verification against argmax replay after restoring a compact checkpoint. With 256 experts, all 39 rows at widths 2/4/8/25 were bit-identical, including the filtered sampling distributions. This tests replay within a backend.
- Partial residency remains unresolved. With a 24 GiB cgroup limit, one 254/256 launch with ten hot slots differed from the resident hashes starting at width 2 despite a matching final prefill row. Runs at 253 and 254 (nine hot slots in the latter) matched. Dense and replay agreed within each launch. Keep partial runs out of the resident gate.
