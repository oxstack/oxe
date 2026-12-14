# Nanbeige strict HTTP batch parity on X Elite

**Open P0.** The two [showcase recordings](https://github.com/oxstack/oxe/blob/ad756515e92ccf1b32330082879778ae24c05a98/docs/lab-notes/V070-X-ELITE-SHOWCASE.json) fail on shared slots 4 and 2 respectively. The second response has the SHA-256 of empty content despite reporting 64 completion tokens. Neither recording contains generated token IDs. No live run below reproduced a mismatch, so the first divergent token and cause remain unknown. These are baseline measurements.

## Replay

Run on loopback with the original device-prefill configuration. Use a fresh server for each repetition. The reference's `runs.nano-b8` and `nanbeige_recheck.nano-b8` set `OXE_BATCH_MAX_SEQS=8`. The 32-client run sets it to 32. Set the limit explicitly when running eight clients against a 32-slot server.

```sh
git show ad756515e92ccf1b32330082879778ae24c05a98:docs/lab-notes/V070-X-ELITE-SHOWCASE.json > /tmp/showcase.json
# Exit 1 and two mismatches are expected for this historical check.
python3 -I tools/lab/nanbeige_batch_parity.py /tmp/showcase.json --recorded
# With the matching nano-b8 server running
python3 -I tools/lab/nanbeige_batch_parity.py /tmp/showcase.json --port 18519 --size 8
```

The checker verifies request hashes before sending, starts clients at a barrier, and compares each response with its own cache-disabled serial plain control. It runs short before shared and retains failed response text. Use the same prefill backend for both sides. CPU prefill changed six of eight shared outputs relative to device prefill, while matching CPU serial plain 8/8.

## Baseline evidence

12-core X Elite on Linux aarch64, engine `eeae9b4d64ab7ce3059845957b809abe3b1bf905`, release features `flash,flash-npu-device`, server SHA-256 `e701ae283f7f3558cf6c72faf7b8e0d8a12cf1102c3cd8cf9a24b82fcf5751cd`. Nanbeige4.3-3B Q6_K with DFlash2 Q4_K_M, strict greedy, 64 generated tokens, thinking disabled, 16,384 context, 4,096 ubatch, draft depth 7. HTTP batching and batch speculation on, device prefill, 32-slot limit.

| Clients | Prompt | Fresh processes counted | Content and message SHA-256 matches |
| ---: | --- | ---: | ---: |
| 8 | short | 1 | 8/8 |
| 8 | shared | 5 | 40/40 |
| 32 | short | 1 | 32/32 |
| 32 | shared | 1 | 32/32 |

The SHA-256 of the 112 concatenated binary content digests in table order, then process and ascending slot order, was `501c59491eca4df511bbd1ed0fd55178f2b9fa5d161522d2cbf9b6b1cff39c75`. All five B=8 processes ran short first. The other four short batches also matched. Peak VmHWM was 7,980,568 KiB at B=8 and 10,550,560 KiB at B=32. All scopes had MemorySwapMax=0 and zero peak swap. Each server exited cleanly after SIGTERM.

At the eight-slot limit, five further fresh processes matched 40/40 short and 40/40 shared, including two runs staggered after the barrier to replay the recorded queue orders. A fresh device serial plain replay matched 8/8 shared controls and solo DFlash2 matched both slot-0 prompts.

## Isolation

Additional runs with the `npu-device` build matched 8/8 shared without a draft model and 8/8 with batch speculation disabled. Plain batching reused 905 cached tokens for seven followers. DFlash2 disables that fork in `OxeEngine::can_fork`, so all eight requests ran prefill independently.

Temporary instrumentation hashed the serialized target state after each extra-slot prefill split and recorded the generated IDs. Across three speculative batches and one with batch speculation off, all 28 extra slots had the same 905-token KV hash. Each prompt had one final KV hash across its observations and zero non-finite prefill logits. The four batches and one plain batch produced identical 64-token sequences per slot. This checks the observed runs only. A failing trace is still needed to distinguish prefill corruption from a later decode error.
