# v0.9.0 preview — Agent message checkpoints on Snapdragon X Plus

Editing an earlier tool result after six short exchanges reduced time to first streamed content by 6.5× to 32.8× across six paired requests in this run. The server kept a checkpoint after processing a large source file. It still evaluated the changed result and the following messages. The median restore time on those six edits went from 2.66 to 1.35 ms. The main saving came from processing fewer prompt tokens.

[Baseline e2c2e823](https://github.com/oxstack/oxe/commit/e2c2e8234572f43d5c2ed5c61151d5be8bfbd7ab) · [Preview code](https://github.com/oxstack/oxe/commit/d5ef1995391d88d19eb7e1e15ee6f2e3618c838a) · [Measurements and SHA-256 digests](V090-AGENTIC-BOUNDARY-CACHE.json)

## Results

One ordered trajectory per size per build, without averaging. Times are milliseconds. The 4K trajectory used `/v1/chat/completions`, 8K used Anthropic `/v1/messages` and 16K used OpenAI `/v1/responses`. These are synthetic Claude Code and Codex style requests sent directly over loopback HTTP. The first request at each new size can reuse a common system prefix. The arrows show baseline → preview.

| Size | Step | Prompt tokens | Reused tokens | Base TTFT | Preview TTFT | Ratio | Restore |
|---|---|---:|---:|---:|---:|---:|---:|
| 4K | initial | 4081 | 0 → 0 | 4045.4 | 4161.5 | 0.97× | 1.20 → 1.17 |
| 4K | append | 4136 | 4074 → 4074 | 120.1 | 114.9 | 1.04× | 1.19 → 1.21 |
| 4K | edit | 4136 | 266 → 3882 | 3756.4 | 535.8 | 7.01× | 2.86 → 2.79 |
| 4K | repeat edit | 4136 | 266 → 3882 | 3701.8 | 566.0 | 6.54× | 2.42 → 1.76 |
| 4K | mid edit | 4136 | 266 → 2169 | 3688.3 | 2343.7 | 1.57× | 1.81 → 1.50 |
| 8K | initial | 8178 | 266 → 266 | 8528.9 | 8723.0 | 0.98× | 1.64 → 2.62 |
| 8K | append | 8233 | 8171 → 8171 | 128.8 | 133.3 | 0.97× | 0.83 → 0.94 |
| 8K | edit | 8233 | 266 → 7979 | 8885.3 | 698.1 | 12.73× | 1.94 → 1.33 |
| 8K | repeat edit | 8233 | 266 → 7979 | 9428.5 | 1352.9 | 6.97× | 2.68 → 1.25 |
| 8K | mid edit | 8233 | 266 → 4425 | 9273.6 | 4936.6 | 1.88× | 1.84 → 1.84 |
| 16K | initial | 16285 | 266 → 266 | 21649.7 | 21505.9 | 1.01× | 2.48 → 2.18 |
| 16K | append | 16340 | 16278 → 16278 | 168.3 | 168.9 | 1.00× | 0.84 → 0.90 |
| 16K | edit | 16340 | 266 → 16086 | 23059.5 | 727.9 | 31.68× | 2.63 → 1.36 |
| 16K | repeat edit | 16340 | 266 → 16086 | 22527.7 | 686.8 | 32.80× | 3.00 → 1.33 |
| 16K | mid edit | 16340 | 266 → 8826 | 21615.9 | 12357.2 | 1.75× | 2.43 → 1.86 |

The system instruction and shell tool schema precede a generated Python file in two parts. A tool call and test result precede six follow-ups. Append adds a second call, its result and a summary request. Edit and repeat edit change the original test count. Mid edit changes an instruction near the middle of the file history while preserving the later text. Each turn requested 12 greedy tokens.

The client measured wall time from before request serialization to the first nonempty SSE output delta, excluding role metadata. The ledger reports restore separately. The process peak VmHWM was 1426.5 → 1426.1 MiB. Both scopes recorded 0 B peak swap with MemorySwapMax=0. After one second settling, each process used zero CPU ticks over five seconds (0.00% at 100 Hz resolution).

## Exactness and coverage

All 15 pairs matched both the streamed delta SHA-256 and the SHA-256 over little-endian float32 logits for all 12 × 248,320 entries per request. The server's `OXE_TRIPLE_AUDIT=1` selects the full-logits greedy path on both builds. This checks bitwise parity for the measured rows on the same backend. Qwen3.5 ran without a speculative draft. The hybrid model test also checks warm versus cold first-token logits, generated IDs and serialized state with MTP depths 0 and 2.

The message planner keeps the same prefill splits. Up to two turn slots favor expensive spans of at least 512 tokens. Live retained checkpoint payloads have a 512 MiB limit alongside the existing count and priority limits. Qwen4 RAM restore defers lookup and SAM indexing to the first speculative cycle. Its target recurrent copy has fixed size for a given configuration. Token comparison, disk or parked KV loading, prompt suffix evaluation and deferred indexing still depend on history length. This run does not measure Qwen4, Apple Metal, draft acceptance or a 64K session.

Named strict sessions can offer up to 256 previous answer tokens after an exact 64-token prompt suffix match. Only the target verifier can accept a proposal. Ephemeral or unnamed requests do not use this seed. No prompt text, token IDs or generated content are included in the measurements.

## Reproduction

Use a Lenovo IdeaCentre Mini 01Q8X10 with Snapdragon X Plus X1P-42-100, Linux aarch64 and the Qwen3.5 0.8B Q4_K_M GGUF from unsloth. The JSON records the model and binary digests. Build each revision from the workspace root with `cargo build --release --bin oxe-server`. Run the [harness](../../tools/agent_boundary_bench.py) once per binary, baseline first, with the weight conversion cache populated. Use distinct output paths. The private network namespace isolates port 18096. The harness disables parking and idle re-prefill to measure live checkpoints, uses an 18,432-token context and stops its own child with SIGTERM.

```sh
systemd-run --user --scope --quiet -p MemorySwapMax=0 unshare -Urn \
  sh -c 'ip link set lo up && exec python3 tools/agent_boundary_bench.py "$@"' \
  bench "$SERVER" "$MODEL" "$RESULT_JSON"
```
