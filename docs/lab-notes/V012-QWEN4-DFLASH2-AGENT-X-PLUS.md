# Snapdragon X Plus · Qwen4-35B-A3B · DFlash2 vs DFlash2-Agent

Measured 27 December 2026 on an eight-core Snapdragon X Plus (`X1P-42-100`), 32 GiB RAM, Linux aarch64. Release binary `oxe-server v0.11.0` (`57dc4979`).

## Goal & Setup

Compare two drop-in DFlash2 draft checkpoints for `Qwen4-35B-A3B` (`UD-Q4_K_S` with R4 expert sidecar) on `:strict` greedy decoding (`temperature=0`, `seed=42`, thinking disabled):

- **A (Published):** `RadixArk/Qwen4-35B-A3B-Dflash2` (`Qwen4-35B-A3B-DFlash2-BF16.gguf`, runtime repacked to `Q4_K` in `189.4 MiB`, loaded in `802 ms`).
- **B (Agent):** `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` (Apache-2.0 fine-tune of the published drafter on on-policy Qwen4 coding-agent loops and tool calls), converted 1:1 from `model.safetensors` into the identical 81-tensor BF16 GGUF layout (runtime repacked to `Q4_K` in `189.4 MiB`, loaded in `812 ms`). Both frozen tensors (`fc.weight` and `enc.output_norm.weight`) were verified bit-identical to the published GGUF before benchmarking.

All four arms ran in paired **ABBA** order (`A1 -> B1 -> B2 -> A2`), one loopback server at a time under `systemd-run --user --scope -p MemorySwapMax=0 -p MemoryMax=24G`:

```sh
oxe-server \
  --model Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --alias qwen4 --host 127.0.0.1 --port 18921 \
  --ctx-size 8192 --ubatch-size 1024 \
  --oxe-npu-prefill off --no-idle-reprefill \
  --spec-type draft-dflash2 --draft-model "$DRAFT" --spec-draft-n-max 7
```

Both arms used identical thread placement (`threads(dec,verify,prefill)=(6,7,7)`, quiet Oryon cores `1..7`), `84–85%` expert residency (`215–218/256` min experts/layer), one 16-token warmup request per server, and five deterministic `/v1/chat/completions` prompts (`agent_loop` with 3 tools, `tool_call` with 3 tools, `rust_code`, `code_edit`, `prose`).

## ABBA Throughput Results (`:strict` decode tok/s)

Rates are server-reported `timings.predicted_per_second`.

| Workload | Output tokens | A1 / A2 Published | A Mean | B1 / B2 Agent | B Mean | Delta (B vs A) |
|---|---:|---|---:|---|---:|---:|
| **Agent loop** (file edit + shell tools) | 83 | `20.75` / `25.55` | `23.15` | `37.00` / `29.70` | **`33.35`** | **`+44.1%`** |
| **Structured tool calls** (`read_file` + `run_command`) | 90 | `33.18` / `31.39` | `32.29` | `43.46` / `43.44` | **`43.45`** | **`+34.6%`** |
| **Rust code generation** (`RingBuffer`) | 192 | `45.93` / `44.10` | `45.02` | `40.66` / `48.98` | `44.82` | `-0.4%` |
| **Non-tool code edit** (Rust refactor) | 192 | `55.30` / `52.96` | **`54.13`** | `46.88` / `45.52` | `46.20` | `-14.7%` |
| **Technical prose** | 160 | `30.49` / `29.04` | **`29.77`** | `28.33` / `26.31` | `27.32` | `-8.2%` |

## Correctness & Scope Caveats

- **Greedy parity:** `rust_code`, `code_edit`, and `prose` produced identical output SHA-256 digests across all four arms (`A1`, `B1`, `B2`, `A2`). Both tool-calling workloads (`agent_loop` and `tool_call`) returned identical token counts (`83` and `90` respectively) across all four arms; their hashed JSON payloads included per-request random `tool_calls[].id` UUIDs (so even `A1` and `A2` differed on that field), and raw token-ID equality was not separately stripped of tool-call IDs in this run.
- **Workload trade-off:** `DFlash2-Agent` delivers a clear **`+34.6%` to `+44.1%`** speedup on coding-agent and structured tool-calling turns, while trailing slightly (`-8.2%` to `-14.7%`) on plain prose and non-tool code edits in this five-prompt sample.
- **Scope:** Single-turn, short-prompt CPU decode on Snapdragon X Plus (`--oxe-npu-prefill off`). Does not measure Apple Silicon Metal, long multi-turn context, or Hexagon prefill.
