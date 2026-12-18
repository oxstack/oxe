# Yoga live check for PR #315

18 December 2026 · [main at 58aa4fd6](https://github.com/oxstack/oxe/commit/58aa4fd6f8f57309541a3590b28bdcb2055e2409) includes #315 (eba9cfad) and #300 (3871ad10). [Raw measurements](V091-YOGA-PR315-LIVE.json)

Lenovo Yoga Slim 7x, Snapdragon X Elite X1E-80-100, 12 cores, 32 GiB, Linux aarch64. Locked release builds used the default `oxe-server` release profile with `flash,flash-npu-device` and a CLI built at opt-level 2 with 16 codegen units, LTO and debug info off. Strict Nanbeige4.3-3B-Q6_K, CPU 0–7, context 2048, speculation and echo off. Each live unit used MemoryMax 23 GiB and MemorySwapMax 0.

## A · Fair scheduling

Streamed native `/completion` at temperature 0 with EOS ignored and prompt caching disabled. A normal 192-token stream started first. The 64-token request followed 200 ms later. TTFT measures client wall time to first nonempty SSE content. One pair per condition, normal first. Times in ms.

| Second request | TTFT | Total |
| --- | ---: | ---: |
| Normal | 461.916 | 9,014.477 |
| Interactive | 226.523 | 5,878.063 |

PASS for this pair. TTFT fell 51% and total latency fell 35%. The normal background yielded 15 then 32 times. The 250 ms setting caps interactive turns at 64 ms under contention, subject to safe boundaries. This is not a TTFT bound. Both prompts matched exactly across priorities, including all committed IDs and streamed text. The JSON hashes text as UTF-8 and IDs as compact JSON arrays using SHA-256.

After an eight-token warmup, three solo 64-token requests per setting yielded zero times. Median total was 3,962 ms with slicing disabled and 3,936 ms enabled. No median overhead observed. One enabled run took 5,384 ms, so these samples cannot establish zero overhead. All short outputs also matched the solo controls. Peak cgroup swap was 0 B for A and B.

## B · Shared audio lease

Found S2-Pro revision 1de9996 with two safetensors shards, tokenizer and codec. No Whisper or Kokoro weights surfaced in the local search. Used `oxe serve` with two chat slots and the same server binary. Between two 16-token chat requests, POST to `/v1/audio/speech` synthesized “Hello world!” with voice fish and `OXE_FISH_Q4=1`.

PASS with headroom. Before audio, 16.56 GiB was available. The supervisor reserved the full LLM budget plus 8 GiB for speech and 1 GiB of margin. The 71,374-byte RIFF response took 15.06 s. During synthesis `/props` showed fish active, nan ready and no hibernated models. PID 1337840 and process start time matched before, during and after. Logs showed one child listener and zero hibernations. The cache epoch matched across both chats.

The second chat streamed first content at 441 ms and finished in 1,318 ms. Peak RSS (VmHWM) was 3.89 GiB for the child and 2.77 GiB for the supervisor. Cgroup memory peaked at 11.44 GiB including file cache, with 0 B peak swap.

An earlier run during linking (`fallback`, CPUs 0–11) did **reload**. Available RAM near admission was about 13.5 GiB. The child stopped during speech and PID changed from 1331981 to 1336312. Installed RAM alone does not guarantee admission. The earlier scheduling samples (`busy_*`) also overlapped compilation. Both preliminary checks used the CLI's release profile for the server and are excluded from the table.

## C · Agent setup

PASS. `oxe setup --help` and dry-run, apply, check and uninstall for Claude Code, Codex, Cursor, OpenCode and Continue all exited 0 (21 commands). A clean environment set HOME to `/tmp/oxe-setup-smoke` and PATH to the new build and system binaries. No real agent settings were used.
