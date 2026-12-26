# W1.4 Continuous Qwen4 HTTP batching

Preview on Snapdragon X Elite, Linux AArch64. Compare [the implementation](https://github.com/oxstack/oxe/commit/6a3348039955e0533ac5d0498cc298927505d848) with `4bf3f7c1`. One worker leases its existing Hexagon device for one joining prefill pass between packed CPU decode rounds. Each chat owns its KV, recurrent state and prefill cancellation flag. Admission checks physical and cgroup headroom including pending expert fills and prompt scratch.

## Method

Use a release `flash-npu-device` build and Qwen4-35B-A3B UD-Q4_K_S with context 512, microbatch 2048, device prefill required, prewarm enabled, eight decode and eight prompt threads. Disable speculation, prompt caching, parked sessions and idle reprefill. The [HTTP harness](../../tools/lab/snapdragon/continuous_http.py) uses greedy `:strict` SSE on isolated loopback ports. Clients independently prefill either a shared Rust code prefix with different review instructions (70–71 tokens) or unrelated prompts (30–36 tokens).

Set `OXE_BATCH_MAX_SEQS=8` and leave `OXE_QWEN4_MULTI_BATCH` unset. Both builds admitted 240/256 experts per layer (16.93 GiB). The base used a 17,476 MiB expert ceiling and the branch used 17,384 MiB to match actual admission. Run `--solo` six times per build, discard the first pair and take the median of five. Use `--references FILE` on the base to record all 16 solo sequences, then `--check FILE` on the branch. The harness checks completed token IDs and peak packed width. Each concurrent cell is one run.

## 64 output tokens per client

Wall throughput includes queueing, prefill and the last response. Decode throughput counts SSE token increments from the last first-token arrival through the first client's last token frame. TTFT and completion times are in seconds.

| Prompts | B | Wall tok/s | Decode tok/s | TTFT range | Completion per client |
|---|---:|---:|---:|---:|---|
| Shared | 1 | 19.29 | 29.22 | 0.86 | 3.32 |
| Shared | 2 | 20.94 | 28.34 | 0.88–1.70 | 6.11, 6.11 |
| Shared | 4 | 24.97 | 37.28 | 0.72–3.69 | 10.21, 10.16, 10.25, 10.16 |
| Shared | 8 | 37.93 | 78.23 | 0.74–7.29 | 13.04, 13.34, 13.27, 13.45, 13.18, 13.03, 13.40, 13.50 |
| Unrelated | 1 | 25.98 | 30.54 | 0.41 | 2.46 |
| Unrelated | 2 | 30.97 | 35.16 | 0.36–0.58 | 4.13, 4.13 |
| Unrelated | 4 | 37.24 | 46.09 | 0.21–1.52 | 6.88, 6.79, 6.84, 6.79 |
| Unrelated | 8 | 36.29 | 55.54 | 0.41–5.55 | 14.01, 13.81, 13.73, 14.06, 14.11, 13.88, 13.95, 13.73 |

B=8 gained 1.97× shared and 1.40× unrelated end to end, 2.68× and 1.82× during concurrent decode. The 2× target was missed at B=4 and for unrelated prompts. Serial prefill is visible in the TTFT spread.

## 64-token solo comparison

Base B=1 medians were 20.15/21.07 wall and 28.12/28.14 decode tok/s (shared/unrelated). Combined throughput over all ten timed requests rose from 20.59 to 21.20 tok/s. Shared wall throughput fell 4.2% and unrelated rose 23.3%. A separate 256/256 run with width controls unset (nine warmed pairs) measured 22.25/26.32 wall on base and 22.53/21.63 on the branch. These runs do not establish zero B=1 regression.

## 192 output tokens per client

Repeat with a 17,384 MiB expert ceiling on both builds (240/256 admitted), two solo warmup pairs per build and one measured run using `--tokens 192`. Record solo references on the base and run the full matrix on the branch. The first 64 IDs agreed with the shorter references for all 16 prompts.

| Prompts | B | Wall tok/s | Decode tok/s | TTFT range | Completion per client |
|---|---:|---:|---:|---:|---|
| Shared | 1 | 27.06 | 30.29 | 0.79 | 7.09 |
| Shared | 2 | 31.33 | 35.82 | 0.81–1.61 | 12.25, 12.26 |
| Shared | 4 | 37.22 | 44.23 | 0.80–3.28 | 20.50, 20.64, 20.34, 20.33 |
| Shared | 8 | 50.63 | 67.66 | 1.27–8.11 | 29.92, 30.16, 30.09, 30.28, 30.22, 30.34, 29.91, 30.01 |
| Unrelated | 1 | 28.58 | 30.22 | 0.40 | 6.72 |
| Unrelated | 2 | 34.34 | 35.79 | 0.19–0.54 | 11.18, 11.18 |
| Unrelated | 4 | 40.40 | 43.16 | 0.18–1.44 | 18.96, 18.91, 18.91, 19.01 |
| Unrelated | 8 | 55.97 | 64.61 | 0.48–4.15 | 27.34, 27.12, 27.28, 27.39, 27.03, 27.44, 27.20, 27.03 |

Base solo wall rates were 25.10 and 24.11 tok/s. At B=8 the branch scaled by 1.87× shared and 1.96× unrelated on the wall clock relative to its own B=1, and by 2.23× and 2.14× during decode. All 9,630 completed token IDs matched, including the disconnect and uneven-length cases.

## Checks and cleanup

- At 64 tokens all 3,230 token IDs in 56 completed responses matched the saved solo sequences. In the separate 240/256 timing repetitions, one of five unrelated base responses had a different digest. All five on the branch and all nine fully resident pairs on both builds were stable.
- A device test compared both full 248,320-logit rows bitwise for 16 steps. It exposed drift on step two from the vector sigmoid in packed GDN. Matching the fused solo reduction and scalar sigmoid fixed the drift.
- Disconnect one client after three SSE frames at each width. Include a five-token peer at B=4 and B=8 and test uneven lengths separately at B=2. At 64 tokens, surviving wall rates at B=2/4/8 were 12.43/22.01/31.75 tok/s shared and 24.38/30.78/38.47 unrelated. At B=8 the short clients finished in 7.42 and 2.61 s while the last peers finished in 12.25 and 10.11 s. A bounded-channel test covers a stalled reader and slot reuse during a live request.
- Peak RSS reached 20,431,868 and 20,450,344 KiB under a 27 GiB cgroup limit (64 and 192 tokens). Process and cgroup swap stayed at 0 B with swap disabled. DMA buffer descriptors held at 35 after warmup. SIGTERM during four streams exited 0 in 362 and 218 ms and released CDSP. No CMA loss observed on the branch. System free CMA went from 2,026,560 to 2,026,560 KiB and from 2,004,032 to 2,022,464 KiB.
- With width controls unset, a separate device audit packed four clients and logged 7,106 device GEMMs. With `OXE_QWEN4_MULTI_BATCH=0` and width eight the scheduler stayed fair at 250 ms. Apple M4 Pro and Snapdragon X Plus throughput were not measured.
