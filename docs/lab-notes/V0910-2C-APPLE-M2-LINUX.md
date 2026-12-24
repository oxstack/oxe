# V0910-2C on Apple M2 Linux

These are development measurements on a 16 GiB ARM64 system. [Per-request results](V0910-2C-APPLE-M2-LINUX.csv) include the slower passes. The release speed gates remain open.

## Method

- A used the approved #703 head `757110baa7e69dfe91342731d2861a2e681b8981`. B used the implementation on the #703 merge `e9b553ec`, before rebasing onto `a94a7c32` and making the tested MiniCPM5 reads opt-in with `OXE_MINI_WARM_DENSE=1`. Both were locked release builds with incremental compilation disabled.
- Each process ran under `systemd-run --user --scope -p MemorySwapMax=0`. Both the scope limit and peak were zero. The host had no swap. CPU pools used four decode workers and eight prefill workers. Each model and mode had its own fresh server with 16,384 context and echo disabled. Startup measures process launch to the first successful health poll at 200 ms resolution. Major faults are differences in the process counter around each HTTP request, excluding startup. Linux file cache was left intact between runs.
- N used Nanbeige4.3-3B Q6_K and DFlash2 Q4_K_M at depth seven. M used MiniCPM5-15B Q4_K_M with automatic SAM-15 under pressure. Plain controls disabled speculation per request. The tested CPU modes used greedy decoding. Compare each response's returned token IDs position by position and its complete text against plain on the same model and fixture.
- The [archived inputs](V091-APPLE-M2-LINUX-FINAL.json) go to `/completion` with temperature zero and EOS ignored. The `all` suite runs the 4,096-ID prompt with two outputs, then prose, code and the two Python edit requests with 32 outputs each. The `short` suite starts directly with the two edits. Cold has zero prompt reuse and warm immediately repeats the prompt with all 123 (N) or 122 (M) input tokens cached. Rates are server prompt tok/s for prefill and server decode tok/s elsewhere.
- Standard N and short M runs follow A, B, B, A per mode. Each forward pass uses strict, fast, turbo and each reverse pass uses turbo, fast, strict. The extra `long` N series extends the same edit to 128 outputs. It brackets both candidate mode sweeps with baseline strict. The 32-output case has only 30 proposals, so it cannot exercise a second wider burst.
- `python` is a separate 112-output quality check. Append a blank line, `# Rewritten Python code`, a newline, and the original function through the line for index 2 with `total` replaced by `result`, including the final newline. Compare the continuations with the candidate plain control. Generated code was never executed.

## Copy verification

Nanbeige stores both loops in different KV layers. Skipping the second loop would leave missing keys and values. A shortlist could also miss a different target winner at the edit boundary. Both loops and the complete head run for every active row. The packed path combines projection work across two causal attention groups. A mismatch stops the copy at the first changed ID.

An early experiment using prefill arithmetic agreed with plain on only 71 of 128 warm output positions at both widths. It was discarded. Native verification with eight workers matched all 128 IDs but measured 33.78 and 34.16 tok/s at 48 and 64 rows. Four workers were retained. A MiniCPM5 experiment reading an arbitrary file prefix within the memory allowance measured 6.93 and 5.22 tok/s on fresh strict cold edits. The final reader limits touches to dense tensors and excludes the input embedding.

## ABBA results

Cells show arithmetic mean tok/s from the two baseline runs followed by the two candidate runs. The 128-output rows for fast and turbo show the candidate alone. The baseline ran strict only in that series.

| Model and workload | Strict | Fast | Turbo |
|---|---:|---:|---:|
| Nanbeige 4K prefill | 48.65 → 48.46 | 47.68 → 48.67 | 48.88 → 48.09 |
| Nanbeige prose | 10.72 → 8.22 | 9.97 → 10.81 | 10.81 → 10.82 |
| Nanbeige code | 19.48 → 17.54 | 19.52 → 19.54 | 19.18 → 19.53 |
| Nanbeige cold edit | 9.98 → 8.88 | 10.23 → 9.56 | 9.05 → 8.85 |
| Nanbeige warm edit | 38.75 → 38.82 | 38.76 → 38.71 | 29.68 → 36.62 |
| Nanbeige 128-output cold edit | 14.67 → 14.99 | 13.24 | 14.88 |
| Nanbeige 128-output warm edit | 35.50 → 30.12 | 37.71 | 37.12 |
| MiniCPM5 fresh cold edit | 13.69 → 11.09 | 11.31 → 11.00 | 15.72 → 15.76 |
| MiniCPM5 warm edit | 65.62 → 65.46 | 76.88 → 80.14 | 86.39 → 85.20 |

The two Nanbeige candidate strict warm runs with 128 outputs scored 24.63 and 35.61 tok/s. The two #703 strict controls scored 35.66 and 35.34. Fast and turbo both exceeded those controls. Fast finished ahead of turbo. Neither met the requested 45–65 tok/s range. On the shorter fixture, both candidate strict runs reached 38.79–38.85 tok/s and the wider path did not run. Some workloads slowed, particularly the second strict prose and code runs. Two samples per mode cannot establish the cause.

MiniCPM5 fresh strict cold runs measured 12.49 and 9.70 tok/s with 724 and 18,242 major faults. Warm strict measured 68.72 and 62.20 tok/s. The lower readings missed both minimums. Keep synchronous reads off by default. The measurements do not support a general speedup or an extrapolation to other hardware.

## Edit fidelity

Every candidate mode matched every corresponding plain ID and response text. This includes 780 Nanbeige IDs in the standard suite, 1,536 in the long series and 384 MiniCPM5 IDs in the fresh-process series across strict, fast and turbo. The archived 32-output Nanbeige prompt produces explanatory prose before the requested edit. The raw `python` continuation also produced prose in all modes. Neither establishes that the generated code works.

The separate `chat` check wraps the original edit prompt in a user message, closes the thinking block and starts the Python fence. Tokenize the following concatenation with special-token parsing enabled and no additional tokens. Replace `{prompt}` with the archived cold prompt including its trailing newline.

~~~~
<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n```python\n
~~~~

With EOS enabled and a limit of 150 outputs, the 139-token prompt produced 106 IDs. Cold and warm, all three modes exactly matched plain, including all eight weighted additions, the renamed accumulator, return and closing fence. The extracted code matched the expected text with only the requested rename and parsed as Python. This single warm run measured 31.76 strict, 28.67 fast and 35.63 turbo tok/s. The wider bursts accepted 47/47 and 63/63 respectively.
