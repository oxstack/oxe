# W3.1 · Native FITQ 2.0 preview

## Snapdragon X Plus

The base build at `4bf3f7c1` replayed 96 tokens on a parked session hit. The preview loaded the recurrent state, pooled keys, packed KV and MTP history in **46.5 ms**. The resumed continuation matched a cache-disabled run. All 26 generated token IDs across four requests matched between base MTP, preview MTP and preview plain decode.

| Strict run | Ready (s) | First prefill (tok/s) | Decode (tok/s) | Resume (ms) | Warm prompt (ms) | Replay prompt (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base MTP | 208.09 | 36.03 | 4.17 | 9712.1 | 10058.0 | 2585.7 |
| Preview MTP | 59.56 | 35.15 | 4.67 | 46.5 | 489.8 | 2880.7 |
| Preview plain | 65.54 | 38.15 | 2.49 | 47.2 | 449.4 | 3692.1 |
| Base MTP repeat | 55.13 | 31.87 | 5.61 | 9539.8 | 9896.2 | 2564.3 |

Each row is one fresh release server with full checkpoint validation, an isolated loopback port and a private cache. The base repeat ran last. Filesystem cache and storage latency varied. An earlier preview sample before the scheduling fix measured 15.10 tok/s for prefill and 48.2 ms to resume. These samples do not establish a startup or throughput improvement.

- Qwen4 35B A3B FITQ2 3 bpw, 2048 context, 4 GiB streamed expert cache, 768 MiB session allowance, two checkpoints, Hexagon prefill and CPU readout. Both builds used the same release settings, with LTO off and eight codegen units.
- Greedy strict completion of a 96-token code prefix with 12 output tokens. The MTP runs used depth two and accepted 8 of 8 proposals on that request. A separate three-token request with two outputs parked the first session. A one-token edit after the shared prefix and a cache-disabled replay each generated six tokens.
- Resume measures the RAM hit. Warm prompt time includes parking the intervening session and computing the final token. The preview MTP run parked 107 tokens in 192 MiB in 62 ms. Its MTP run issued 80 fused commands across the workload, down from 160.
- Each server exited cleanly with a 14,500 MiB memory limit and **0 B** peak process-group swap. Peak memory was 10.3, 14.1, 8.6 and 6.4 GiB in table order. CMA stayed at 490,336 available pages with unchanged allocation and release counters, zero new failures and zero leaked pages.

## Additional checks

- A 64-token prompt followed by three generated tokens and one edit exposed a strict mismatch even with reuse capped at 64. The same mismatch reproduced on a strict-only extension. A single 68-row device submission can group experts differently from 64 rows followed by four. Qwen4 now keeps full 2,048-row submissions, rounds eligible final device work down to a multiple of 32 with a minimum of 64, and records the boundary in state. Incompatible extensions start cold. After the fix, both fast-to-strict and turbo-to-strict reused 64 rows and matched all five cache-disabled continuation IDs each.
- A generated Q4_K output tensor with 32,896 rows and 2,048 columns crossed the old conversion limit. The rotated FQ3.5 overlay test passed in 29.34 s with the quality gate deliberately lowered to exercise packing. Separate tests compare tiled and single-block bytes and verify the FQ6 inverse numerically.
- Live Hexagon passed raw and scaled parity for all seven codes and the FQ6 scale-order check. Both Adreno Vulkan rotated-head tests passed, including the split projection.
- The workspace passed 3,495 tests with 236 ignored. Formatting, Clippy with warnings denied, the environment documentation check and the SDK scan passed. The device-enabled server passed all 12 FITQ tests.
- Arcade passed all 94 tests, formatting, check and Clippy. Its local model card uses CLI admission before registration and groups aliases under one FITQ 2.0 badge.

## Scope

The converter streams aligned row tiles and scatters packed data in input-major order. Use `pack-fitq2 MODEL --output-rotation --out DIR` for signed 128-row rotations. The readout applies the inverse after row scaling. Native state keys separate model, companion, prefill arithmetic, readout and KV layout. Prompt routing stays strict in every mode.

Native DFlash2 takes a signed FITQ2 companion with a matching target configuration digest, target layer taps, grouped convolutions and selector tables. MiniCPM5 accepts an optional exact `mtp.proj.weight` over the preceding hidden row and pending embedding. Missing heads require plain decode or a matching companion. MiniCPM5 uses resident FP32 KV, Nano uses TQ4, and Qwen4 uses its mixed 4-bit cache. On Apple Silicon the admitted path uses resident weights without a Hexagon device.

Only the Qwen4 checkpoint was available for full-model qualification. MiniCPM5, Nano and external DFlash2 use small signed fixtures. Apple Silicon execution and Metal numerical quality remain unmeasured here.
