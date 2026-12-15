# Wave 5B on Snapdragon X Elite

**Keep strict batch verification on CPU.** Whole-tile transfers cut the cost of a 128 × 2048 host packing and unpacking trial by about 75%. The complete verifier still has to execute each layer. This experiment did not demonstrate a 2× improvement in generated tokens per second.

## Where the time went

[Wave 4B](V071-SNAPDRAGON-RESIDENT-HMX-WY-GDN.md) measured 1.415 s in the GDN node of a 16.41 s Qwen4 prefill. Even removing it entirely would leave 15 s. The stronger starting point was the gap between narrow and wide HMX verification. Worker zero used to visit each token independently, scattering alternate halfwords across activation tiles and revisiting output tiles for each token.

With `OXE_NPU_VERIFY_TILES=1`, the host gathers 32 separate lane slices, converts adjacent pairs into interleaved FP16 lines with NEON, and checks range during conversion. It reads complete output tiles with the existing checked converter in ascending split-K order. No extra activation arena, device slot, DSP build or RPC is required. The tail still uses individual row transfers. Nonfinite results fail before committing the projection. QKV failures identify the matrix and row count.

The [host microbenchmark](https://github.com/oxstack/oxe/blob/0c14aa749cc09c674efda622273677176b3d3dae/crates/oxn/src/linear.rs) measured 326.4 µs for the row path and 81.0 µs for tiles (4.03×). It alternates order over 40 timed pairs after warmup and reports the upper median. The output is synthetic, with one K chunk in column-major layout. This measures CPU memory access and conversion alone.

## Verification on silicon

Linux aarch64, 12 Oryon cores, X1E80100, 32 GiB, Hexagon v73, installed Open-LLVM skeleton. The [measurements](V071-SNAPDRAGON-2X-MOONSHOT.json) include binary and skeleton hashes, full B=32 hashes, both widths, calls, process peak RSS and scope swap. Each row below shows one paired observation using [the same binary](https://github.com/oxstack/oxe/commit/e5055fe91a5ef8d887f2d603fa65c6bd31c78f81). Runs overlapping compilation were excluded.

Rates count **evaluated rows/s** at width four over eight teacher-forced steps per stream. They include verification and commit, exclude proposing, prefill and HTTP, and give no credit for accepted output. The CPU column uses the run with tiles enabled. Only the relaxed diagnostic uses HMX. The test allows quarter tiles to compare widths. Production packed HMX still requires at least 32 rows and an entirely relaxed batch.

| Model | B | Strict CPU | HMX rows | HMX tiles | HMX tiles and CPU QKV |
|---|---:|---:|---:|---:|---:|
| Nanbeige4.3-3B Q6_K | 8 | 142.95 | 62.31 | 86.27 | 95.38 |
| Nanbeige4.3-3B Q6_K | 16 | 128.85 | 121.35 | 103.70 | 91.54 |
| Nanbeige4.3-3B Q6_K | 32 | 123.89 | 171.23 | 204.55 | 193.48 |
| MiniCPM5-15B-A2.5B Q4_K_M | 8 | 233.96 | 239.97 | 241.62 | — |
| MiniCPM5-15B-A2.5B Q4_K_M | 16 | 279.28 | 291.23 | 263.91 | — |
| MiniCPM5-15B-A2.5B Q4_K_M | 32 | 283.16 | 317.37 | 297.77 | — |

At B=32 the Nanbeige tile path gained 19.5% over the row path. At B=16 it lost 14.5%. MiniCPM5 lost 6.2% at B=32. Ratios between individual trials are sensitive to scheduling and clocks. Neither switch qualifies for promotion. Every scope recorded zero peak swap. The host had swap enabled. The largest process RSS was 10.59 GiB for MiniCPM5 and 6.21 GiB for Nanbeige, including proof buffers and mapped model pages. The hybrid RSS comes from a separate repeat using per-process wait4 accounting because the initial measurement included an earlier child process.

## Quality and isolation

The diagnostic compares the first distribution for each of 32 single-token inputs, IDs 1000 through 1031. KL is in nats, with the FP32 reference as the first distribution. The reference streams dequantized weights from the same GGUF, with FP32 arithmetic and KV. It does not recover the original unquantized checkpoint.

| Model | CPU mean / max | HMX mean / max | CPU QKV hybrid mean / max |
|---|---:|---:|---:|
| Nanbeige4.3-3B Q6_K | 0.093977 / 2.961301 | 0.000974 / 0.004249 | 0.005898 / 0.130912 |
| MiniCPM5-15B-A2.5B Q4_K_M | 0.017850 / 0.055499 | 0.015453 / 0.047418 | — |

At B=32 the row and tile variants produced identical SHA-256 hashes over all 256 HMX winners and logit rows for each model. Width one matched width four on the same backend. Only 22 of 32 Nanbeige streams and 11 of 32 MiniCPM5 streams agreed with all eight CPU winners. Lower KL against FP32 does not guarantee the same greedy output.

For Nanbeige the CPU-to-HMX KL of 1.50662 came from the stream starting at token 1024, at both widths. Moving only QKV to CPU left a large discrepancy. The optional `OXE_BATCH_CPU_QKV=1` bypasses the affected HMX projections in relaxed Nanbeige batches. It changes arithmetic and leaves other resident linears on HMX. The intermittent nonfinite failure from Wave 4B did not recur in the completed paired runs. Its cause remains unconfirmed.

The strict test returns the resident engine to strict mode, allocates fresh independent slot KV and corrupts different drafts across slots. It commits between one and four tokens, reverses the rejection pattern, then verifies three more tokens past the rewinds. All 256 retained logit rows per model must match serial SHA-256 digests. The emitted IDs must equal serial greedy output and the HMX verifier call count must stay constant. This checks the packed verifier with controlled proposals. It does not exercise a learned drafter or sampled generation.

The server tests covered synthetic MiniCPM5 cold batch parity, SSE, mixed walks and budgets. The emulated accelerator test checked that CPU and NPU prefill have distinct state IDs and that accelerator teardown retains the original ID. The changes affect only verification and preserve the strict prefill identity. Separate tests covered fast-to-strict KV isolation, partial tiles, rejected nonfinite values and split-K accumulation. The resident user service remained active, with zero swap and HTTP 200 on port 8090 after device testing. See the [Linux and macOS CI run](https://github.com/oxstack/oxe/actions/runs/49492154912) for the code revision.

## Reproduction

Build with open FastRPC headers and the installed v73 Open-LLVM runtime. Set `MOON_MODEL` to the target GGUF, `FASTRPC_INC` to the open headers and configure the installed DSP search path. Run in an attended, isolated scope with 24 GiB memory limit and zero swap. Use a fresh process per switch combination.

```sh
cargo test --locked --release -p oxn --lib verify_transfer_cost -- --ignored --nocapture
OXN_ATTENDED=1 OXE_NPU_VERIFY_TILES=1 cargo test --locked --release -p model \
  --features npu-device,f32-reference --lib wide_device_parity -- --ignored --nocapture
```

Use `OXE_NPU_VERIFY_TILES=0` for the row control. The JSON keys use m for MiniCPM5 and n for Nanbeige, with 0 for control, 1 for tiles and h for tiles with CPU QKV. No prefill or HTTP throughput claims or release chart updates follow from this test.
