# Wave 17 · Hexagon prefill submissions

## Snapdragon X Plus 8c and X Elite 12c

Use an attended Linux AArch64 host with FastRPC configured, the public ABI
headers in `FASTRPC_INC` and a matching Wave 16 skeleton on the DSP search
path. Run separately on each machine. Record the CPU, DSP version, skeleton
build and engine commit with the output.

```sh
git rev-parse HEAD
export OXN_ATTENDED=1
cargo test --locked -p oxn --features device wave16_live_differential -- --ignored --nocapture
for mode in off auto; do
  OXN_WAVE16_PASS=$mode cargo test --locked -p model --features npu-device \
    wave17_live_layers -- --ignored --nocapture --test-threads=1
done
```

The first test checks the device invocation counter and resident command
replay. The second compares standalone and engine submissions on the same
device for MiniCPM5 and Nanbeige. Require zero differing bits. Wave 17 live
timing remains unmeasured. The Wave 16 microbenchmark cannot establish an
end-to-end prefill speedup.

## Measured emulator calls per synthetic layer

The x86 host and AArch64 QEMU runs both matched all 57,344 values at
0 ULP. The 32-row tests count backend compute submissions after setup.
The reference issues each packed kernel separately. The off column retains
existing short batches. The last column counts values compared at 0 ULP.

| Fixture | Standalone | Off | Auto with capability | Values |
| --- | ---: | ---: | ---: | ---: |
| MiniCPM5 | 15 | 6 | 4 | 28,672 |
| Nanbeige | 10 | 3 | 3 | 18,432 |
| Qwen4 combined HC helpers | 6 | 3 | 2 | 10,240 |

MiniCPM5 and Nanbeige compare FP16 Q/K/V, O, interleaved gate/up with
SwiGLU and down partials. They use width 64, W8A8 K blocks of 64 and four
or three FFN chunks respectively. Attention and normalization inputs are
fixed. MiniCPM5 also compares three W4A8 outputs across two banks.
Qwen4 compares two HC mixes, KV/index, Q and shared-expert output by
unpacked float bits. Separate Qwen4 tests cover the async KV/index and Q
callbacks (2 → 1), one-shot Q consumption and two W4A8 banks (2 → 1).

```sh
for mode in off auto on; do
  OXN_WAVE16_PASS=$mode cargo test --locked -p oxn -p model -p qwen4exp \
    --features npu-prefill --lib wave17 -- --nocapture
done
```

Both auto and on require `CAP_BATCH` and `CAP_FULL_PASS`. A session reuses
one 16 KiB mapping for up to 256 commands. CPU dependencies, session
changes and staging-bank reuse bound each submission. The worker returns
one completion per bank and charges cycles once. Never replay a failed pass.
