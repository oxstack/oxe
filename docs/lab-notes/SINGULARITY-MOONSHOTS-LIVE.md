# Singularity II and III on Snapdragon X Plus

Silicon only. Lenovo IdeaCentre Mini 01Q8X10 (X1P42100), eight Oryon cores,
32 GiB, aarch64 Linux. The CPU measurements use a user scope with
`MemorySwapMax=0`. The installed service and its listener were left alone.
These development measurements exclude HTTP, queueing and prompt ingestion.
The server benchmark includes sampling. The engine comparisons exclude it.

## II. Shared COW attention

The server's existing scoped fork authorizes sharing. An in-memory image
identity follows each mapping through swaps. Resets, restores and state
writes shrink its valid range. A token hash alone cannot authorize reads.
Each worker stages its assigned prefix key tiles and transposed value rows
once in existing lane-zero scratch. All sequence tails remain private.
The live scan preserves the model's FP32 or FP16 QK accumulation, causal
softmax, padded PV length and gate. Fused attention, quantized KV and
unrelated images keep their existing dispatch.

The release harness uses MiniCPM5-15B-A2.5B-Q4_K_M.gguf, strict F16 KV,
FA off, prefill chunks of 64 and eight CPU workers. It forks after a
deterministic token prefix and verifies one different token per slot
at a fixed position. Each run has 15 alternating pairs after one warm pair.
The table pools all 45 pairs from three runs at 1024, including a noisy
first run, and uses 15 pairs at each other length. Times are medians. Aggregate tokens/s counts B verified tokens per call.
Every logit is checked by bits against both packed independent attention
and separate one-token steps. Hashes start at cbf29ce484222325 and XOR
each FP32 bit pattern in lane and vocabulary order before multiplying
by 100000001b3 (hexadecimal, wrapping u64).

| Prefix | B | Independent ms | Shared ms | Independent tok/s | Shared tok/s | Ratio | Logit hash (0 ULP) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 512 | 2 | 22.002 | 20.159 | 90.90 | 99.21 | 1.091× | `67a0e8a30812f245` |
| 512 | 4 | 32.248 | 28.813 | 124.04 | 138.82 | 1.119× | `b75481fbe9a652c5` |
| 512 | 8 | 51.396 | 45.810 | 155.65 | 174.64 | 1.122× | `9af31cd840f4d0f3` |
| 1024 | 2 | 24.238 | 21.282 | 82.52 | 93.98 | 1.139× | `56586779734c86a2` |
| 1024 | 4 | 36.513 | 31.453 | 109.55 | 127.18 | 1.161× | `a41c8ec1c3377382` |
| 1024 | 8 | 60.900 | 51.033 | 131.36 | 156.76 | 1.193× | `6913b750b0ae6142` |
| 2048 | 2 | 29.190 | 24.064 | 68.52 | 83.11 | 1.213× | `802372ff2388b9da` |
| 2048 | 4 | 45.567 | 35.781 | 87.78 | 111.79 | 1.274× | `3094394d222e1d14` |
| 2048 | 8 | 78.391 | 58.968 | 102.05 | 135.67 | 1.329× | `721f4f30a0c36624` |

Auto selects this model shape on X1P42100 with eight workers at B=2/4/8,
512–2048 shared tokens and at most 128 private tokens. The server keeps
its automatic limit of four slots. Set `OXE_BATCH_MAX_SEQS=8` for eight.
`OXE_COHORT_KV=1` extends testing to other eligible dense shapes including
nonadjacent siblings, ragged verification and unrelated slots in one batch.
`OXE_COHORT_KV=0` disables it. The scan counts logical source reads.
No hardware DRAM traffic reduction was measured.

### Continuous batching in oxe-server

The optimized Cargo test profile ran the real in-process batch driver
against the same 15B weights, F16 KV and eight workers. A scoped session
forked a 1024-token prefix for each batch (29360128 bytes copied).
The test tokenizer accepts pretokenized requests. Each slot generated
33 tokens at temperature 0.8 with seed 123 plus slot index and speculative
depth zero. The rate counts the 32 decode steps after the first token
per slot, divided by the maximum reported slot decode time including
sampling. One run per mode, disabled first, then auto. These rates are
sensitive to host load. Hashes cover all emitted token IDs, in slot order.

| B | Disabled ms | Auto ms | Disabled tok/s | Auto tok/s | Ratio | Matching token hash |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 976.769 | 831.812 | 65.52 | 76.94 | 1.174× | `e88a217e8e43c22e` |
| 4 | 1596.832 | 1291.560 | 80.16 | 99.10 | 1.236× | `930fc797b7db6536` |
| 8 | 2700.907 | 2120.293 | 94.78 | 120.74 | 1.274× | `706e74a61bbb6cca` |

## III. Exact Q8_K deltas

The Q4_K 8x8 projection compares each child's codes with lane zero within
the same layer, matrix, expert and row range. More than one changed code
in any 256-element block rejects the whole tile before output writes.
A checkpoint holds eight signed integer dots for one group of 32 codes.
Each child applies its own scale and bias in the existing GEMV order.
No checkpoint survives the call.

Eight concurrent workers each ran 100 alternating pairs of 16 packed
GEMVs, K=2048, 256 rows per worker, synthetic weights, one changed code
per 256 and power-of-two scale changes. The table reports the median
worker's total wall time per implementation. All output bits matched.

| Lanes | Wide SMMLA ms | Delta ms | Speed ratio | Output hash |
| ---: | ---: | ---: | ---: | --- |
| 2 | 24.299 | 45.156 | 0.538× | `ae7cf5624ed81f91` |
| 4 | 35.169 | 64.451 | 0.546× | `95f9ab388a5c6911` |
| 8 | 65.418 | 102.836 | 0.636× | `896f011e759e01f0` |

The same 15B model also ran four-lane tree verification with parents
`[-1,0,0,0]` after one independent step beyond each prefix. Times include
the test-only hit counter. Repeated token 3 stresses reuse. Tokens
3, 7, 13, 29 test dense fallback. Counts are successful projection calls
across workers in one verify. All lane logits matched at 0 ULP.

| Prefix | Input | Hits | Baseline ms | Delta enabled ms | Logit hash |
| ---: | --- | ---: | ---: | ---: | --- |
| 512 | repeated | 213 | 23.709 | 23.713 | `114a5d943c721b6f` |
| 512 | distinct | 0 | 28.811 | 28.790 | `465186c9db58773d` |
| 1024 | repeated | 224 | 25.433 | 25.451 | `b38d4fca3b4ef4ac` |
| 1024 | distinct | 0 | 30.264 | 30.247 | `8f9f03e409c77fb8` |
| 2048 | repeated | 237 | 28.756 | 29.090 | `42244954c6430c1e` |
| 2048 | distinct | 0 | 34.010 | 34.003 | `89d167bd78ca34ed` |

No winning sparse shape qualified for default dispatch. Use
`OXE_EXACT_DELTA=1` to exercise it explicitly.

## Wave 16 on Hexagon v73

Built [e144659](https://github.com/oxstack/oxe/commit/e144659bb530c63dbcffb23f9f85f913eb2e341e)
in a detached worktree with BYO SDK 6.7.0.0 and tools 21.0.04. The v73
ELF check passed. Clang warned about an unused library search path.
The temporary skeleton SHA-256 was
`a103e7f772444caf50b7a0447696e9f7fa3001b9d77f7edefc5dc67f49bbd0aa`.
The device differential passed with the build directory first in the DSP
library path. The test compared device outputs against separate operations.

* 256 dependent projections took 16.197 ms in separate invokes and
  0.817 ms in one invoke (19.82× host time ratio, 757 µs DSP, 846656
  cycles, 12288 bytes peak kernel VTCM).
* Five-command full-size replay used one invoke. Two runs took 8.476 and
  8.475 ms host time, 8405 and 8406 µs DSP time, 8144896 bytes peak
  kernel VTCM.
* Dense pair, T=1024, K=2048, FF=8192, five-sample median 6260 µs DSP
  and 6321.1 µs RPC (16.466 and 16.307 TOPS).
* Routed stage, T=1024, K=2048, FF=512, five-sample median 897 µs DSP
  and 957.0 µs RPC (7.182 and 6.732 TOPS).

The rates cover resident device work with fixed routing. The command
stream runs on the separate Wave 16 branch.

## Reproduction

Use the same physical host, an idle CPU and a locally cached weight repack.
Run the model harness once at 512 and 2048 and three times at 1024. The
server harness accepts token IDs directly and uses the test tokenizer.
No network listener is required.

```sh
export MOON_MODEL=/mnt/data/models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
for prefix in 512 1024 2048; do
  MOON_PREFIX=$prefix systemd-run --user --scope -p MemorySwapMax=0 \
    cargo test --release --locked --lib -p model cohort_live -- --ignored --nocapture
done
systemd-run --user --scope -p MemorySwapMax=0 \
  cargo test --release --locked --lib -p kernels-sys packed_live -- --ignored --nocapture
for mode in 0 auto; do
  OXE_KV_TYPE=f16 OXE_BATCH_MAX_SEQS=8 OXE_COW_PREFIX_POOL_MB=0 OXE_COHORT_KV=$mode \
    systemd-run --user --scope -p MemorySwapMax=0 \
    cargo test --locked --lib -p server batch_live_cow_decode -- --ignored --nocapture
done
```

For the separate Wave 16 worktree, point `HEXAGON_SDK_ROOT` at the local
SDK and use a fresh build directory. Leave the installed skeleton in place.

```sh
out=$(mktemp -d)
bash npu/oxn/dsp/build.sh --out "$out"
export FASTRPC_INC=/usr/include/fastrpc FASTRPC_LIB=/usr/lib/libcdsprpc.so
export ADSP_LIBRARY_PATH="$out;/usr/share/qcom/hexagon/v73"
export DSP_LIBRARY_PATH="$ADSP_LIBRARY_PATH"
OXN_ATTENDED=1 cargo test --locked -p oxn --features device wave16_live_differential -- --ignored --nocapture
```
