# Dual-silicon decode on Snapdragon X Plus

**Keep strict decode on Oryon.** The fastest split of the Nanbeige head saved
0.88 ms per 16 rows before merging results, but changed 7 of 512 first maxima.
A full target verify also slowed down on Hexagon. No new inference hook, KV
policy or relaxed acceptance rule ships with this experiment.

Measured on the X Plus mini PC, X1P42100, eight Oryon cores, Linux aarch64, v73 CDSP,
8 MiB VTCM, 2026-12-13. Engine base `b1bcf565ef6f9ddfe8c5490a26bdd2073ce783f7`.
The BYO-SDK 6.7.0.0 build of this tree produced skeleton SHA-256
`6ca8b23d92ad60147daeb5f7e0a57494544fcecc8623f1fcdb1a2e97cd5e2d04`.
All live measurements below ran under a user scope with MemorySwapMax=0.
The desktop remained live and had existing swap use. No service changes.

## Target verification

The tree already has experimental pure-dense HMX verify. The lab enables it
only on its own engine after CPU prefill. It replays the first 8 or 16 tokens
of a CPU greedy continuation of prompt IDs 1 through 32, starting at the same
position each time, restoring the snapshot without accepting speculative KV.
Times include the restore. Seven timed runs follow four warmups. The device
placed 110 dense and 22 fused linears, used 25/32 slots on one session and
reserved 2720 MiB. The verify counter rose by 1,936 at each width over all
11 runs, including warmups. This counter counts logical operations and can
increase by two on a fused call. There were no reported device errors.

| Nanbeige4.3-3B Q6_K | CPU ms | HMX path ms | greedy matches | logit cosine |
|---|---:|---:|---:|---:|
| M=8 | 92.44860 | 380.38923 | 8/8 | 0.999690744 |
| M=16 | 135.30985 | 412.77480 | 16/16 | 0.999744554 |

Both logits comparisons failed exact equality. Matching these greedy winners
does not establish distributional equivalence for sampling.

## Resident projections

Median FastRPC ECHO **61.88 µs** for 1,001 checked sequences after four
warmups in the projection process. The other launches measured 58.49–60.62 µs.
Each input uses a deterministic uniform sequence in [-1, 1) with seed 42.
Both processors see the same active rows and original model weights.
The CPU uses the repository's eight-thread tiled GEMM and activation
quantizer. Native Q6_K uses the repacked weights directly. W8A8 requantizes
dequantized rows with K block 1024, no FWHT, single pass. Placement is outside
timing. HMX pads to 32 rows. Full times include activation packing and reading
active results into f32. RPC times start with a prepared activation and stop
before output conversion. Heads use multiple blobs up to 96 MiB, batched to
respect the 65,536-output command limit. The 152,064 case takes the first
rows of the 166,144-row head.

All triples are **M=8 / 16 / 32**, in µs. Medians use 51 timed gate calls
or 15 head calls after four warmups. The last column compares flattened f32
outputs at M=16.

| Matrix K × outputs | DSP format | CPU | RPC | Full HMX | Cosine |
|---|---|---:|---:|---:|---:|
| Nanbeige gate 3072 × 10752 | Q6K | 399.95 / 601.25 / 1086.72 | 1821.35 / 1823.65 / 1824.53 | 1897.19 / 1962.81 / 2072.66 | 0.99999212 |
| Nanbeige gate 3072 × 10752 | W8A8 | 363.91 / 601.25 / 1085.47 | 1059.17 / 1059.38 / 1060.16 | 1132.29 / 1197.24 / 1329.53 | 0.99994734 |
| MiniCPM5 head 2048 × 130560 | Q6K | 3310.52 / 5164.38 / 9449.06 | 14005.31 / 14052.97 / 13933.85 | 14841.04 / 15841.35 / 19190.94 | 0.99999157 |
| MiniCPM5 head 2048 × 130560 | W8A8 | 3340.57 / 5115.62 / 8973.33 | 7621.56 / 7610.78 / 7616.15 | 9198.12 / 10812.24 / 14060.31 | 0.99993387 |
| Nanbeige head 3072 × 166144 | W8A8 | 5555.00 / 8007.81 / 54104.01 | 15506.35 / 15527.92 / 15520.00 | 16845.10 / 18714.37 / 22706.56 | 0.99995601 |
| Nanbeige slice 3072 × 152064 | W8A8 | 5045.78 / 7293.33 / 13661.25 | 14199.84 / 14133.33 / 14182.76 | 15238.59 / 16606.46 / 20893.85 | 0.99995616 |

The 54,104.01 µs M=32 CPU median was unstable. Repeating the complete suite
gave 5,585.73 / 8,025.26 / 14,891.25 µs CPU and 16,835.83 / 18,899.74 /
22,702.55 µs full HMX on that head. The apparent M=32 win did not reproduce.
Even at M=8 each weight must still cross the memory interface. Subtracting
the entire ECHO time would leave the M=16 gate slower than CPU.

## Full FFN in one round trip

Native gate and up strips alternate in 32-output groups. One OXN_OP_BATCH
runs the fused SwiGLU projection and the dependent down projection, keeping
the intermediate on the device. W4A8 uses one OXN_OP_MOE_FFN with a single
expert. Its 4096-channel FF limit excludes both dense shapes. Each CPU
baseline runs the corresponding gate, up, SwiGLU and down with the original
GGUF quantizations. Medians use 101 shared or 31 dense calls after four warmups.

| Block and K × FF | Formats | CPU µs, M=8 / 16 / 32 | Full HMX µs, M=8 / 16 / 32 | M=16 cosine |
|---|---|---:|---:|---:|
| MiniCPM5 L1 shared 2048 × 512 | Q4_K + Q6_K | 60.78 / 95.37 / 166.04 | 452.40 / 464.69 / 488.80 | 0.99976829 |
| MiniCPM5 L1 shared 2048 × 512 | W4A8 | 60.78 / 95.37 / 166.04 | 140.89 / 153.70 / 178.02 | 0.96578545 |
| MiniCPM5 L0 2048 × 8192 | Q4_K + Q6_K | 773.75 / 1192.50 / 2039.48 | 2778.44 / 2788.65 / 2813.44 | 0.99993148 |
| Nanbeige L0 3072 × 10752 | Q6_K | 1177.86 / 1972.29 / 3578.59 | 5237.81 / 5257.50 / 5291.56 | 0.99987773 |

## Parallel work and memory contention

A persistent thread pinned to CPU 7 issues synchronous FastRPC while the
caller runs the CPU team. With eight workers the RPC thread shares a core.
With seven it has a dedicated core. Wall time includes signaling and joining
the two results. Each column is an independent median of 51 samples after
four warmups. Efficiency is (serial CPU + DSP wall minus parallel wall)
divided by the shorter isolated duration. Negative values mean a slowdown.
An overlap of host time intervals alone can include scheduling stalls.

The routed case executes MiniCPM5 block 1 experts 0–15 for all 16 rows, a
fixed high-reuse routing pattern without router or reduction. The attention
case runs an independent batch with 32 query heads, two KV heads, 128 cached
positions and f32 dot products, softmax and transposed V. Same-layer attention
must precede its own shared expert. These are separate concurrency probes.

| CPU work + shared expert | CPU team | CPU pair µs | Serial µs | Parallel µs | Efficiency |
|---|---:|---:|---:|---:|---:|
| Routed + native | 8 | 1673.39 | 2044.48 | 2038.59 | 1.27% |
| Routed + native | 7 | 2064.12 | 2283.54 | 1906.35 | 80.66% |
| Routed + W4A8 | 8 | 1676.88 | 1734.48 | 1731.25 | 2.10% |
| Routed + W4A8 | 7 | 1924.17 | 1978.12 | 1889.22 | 57.59% |
| Attention + native | 8 | 295.94 | 665.16 | 670.31 | −2.57% |
| Attention + native | 7 | 341.72 | 700.16 | 475.62 | 97.09% |
| Attention + W4A8 | 8 | 297.87 | 356.61 | 358.59 | −1.29% |
| Attention + W4A8 | 7 | 345.37 | 389.48 | 257.76 | 85.41% |

The last microbenchmark saves wall time but W4A8 changed two of 16 shared
output maxima. The routed path still lost to eight CPU workers.

### Split vocabulary at M=16

The DSP scores the first N Nanbeige rows in W8A8, with the remaining Q8_0
rows on CPU. Both return f32 outputs in separate arrays. Joining logits
and selecting winners happen after timing. CPU-only whole-head medians were
8,079.58 µs on eight cores and 9,049.53 µs on seven.

| N | CPU team | CPU alone → busy µs | DSP alone → busy µs | Serial µs | Parallel µs | Efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 32768 | 7 | 7317.03 → 7736.82 | 3544.32 → 3959.79 | 10854.53 | 7786.25 | 86.57% |
| 49152 | 7 | 6310.47 → 7118.64 | 5341.67 → 5898.65 | 11596.56 | 7201.09 | 82.29% |
| 32768 | 8 | 9178.70 → 9955.26 | 3540.26 → 3937.34 | 10147.92 | 9970.31 | 5.02% |
| 49152 | 8 | 5568.28 → 10204.53 | 5332.45 → 5843.75 | 11110.62 | 10217.97 | 16.74% |

With a dedicated RPC core and 49,152 rows, simultaneous streaming raised CPU
time 12.8% and device-path time 10.4%. This measures contention indirectly.
Scheduling, cache effects and clocks also contribute. No LPDDR PMU counters
were collected. The 10.9% projection saving against eight cores is an upper
bound before merge costs. On real CPU verify hidden states, substituting only
the DSP rows gave cosine 0.999674723 and matched 16/16 winners. An independent
check over 32 batches of 16 deterministic inputs found **7/512 disagreements**
with the untouched CPU head on both team sizes. Rechecking only the predicted
winner cannot rule out a missed winner elsewhere.

## End-to-end generation

One fresh local server per arm, eight CPU workers, context 2048, temperature
zero, seed 7, depth seven for drafting. The Fibonacci prompt in
`crates/oxn/lab/generate.py` used 22 Nanbeige or 19 MiniCPM5 tokens, zero
cached tokens and 96 generated tokens. Wall rates include HTTP and prefill,
excluding startup and model placement. The resident and verify arms both
allocated two CDSP sessions. Only the last Nanbeige arm sets
`OXE_NPU_VERIFY=1`. This existing experimental override applies even though
the HTTP mode field says strict. The server's prefill counter excludes verify.
The direct test above provides the separate verify counter.

| Model and path | Accepted / drafted | Decode tok/s | Wall tok/s |
|---|---:|---:|---:|
| Nanbeige CPU plain | — | 15.41 | 14.82 |
| Nanbeige CPU DFlash2 | 70 / 232 | 28.31 | 26.35 |
| Nanbeige DFlash2, resident NPU, CPU verify | 70 / 208 | 30.42 | 28.10 |
| Nanbeige DFlash2, HMX verify enabled | 64 / 145 | 24.41 | 22.81 |
| MiniCPM5 CPU plain | — | 55.58 | 51.83 |
| MiniCPM5 CPU DSpark | 74 / 99 | 91.60 | 81.89 |

Every returned token ID matched the respective plain run. SHA-256 of Python
`json.dumps(tokens)` was
`7ce394ae99833f1aabb0fa33f3602ad805069554703efe4ef7a66a14a7b1dc76`
for Nanbeige and
`c217ff2e1ede2933a8f5400c0acd32425aa5bf37f30d60608fc4683fdbced0f0`
for MiniCPM5. Draft counts varied as the tree adapted. These single-request
rates describe this workload only. MiniCPM5's CPU verify-bench also matched
the greedy replay at M=8 and 16, taking 40.519 and 61.993 ms per call
respectively over four runs.

## Reproduce on a configured v73 host

The standalone lab manifest keeps the engine and CPU kernels out of oxn's
dependency graph. Use local model files and your own SDK. Run these commands
from the repository root with the device available and no competing benchmarks.
Adjust system library and model paths for the host.

```bash
set -e
export FASTRPC_INC=/usr/include/fastrpc
export FASTRPC_LIB=/usr/lib/libcdsprpc.so
export OXN_ATTENDED=1
dsp=$(mktemp -d)
bash npu/oxn/dsp/build.sh --sdk "$HOME/.local/opt/qualcomm/Hexagon_SDK/6.7.0.0" --out "$dsp"
export DSP_LIBRARY_PATH="$dsp;/usr/lib/dsp"

lab=crates/oxn/lab
cargo build --locked --release --manifest-path "$lab/Cargo.toml" --target-dir target/dual
cargo test --locked --release --manifest-path "$lab/Cargo.toml" --target-dir target/dual
cargo build --locked --release -p server --bin oxe-server --features npu-device
cargo build --locked --release -p oxe-cli --bin oxe --features npu-device

mini_dir=/mnt/data/models/MiniCPM5-15B-A2.5B-GGUF
nan_dir=/mnt/data/models/Nanbeige4.3-3B-GGUF
mini="$mini_dir/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
nan="$nan_dir/Nanbeige4.3-3B-Q6_K.gguf"
scope=(systemd-run --user --scope -p MemorySwapMax=0)
for mode in verify ffn ffn7 split7 split proj; do
    "${scope[@]}" target/dual/release/dual "$mini" "$nan" "$mode"
done
"${scope[@]}" python3 -I "$lab/generate.py" "$nan" \
    "$nan_dir/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf" dflash2
"${scope[@]}" python3 -I "$lab/generate.py" "$mini" \
    "$mini_dir/MiniCPM5-15B-A2.5B-DSpark.gguf" dspark
"${scope[@]}" target/release/oxe verify-bench --model "$mini" --cpu-list 0-7 \
    --prompt-ids "$(seq -s, 1 32)" --batched-prompt --lanes 1,8,16 --runs 4
```

The explicit MiniCPM5 IDs matter. The CLI's random prompt produced ID 131359
outside this model's vocabulary on the first CPU-only attempt. The server
harness waits for a normal exit after SIGTERM. The lab closes its devices
by dropping their owning contexts or explicitly closing the ECHO session.
No service process or SDK artifacts are involved in the commit.

The DSP sources are unchanged. On the fresh skeleton, disassembly with
`hexagon-llvm-objdump -d --mcpu=hexagonv73 --mattr=+hvxv73,+hvx-length128b,+hmx`
showed zero HVX register or memory instructions in the batch, GEMM, W8A8,
MoE and W4A8 dispatch drivers. The dense and MoE kernels showed zero direct
vector stack accesses matching `vmem*(r29…)` or `vmem*(r30…)`. This check
does not prove absence of indirect spills. Other existing functions in the
skeleton have direct vector stack accesses, including attention epilogues,
`execute` and `oxn_native_q4_tile_hvx`. No new DSP code was emitted by the lab.
