# Qwen4 native MTP and SAM on Snapdragon X Elite

> This early comparison predates widened SAM and the switch to built-in MTP by default. [See the v0.8.0 release measurements](V080-BENCH-X-ELITE.md).

All 15 strict comparisons matched the local Plain AR response SHA-256, finish reason and token usage. Both Plain AR runs gave the same five hashes. One pass per configuration gives a snapshot of throughput. Small differences can be run-to-run noise.

| Strict measurement | Plain AR | Native 2 | Native 3 | DFlash2 |
| --- | ---: | ---: | ---: | ---: |
| 5,548-token prefill, tok/s | 211.13 | 229.57 | 216.05 | 206.23 |
| After prefill6k decode, tok/s | 29.23 | 30.32 | 35.75 | 35.06 |
| Prose decode, tok/s | 28.91 | 36.86 | 44.56 | 38.01 |
| Code decode, tok/s | 30.88 | 45.80 | 45.87 | 47.85 |
| Cold edit decode, tok/s | 29.38 | 89.91 | 80.78 | 56.63 |
| Warm edit decode, tok/s | 30.82 | 99.60 | 96.88 | 123.41 |
| Process peak RSS, GiB | 22.32 | 23.39 | 23.36 | 23.45 |
| Cgroup peak, GiB | 22.59 | 23.81 | 23.69 | 23.83 |

Native depth 3 led on prose and native depth 2 on cold edits. DFlash2 led on code and warm edits. The edit prompt had 985 tokens, all cached on the warm repeat. Peak RSS covers the server lifetime across all tiers. Cgroup usage includes charged file cache. Each server recorded zero peak swap.

The first depth-2 trial hit the 23 GiB cgroup limit and the kernel terminated it during the long prompt. We discarded that trial, raised the limit to 26 GiB and measured depth 2, depth 3, DFlash2 and Plain AR in that order. All four completed after prewarming 40 layers at 256 experts per layer. The initial 23 GiB Plain AR hashes are preserved as a replay check.

### Sampled prose smoke

| Run | Decode tok/s | Accepted / drafted | Output SHA-256 |
| --- | ---: | ---: | --- |
| Plain AR | 26.29 | — | `0945e044af0007527df13a7e476892f37c32b13c08a8d323b24e35e9138f2892` |
| Native 2 | 46.93 | 27 / 45 | `0945e044af0007527df13a7e476892f37c32b13c08a8d323b24e35e9138f2892` |
| Native 3 | 38.23 | 28 / 51 | `0945e044af0007527df13a7e476892f37c32b13c08a8d323b24e35e9138f2892` |

## Reproduction

The [JSON receipt](V080-QWEN4-NATIVE-MTP-SAM-X-ELITE.json) identifies the build, both original UD-Q4_K_S shards, the R4 sidecar, the BF16 DFlash2 file, the benchmark driver and the input by SHA-256. The context limit was 16,384 tokens. The largest prompt had 5,548 tokens.

Use Linux aarch64 on Snapdragon X Elite X1E-80-100 with 12 Oryon cores, 32 GiB RAM and 2 GiB CMA. This comparison uses CPU prefill and decode. The host had swap enabled. Each temporary user service ran with `MemorySwapMax=0`, `MemoryMax=26G`, `SendSIGKILL=no` and `TimeoutStopSec=infinity`. Leave unrelated services and the system page cache alone.

```sh
git switch --detach 69bd4464583792f512d1988d8087552367904101
cargo build --release --features flash -p server
git show v0.5.18:crates/server/src/workspace_sam.rs > wave5.rs
```

Set `MODEL` to the first target shard and `DRAFT` to the BF16 companion. Use the common arguments and environment in the JSON with a separate empty XDG cache directory for each run. Append one row of arguments per process.

| Run | Arguments |
| --- | --- |
| Plain AR | `--spec-type none` |
| Native 2 | `--spec-type mtp --draft 2` |
| Native 3 | `--spec-type mtp --draft 3` |
| DFlash2 | `--spec-type draft-dflash2 --draft-model "$DRAFT" --draft 7` |

Wait for health and the R4 prewarm completion log. Run `python3 tools/lab/macos/tiers.py qwen wave5.rs RUN.json` with a new output file each time. Run strict first, followed by fast and turbo in the same process. Only the warm edit requests prompt reuse. Compare strict UTF-8 response hashes against the corresponding local plain row after checking request hashes. The driver's built-in report compares with historical Apple output and can exit nonzero after writing all 15 rows. Retain all rows, excluding response text.

For the sampling smoke after the tier pass, reuse the strict prose body with temperature 0.6, seed 42 and 48 output tokens. Send a nonstreaming chat request with session `strict-smoke`. Sampled output equality is not a distribution test. Stop each temporary server with SIGTERM and wait for exit before starting the next configuration.

## Implementation and scope

Native mode updates a live suffix automaton alongside committed prompt lookup tokens. The live match needs five tokens and four available successors. A scoped workspace match needs six tokens. The copy and n-gram paths share the verify cost planner and a seven-token lookup ceiling. The neural depth is separate. Both neural and copied proposals are verified against target rows. Sampling uses the same point proposal and residual branch walk as DFlash2. Set `OXE_DSPARK_SAM=0` to disable SAM. Automatic companion discovery remains the default.

On Apple Silicon, freezing partially warmed R4 pools could make the resident chain reject a cold layer and fall back to the ordinary graph. Warm layers could still use grouped Metal in that graph. Thus prewarm timing could change prompt arithmetic under one cache identity. The fix finishes resident loading under the inference pause before eligible Metal dispatch. It drives bounded I/O when the worker is parked or disabled and invalidates readiness on idle eviction. Metal cache identity advances to v9. The Linux prewarm regression exercises publication and eviction. The reported M4 Pro mismatches still need a cold-start Metal replay.
