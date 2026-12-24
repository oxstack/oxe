# V011-YEAR3-SHARED-VERIFY-ELASTIC-1M-MEGA-1

## Scope

The starting point is Year 2 at `f63c57fb`, which already contains main at `cc95167a`. Both server experiments default to off. Auto stays inactive until qualification on Apple M4 Pro, Apple M2, Snapdragon X Elite and Snapdragon X Plus. All timings below come from synthetic workloads. None qualifies a physical device or a release chart.

## Shared verification

Set `OXE_SHARED_VERIFY=on` with continuous batching enabled. The scheduler reserves one anchor per session, then distributes remaining lanes in rounds among eligible strict greedy chains. Request depth, remaining output, context and recurrent bank capacity bound each grant. The synthetic 16-row plan gives four sessions 5, 3, 2 and 6 rows. Draft misses can leave rows empty.

The CPU engine already accepts a packed list of asymmetric chains. This change feeds it a different allocation while keeping one target call per sweep. The native ragged driver uses the same allocator before its shared FFN and expert sweep. Private attention and recurrent updates, pending tokens, request cancellation flags, RNG, forest walks, commit counts and taint boundaries remain with their original owners. No sampled acceptance rule changes. Explicitly disabled speculation retains its existing behavior.

The projection test measures seven alternating paired trials. Every pass decodes Fq2 weights, applies a 256-channel integer projection to 128 outputs and evaluates two routed groups in addition to the dense projection. The serial path decodes weights independently per session. The packed path decodes each used projection once. All logit integers must agree. This isolates weight reuse and excludes prefill, proposal, rollback, attention and streaming.

The ARM64 QEMU server test queues four independent miniature model requests with speculative depth ceilings 4, 2, 1 and 5. The first run compares 24 greedy outputs per session against reset serial runs. The second cancels session three after its fifth output. The cancelled client must receive the cancellation error and all surviving token streams must still match. The batch must verify four sessions at once.

Five additional ARM64 QEMU invocations ran while builds were active. The synthetic projection speedups were 3.199×, 3.200×, 3.181×, 3.246× and 3.634×, with median 3.200×. The native reference run measured 1,231.1 serial and 4,700.7 packed rows/s. The 1.8× target holds for this synthetic projection benchmark.

| ARM64 QEMU server trial | Serial seconds | Packed seconds | Ratio |
| ---: | ---: | ---: | ---: |
| 1 | 4.792 | 4.633 | 1.034× |
| 2 | 4.537 | 2.713 | 1.673× |
| 3 | 4.504 | 4.626 | 0.974× |
| 4 | 4.166 | 3.252 | 1.281× |
| 5 | 4.536 | 4.635 | 0.979× |

The server median was 1.034×. Two trials regressed and none reached 1.8×. The initial development run measured 0.635×. Compilation load and emulation make these timings variable. The server comparison includes prefill and decode, with serial requests first. It does not measure the marginal improvement over the previous equal-share batch policy. Keep the experiment disabled pending controlled end-to-end tests.

## Memory admission

Set `OXE_ELASTIC_MEM=on` to request reclamation at admission boundaries. The worker uses available physical memory clamped by finite cgroup ancestors. Already resident weights and KV reduce that allowance. Reserve 512 MiB below 131,072 context positions and 5 GiB at or above that boundary. Swap contributes zero bytes to admission. The host service remains responsible for enforcing its swap limit.

Reclaim unpinned orphan radix blocks first. Compare private parked state and streamed FITQ SLRU storage by expected milliseconds saved per byte. Session reuse decays as the reciprocal of one plus age in cache ticks. Replay assumes 1,000 tokens/s. Slabs use 25% reuse and a 2 GiB/s cold-read estimate. These are initial policy assumptions. Each pass considers up to 256 unpinned sessions, at most 256 orphan evictions and 256 ranked victims. Active state and pinned sessions are excluded. The SLRU allocation is released as a unit by its exclusive owner. Subsequent misses use the existing direct reader. A later admission can rebuild complete banks within their launch limits after reserving request growth and an additional 256 MiB margin. The first access refills from disk.

Clean monolithic state uses the existing spill queue when disk sessions are configured. Tainted state is ineligible. Segmented sessions retain existing disk references where available. The worker rechecks physical headroom after reclaim because an asynchronous write can still own its buffer. Unsupported engines can only report their available state hints. The JSON `elastic_memory` object on `/metrics` and `/v1/status` is a per-worker admission snapshot. Prefix bytes are part of parked bytes. This is not an RSS or device allocator counter.

The deterministic pressure test runs 1,000 cases per capacity with half the capacity reserved for weights, 2 GiB of headroom, randomized active KV and 192 equal-sized candidates. The static baseline takes the most valuable entries within each equal partition. The flexible policy compares all classes together. The measured quantity is expected saved latency under the synthetic probabilities. Physical OOM behavior, SSD wear and cache-hit traces still need live testing.

| Simulated capacity | Cases | Budget overruns | Expected saved latency relative to static caps |
| ---: | ---: | ---: | ---: |
| 16 GiB | 1,000 | 0 | 2.143× |
| 32 GiB | 1,000 | 0 | 1.252× |
| 48 GiB | 1,000 | 0 | 1.018× |

The spill test parks clean and fast-tainted 128-token states, evicts each and checks the queue. Only the clean buffer survives. The slab test exercises trim, refusal at one byte short, exact recovery accounting and a cold refill of the previously cached ID.

## Exact QSA

An immutable plain prefix has one leaf envelope per 128 pooled keys. At 16 leaves or more each parent encloses up to eight leaves. A leaf spans 512 original positions. A parent spans up to 4,096. For each coordinate choose the endpoint maximizing its product with the query. Rounded multiplication and addition are monotone under the same operation order, as are the final positive scaling, ReLU and head sum. The existing finite query guard excludes overflow and invalid envelopes force descent. Every child coordinate belongs to its parent interval, so the same argument holds at both levels.

A group can be skipped only when every query has a threshold backed by exact witnesses and its upper bound is strictly lower. Equal bounds remain eligible for ascending-ID tie resolution. The release frontier keeps the conservative parent bounds for unseen leaves. Private suffixes are scored separately. The immutable prefix is rebuilt on rewrite. The progressive split-key path and mutable graph directory retain their original leaf policy.

The four-query test compares all 512 selected IDs and score bits per query with independent exhaustive scans. Window traffic charges the union of visited keys once plus the entire directory. Figures exclude initial construction, scratch, private suffixes and hardware cache effects.

| Context tokens | Fixture | Independent bytes | Window bytes |
| ---: | --- | ---: | ---: |
| 65,536 | All scores tied | 16,777,216 | 4,342,336 |
| 131,072 | Random signs and magnitudes | 33,554,432 | 8,684,672 |
| 262,144 | Randomized high-alignment region | 67,108,864 | 854,272 |

The tied and random workloads benefit from window reuse. The aligned workload also benefits from pruning. At 1,048,576 positions the plain directory adds 2,304 envelopes of 1,028 bytes per layer, or 22.59 MiB across ten layers in addition to the 640 MiB pooled keys. No end-to-end million-token prompt was run.

## Quantized KV

The portable Q4 and Q5 reference uses 18 or 22 bytes per 32 channels including a binary16 scale. An eight-query causal attention window expands each pair once. Each row sees the same ordered online softmax updates as a single query over its own visible prefix. The fixture compares all output bits and greedy channel winners at 4,096, 8,192, 16,384 and 32,768 history positions. A second test sequence feeds winners back as token embeddings, forces rejection of the third proposed token, truncates the speculative suffix and checks corrected tokens and final packed state against plain decode. This checks a synthetic attention head. Full-model DFlash-2 and persisted-cache interoperability remain unqualified. The reference format is separate from existing engine modes.

## FITQ residency planning

Routed matrices can use Fq2 or Fq2p5. Ten-bit symbols require sixteen-bit encoder storage. Both formats omit the fine stream. The existing decoder IDs and ordinary quality-gated conversion stay unchanged. Eligible attention and shared matrices start at Fq4 under RCO. Existing exact exclusions such as routers, embeddings and output heads still apply.

Small plans use the exact frontier. Low-bit plans above 1,024 tensors use a bounded priority queue of distortion reduction per incremental byte, with one outstanding promotion per tensor. The queue starts at the charged minimum and never spends more than the remaining byte allowance. It can leave unused capacity and has no optimality guarantee. Payload includes row scales and one shared sign vector per input width. It excludes manifest and filesystem overhead, runtime scratch and KV.

The feasibility fixture uses 16 × 2,048 matrices, two protected projections and a synthetic decreasing distortion curve. The larger run has 30,720 matrices to exercise the priority queue. A separate 16 × 256 expert goes through the actual encoder, writer and validated reader. Its Fq2 payload is 1,120 bytes including scales and signs, or 2.1875 bpw. Its measured SQNR was 10.1667 dB. Compression alone cannot establish useful model quality.

| Matrices | Limit in bpw | Achieved payload in bpw |
| ---: | ---: | ---: |
| 256 | 2.05 | 2.049072266 |
| 256 | 2.25 | 2.248291016 |
| 256 | 2.50 | 2.498291016 |
| 30,720 | 2.25 | 2.249985758 |
| 30,720 | 2.50 | 2.499985758 |

At exactly 95 billion parameters, 27.4 GiB permits about 2.478 bpw and 24.3 GiB permits about 2.197 bpw. At 35 billion parameters, 9.8 GiB permits about 2.405 bpw. These figures assume the entire allowance goes to tensor payload. A 2.25 bpw result by itself exceeds the smaller 95B target. A real checkpoint inventory, quality evaluation and measured peak memory are required before recommending those configurations.

## Reproduction

Run the following from the checkout with the native toolchain. For ARM64 execution use a configured cross linker and QEMU runner or an ARM64 host. Keep the server tests single threaded.

```sh
cargo test --locked -p fitq -p oxe-tq4 --lib
cargo test --locked -p qwen4exp --lib -- qsa_shared_scan page_release --nocapture
cargo test --locked -p server --features flash --lib -- shared_verify memory_governor known_environment_keys_are_unique --nocapture
cargo test --locked -p oxe-cli --bin oxe documented_runtime_environment_survives_scrubbing
cargo test --locked -p gguf --test env_documented
cargo fmt --all -- --check
cargo clippy -p fitq -p model -p qwen4exp -p oxe-tq4 -p oxe-cli -p server --features flash --all-targets -- -D warnings
python3 -I tools/ci/scan_tree.py
```

## Verification record

- Native FITQ passed 20 tests and the quantized KV crate passed seven. The focused shared-index and page-release run passed 18 with five ignored. The standalone SLRU suite passed three tests including suspend and recovery.
- GCC and Clang ARM64 QEMU each passed five focused FITQ tests including the archive round trip, budget convergence and bitwise SDOT versus I8MM projection equality across all five RCO codes. Both also passed the Q4 and Q5 causal-window and rejection test.
- A standalone ARM64 Rust test harness imported the production shared-scan module and the binary16 conversion function, then linked the production QSA assembly built separately by GCC and Clang. Both runs passed the three hierarchy, extreme-value and materialized-corner tests. The harness omitted the pager, leaving its pool-count accessor unused.
- The GCC ARM64 QEMU server run passed seven focused tests. It reached 16 physical rows, matched all four serial streams, preserved the survivors after cancellation and passed the existing primary-slot cancellation case.
- Formatting, all-target Clippy for the six requested packages with flash, additional server Clippy with the FITQ test kit, both GGUF environment documentation tests and the tracked-tree scan passed.
- The server environment key uniqueness test and CLI runtime environment scrubbing test passed.
- The additional ARM64 FITQ ragged chat test could not build because the matching production ggml archives and headers were unavailable. The miniature server run exercises the CPU packed path.
