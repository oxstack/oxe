# Qwen4 verify residency and cold vault

Base `393d43e`. The [Yoga CPU run](https://github.com/oxstack/oxe/blob/869bb68385bf6b527f289584a72c386fbd77d1d2/docs/lab-notes/HYPERDRIVE-QWEN4-6K-X-ELITE.md) counted 499 queued replacement reads (944,930,816 bytes) at 226 slots/layer. These requests include compulsory misses. The count alone cannot establish how many were re-reads or how many bytes reached NVMe.

## Where the RAM went

* In `server/src/main.rs`, the Flash admission tiers and `--flash-desktop-floor-gib` apply to `engine == "flash"`. Qwen4 calls `Qwen4Experts::open_inner` with 160 MiB scratch (224 MiB with MTP) plus context state above 768 MiB. The model loader releases cold mmap pages. Sidecar reads prefer O_DIRECT with buffered fallback. Linux already counts reclaimable file pages in MemAvailable, so adding the file cache again would overcommit.
* With at least 2 GiB SwapFree, the planner credits the least of half free swap, one third of other anonymous RAM and 2 GiB. This estimates reclaim from other processes. The engine has no swap allowance. The OS floor is 2 GiB here, otherwise 2.25 GiB at 16 GiB or more available and 2.75 GiB below that. Effective availability is capped at MemTotal minus RSS and the floor. The subsequent reserve subtracts the floor again on this cap-bound path, plus scratch/KV and optional trace space. We retained both guards. Low-rank and W4A8 banks have separate deductions.
* Native quota is the integer budget divided by the sum of 40 page-rounded record strides, capped at 256. The native rpcmem tier replaces CPU slots. The CPU arena rounds up to 2 MiB. The [recorded Elite configuration](V0519-X-ELITE-SHOWCASE.json) shows 18.28 GiB available, 16.79 GiB cache, 238 slots, 0.85 GiB rpcmem and 15.95 GiB CPU (rounded independently). At that stride, 18 more slots per layer cost about 1.27 GiB. At 231 the gap is about 1.76 GiB. A quota remainder is less than one slot per layer. Neither arena padding nor the remainder can bridge that gap.
* Prewarm restores hints and fills Main. At 232 slots that means 208 Main and 24 Window. Only 256 mapped READY records qualify for the barrier-free `all_warm` path. An M=16 verify has at most 128 unique top-8 assignments. Historically the lookup stamped them in visit order. An early miss could displace a later hit. Low-survival lanes already bypass Main when Window has space.

## Change

FETCH and single-wave BATCH protect the complete verify union before choosing a victim at 200–255 slots. Even 25 rows fit at this threshold. First touches prefer LFU Window victims. All pinned Window slots still force a fallback to eligible Main slots. No routing, acceptance, numerical kernel, HMX partition or KV policy is changed.

`OXE_QWEN4_COLD_VAULT=auto` stores complete evicted READY CPU slots as independent 32 KiB LZ4 blocks with two-byte lengths. It stops on the first non-shrinking block per layer. `on` attempts full records, `off` retains verify protection alone. The immutable directory is append-only until full. Hits decode directly into an exclusively owned cache victim before publishing READY. Existing stamp and PENDING rules protect workers. Partial decode falls back to a full read. Speculative prediction skips archived experts. Releasing CPU pages drops the vault. There is no separate worker scratch allocation or background compressor.

The vault takes the smaller of the existing expert allowance and remaining cgroup v2 headroom after reserves, subtracts native cache bytes and 2 MiB for arena rounding, and divides the remainder by 40. A 32 KiB allowance per layer covers the directory, 8 KiB hash table and allocator slack. At least 64 KiB of payload space is required. Data capacity is reserved once and touched a block at a time. W4A8, low-rank, capture and benchmark-limited plans do not allocate a vault. This bounds the increment at load time. The existing native minimum quota and changing desktop pressure still preclude a system-wide OOM guarantee.

## Real weight samples

First eight experts per tensor from [Unsloth revision 3260a77](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad). Read byte ranges from shard 1 using tensor offsets from its GGUF directory. The table uses AArch64 sidecar layouts under QEMU. Apply `pf_lut4_transcode_rows` for IQ4_XS and `kernels_sys::repack` for K quants. Split each sample at 32 KiB, sum `lz4_flex::block::compress(chunk).len() + 2` and compare each decoded chunk with the input. All comparisons passed.

| Configuration and tensor | File offsets in bytes | Input bytes | Encoded bytes |
|---|---|---:|---:|
| UD-Q4_K_S layer 0, gate + up IQ4_XS, down Q5_K | 359859296, 502465632, 12305237088 | 14,942,208 | 15,002,158 |
| UD-Q4_K_S layer 10, gate Q4_K | 2641560672 | 4,718,592 | 4,737,600 |
| UD-Q6_K layer 0, down Q6_K | 16835085408 | 6,881,280 | 6,909,023 |

**LZ4 expanded these samples by about 0.4%.** The samples were selected by ID, without a routing trace. They do not establish compressibility for every layer or codec. They give no evidence that a compressed cold tail can deliver 256/256 on either 32 GiB device. Do not lower the desktop floor to force it.

## Replay

Run `cargo test --locked -p qwen4exp --lib vault -- --nocapture`. One layer starts with 232 of 256 experts resident in ID order. For each of 64 batches, sample 128 distinct IDs without replacement using exponential keys with Zipf(1) rates, seed 7, then split into 16 top-8 rows. Compare every byte and all 1,024 synthetic SwiGLU mixture outputs by FP32 bits. Count queued demand requests over the last 48 batches after 16 warmup batches. No predictor, asynchronous timing or device traffic is modeled.

| Policy | Reads | Bytes | Extra storage per layer beyond 43.5 MiB native slots |
|---|---:|---:|---|
| Base admission | 421 | 82,771,968 | none |
| Protect union and stream first touches | 343 | 67,436,544 | stamp and optional vault pointer only |
| Same with compressible vault | 0 | 0 | 136 KiB budget including 32 KiB allowance |

The 18.5% reduction in the middle row requires no compression. The last row uses a deliberately compressible 192 KiB fixture with 64 bytes of synthetic weights and zero padding. It demonstrates the hit path after warming. It cannot predict Yoga read counts. A separate Arm test repeats valid eight-row Q4_K groups, restores a missing expert and compares all 262,144 M=16 expert output floats to the resident path bit for bit.

## Validation scope

The host was x86_64 Linux. Native `cargo test --locked -p qwen4exp` aborts in the existing Arm FFI stubs, reproduced on the base. A targeted native run covering IO, io_uring, mid-verify, residency and the vault passed 33 tests with one ignored. Arm GNU 15.2 and QEMU 11.1.3 ran the AArch64 tests. User-mode emulation lacks io_uring, so the IO cases ran under a full Arm Linux guest. Across these runners all 29 active `qwen4_experts` tests passed, including the real Q4_K kernel comparison and the half-resident sidecar logits test. One capture test was ignored.

No X Plus or Elite device was available for a live run. Before any release claim, replay the same strict summary on both devices with the same memory scope, prompt, prewarm, seed and output limit. Separate compulsory reads from repeated expert IDs, log actual slots and vault hit bytes, compare output tokens and logits, and measure wall time, peak RSS, cgroup headroom and idle CPU. Keep the pre-existing `all_warm` diagnostic restricted to full uncompressed residency.

The full cross-target `cargo test --locked -p qwen4exp` attempt did **not** pass. The graph, NVMe pager and QSA groups exceeded the runner's 300-second limit. Eight streaming cases ran out of guest filesystem space and passed in smaller groups with a larger tmpfs. The four-worker idle CPU check passed on the native host and in an initial guest run, but recorded 6.36 ms and 5.16 ms against a 5 ms limit in two emulated runs. Both integration test binaries passed separately with two long tests ignored. These results leave a native Snapdragon suite run outstanding.
