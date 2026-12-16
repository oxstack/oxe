# v0.8.0 Engineering Blueprint · Track 4

## Apple M2 Linux · Full-resident Honeykrisp Vulkan DFlash2/SAM and register-fragment cooperative GEMM

**Decision.** Start with the packed Nanbeige4.3-3B Q6_K graph already in [main at 8f3a8b6](https://github.com/oxstack/oxe/tree/8f3a8b62027a07cf38b3f7e1625b935b73117cbd). Make greedy verification reproduce every bit of plain resident decode before optimizing it. Keep the private example as the integration boundary through PR 4. The release goals are **20+ committed tok/s** and **200+ whole-prompt tok/s** on 16 GiB M2 Linux. Neither has been demonstrated together on this backend.

All local line numbers below refer to that base. Paths under `gpu/`, `model/` and `metal/` are relative to `crates/`. Proposed interfaces are explicitly introduced in their PR. Leave the CPU default, server routing, macOS, Snapdragon and sampled speculation unchanged.

## Evidence and attribution

| Measurement | Workload and cache | Prefill / decode (tok/s) |
|---|---|---:|
| [v0.7.2 candidate CPU server](https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md#L9-L29), strict DFlash2 Q4_K_M, three servers | Summary 2,414 new / 64 out, prose 54 new / 128 out, warm edit 1,066 reused / 192 out | 52.58 / 8.57, 38.61 / 12.52, fully reused / 32.12 |
| [llama.cpp Vulkan](https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md#L49-L53), one probe | Prose 54 / 128, context 16,384, microbatch 128, all 45 layers, 2,816 MiB KV | 63.46 / 9.48 |
| [Paired full-forward experiment](https://github.com/oxstack/oxe/blob/33511fcffa9341e0fbccea7355b040adaeef5be0/docs/lab-notes/V072-M2-LINUX-HONEYKRISP-VULKAN.md#L89-L102), three runs | IDs 1024…1279, fresh logical prefix, 16 steps, CPU then packed resident | CPU 51.76 / 7.02, Vulkan **104.89 / 9.10** |

The paired prefill ratio is **2.03×**. The **1.65×** quotient against llama.cpp compares different prompts and timing boundaries. Repeat identical token streams, cache state and timing before publishing a speedup. The [raw Vulkan receipt](https://github.com/oxstack/oxe/blob/33511fcffa9341e0fbccea7355b040adaeef5be0/docs/lab-notes/V072-M2-LINUX-HONEYKRISP-VULKAN.json) records 4,900,491,140 GPU buffer bytes for packed resident. Paired peak RSS was 5.70 GiB. These overlap on unified memory.

**Why residency matters.** The [hybrid controls](https://github.com/oxstack/oxe/blob/33511fcffa9341e0fbccea7355b040adaeef5be0/docs/lab-notes/V072-M2-LINUX-HONEYKRISP-VULKAN.md#L19-L59) left attention and later FFNs on CPU. Six FFNs × four 64-row chunks meant 24 submissions with host dependencies. Going to six submissions still left CPU work. Even deleting measured queue time yielded only 56.43 tok/s at fixed remaining cost. Resident keeps embedding, all 44 layers, KV and head on device (`gpu/src/resident.rs:790–871,1178–1244,1405–1499`), shares unpacked strips across rows, pairs gate/up and reads only the final head row for ordinary prefill. The 212-byte layout preserves Q6_K codes/scales versus the 256-byte vector layout (`:508–527,710–724,2021–2053`). The experiment measures the whole path. It does not isolate packing, compiler lowering or barrier latency.

## PR 1 · Reproduce the packed target and capture device capabilities

**Diff.** `git diff --name-only 8f3a8b6...33511fc` contains only `docs/lab-notes/V072-M2-LINUX-HONEYKRISP-VULKAN.{md,json}`. Import zero runtime files. Link those receipts in place. The GPU difference from experiment base `bdd6a0a` is main's DMA-BUF probe/export refactor (`gpu/src/resident.rs:76–98,1632–1642`). Preserve it. No temporary ABCD shader survives. There is no `crates/hyperdrive/` here. `model/src/hyperdrive.rs:1–22` queues mixed dot tiles for CPU workers. Keep that queue out of this full-forward path.

Edit `gpu/src/resident.rs:99–242,1063–1079` to retain a typed device report and per-pipeline dispatch counts. Edit `model/examples/resident.rs:248–310,378–424` to emit a sanitized receipt including actual selected kernels, submits, fence time, profile timings and both hashes. Reuse `Resident::packed` at `gpu/src/resident.rs:893–898`. Keep `profile_next` runs separate from throughput. No new environment switches.

### Capability contract

The measured stack was G14G B0, Vulkan 1.4.363, Mesa 26.3.0-devel Borealis derived from Honeykrisp, git 2ca4e495d9. See the [local FP16 probe](APPLE-SILICON-MLX-ASM-VULKAN-BLUEPRINT.md#L56). The table is derived from the pinned driver's [G14 ISA mapping](https://github.com/aurora-silicon/mesa/blob/2ca4e495d9e7eb69d737031c84392c815158af97/src/asahi/lib/agx_chip.h#L15-L16), [feature gates](https://github.com/aurora-silicon/mesa/blob/2ca4e495d9e7eb69d737031c84392c815158af97/src/asahi/vulkan/hk_physical_device.c#L2420-L2440) and [KHR property enumeration](https://github.com/aurora-silicon/mesa/blob/2ca4e495d9e7eb69d737031c84392c815158af97/src/asahi/vulkan/hk_physical_device.c#L2914-L3056). It describes advertised combinations, not measured throughput or a guarantee for every 26.3+ build.

All listed positive entries use subgroup scope, M=N=K=8, saturation false, C and result identical. Each alternative expands to a separate tuple.

| A × B | C = result | Track 4 use |
|---|---|---|
| FP32 × FP32 | FP32 | Existing resident JIT |
| FP16 × FP16 | FP32 or FP16 | Trial only FP32 accumulation |
| BF16 × BF16 | FP32 or BF16 | BF16 feature gated, defer |
| Each ordered pair from FP8 E4M3 and E5M2 | FP32 | FP8 feature gated, defer |
| FP8 E4M3 × E4M3 | E4M3 | Defer |
| Signed, unsigned or mixed INT8 | None on M2 | Driver's integer tuples require the AGX3C 16³ path and kernel compute-matrix feature |

Replace the single FP32 predicate with exact [property tuple](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeMatrixPropertiesKHR.html) matching via ash's `get_physical_device_cooperative_matrix_properties`. Require compute stage, subgroup 32, arithmetic, cooperativeMatrix and Vulkan memory model. Query **and enable** shaderFloat16 for FP16 arithmetic and storageBuffer16BitAccess if using typed 16-bit SSBOs. Check shuffle capabilities before emitting shuffles. Scalar shaderInt8 and byte storage cannot qualify integer matrix operations. Log every tuple including saturation, heap/budget, max storage range and shared memory (32 KiB here). Missing FP16 falls back to FP32. Missing required baseline capabilities skips the experiment with a reason.

**M2-only baseline commands** (use local model variables, keep raw diagnostics outside git).

```sh
vulkaninfo --summary | grep -E 'deviceName|driverName|driverInfo|driverVersion|apiVersion'
cargo build --locked --release -p model --features resident --example resident
systemd-run --user --scope -p MemorySwapMax=0 target/release/examples/resident "$NANBEIGE" 256 16 packed
systemd-run --user --scope -p MemorySwapMax=0 target/release/examples/resident "$NANBEIGE" 32 16 dflash2 "$DRAFT"
```

Gate on recorded Mesa version and git revision, model/binary SHA-256, three paired runs, 17/17 IDs and verify8 8/8 versus the CPU control on that fixture. Investigate any regression against 104.89 PP, 9.10 TG and 34.25 verify rows/s. Last command is the old default layout without SAM. Only PR 3 combines these paths.

## PR 2 · Make one greedy target independent of verification width

**Diagnose the right failure.** On the [65-ID Fibonacci chat](https://github.com/oxstack/oxe/blob/33511fcffa9341e0fbccea7355b040adaeef5be0/docs/lab-notes/V072-M2-LINUX-HONEYKRISP-VULKAN.md#L76-L87), Nanbeige hybrid plain/spec both produced ID digest prefix `2094350f`, different logit digests and different IDs from CPU `a68f8c0f`. MiniCPM5 hybrid also split IDs (`7c7266d8` vs `36d0013a`). In `gpu/src/llm.rs:181–201` eligible homogeneous panels switch to cooperative execution. `gpu/src/llm.comp:84–119,123–151` rounds matrix inputs to FP16 with FP32 accumulation versus scalar FP32 dot partials and a lane reduction. CPU quantization is a third arithmetic path. These are concrete drift mechanisms. The receipt does not locate the first divergent operation. Packed resident's short 17/17 CPU match still had max absolute logit error 2.763218. The separate 32-ID prompt DFlash2 test used the default layout. Long packed parity remains open.

### Arithmetic audit on the resident path

For eligible packed projections, subgroup 32 and all head rows requested, `gpu/src/resident.rs:1332–1378,1388–1401` makes the following choices. With `all=false` the final head has effective M=1.

| M | Projection | Attention |
|---|---|---|
| 1, 2–3, 5–7, 9–11, 13–15 | tile 1 per row | Attend |
| 4, 12 | tile 1 per row | Flash |
| 8, 16 | cooperative tile 8 or 16 when supported | Flash |

* `gpu/src/spirv_jit.rs:506–632,790–799` splits K by 512. Lane L takes 16 codes at 512b+16L, left-folds FP32 code × activation, multiplies the strip sum by scale, adds to its lane accumulator, then uses subgroup FAdd (`:260–262`). Four outputs or two gate/up pairs share inputs. The subgroup opcode leaves the reduction tree implementation-dependent.
* `:456–505,633–756` instead multiplies each code by scale first, stages B with pitch 36, then folds four 8-wide matrix multiply-adds per K=32 into FP32 fragments. Rounding points and association differ even with identical stored codes. Without cooperation, audit the column-owned wide fallback at `:880–979` too. Inspect emitted SPIR-V and compiler output before attributing a difference to contraction.
* `:1290–1366,1367–1403` uses four-query Flash with one rescale per four-key maximum versus Attend's running maximum and rescale **per key**. The same causal mask does not impose the same floating-point order.
* The Metal V3/V4 pattern in `metal/src/graph.metal:62–121,218–324` shares templates across one/four/eight rows. Q6 paired computes signed integer dot4s and subscales, XOR folds 4/2/1 then applies block scales. Q8 groups fold 2/1 then explicitly FMA. Width changes activation addressing and reuse. Preserve that invariant in Vulkan. Metal's block quantization and attention (`:122–188,335–449`) have their own numerical identity.

### Implementation and falsification

1. In `gpu/src/resident.rs:1178–1200,1288–1401` add an explicit phase (prompt, greedy step, greedy verify). Keep strict prompt schedule fixed for both runs. First force step and verify through tile 1 for **every** projection including the head, disable cooperative and Flash for both, and dispatch Attend per row. Keep absolute positions and head skip correct. This is the oracle for the new pair.
2. In `gpu/src/spirv_jit.rs:235–263,578–632,1020–1128,1367–1403,1530–1660` emit a shared row fold for widths 1/2/4/8. Hoist only code loads and scale extraction. Keep independent FP32 accumulators per row, identical K walk, separate multiply/add with NoContraction on the relevant results and a fixed shuffle-XOR tree 16/8/4/2/1. Use identical norm, sigmoid, RoPE and sequential softmax modules. Pin float controls where supported. Rebaseline both sides if replacing subgroup FAdd. Never mix old and new cache identities. Split 16 into two eight-row workgroups per projection, handle tails with smaller exact tiles, reduce live channels if spills appear. Preserve inter-layer dependencies. Keep one-row modules for both paths if a specialization fails.
3. Add differential mode in `model/examples/resident.rs:9–22,378–424`. Prefill twice identically, replay fixed inputs one at a time versus M=2…16, compare every finite FP32 logit bit and committed KV byte. Recreate engines serially to fit memory. Bisect the first mismatch by projecting just one layer/pass to a bounded debug buffer after its barrier. Compare pre/post-scale dots, norm, rotated K/V, attention, residual and head, logging row/layer/channel, bits and winner margin. Toggle only Flash, then only cooperative projection, then both. Change future IDs under a fixed prefix. Any earlier change fails causality.
4. Gate on zero differing bits, repeated runs, ties, positions around 4/8/16/512 and context end. Cross-check numerical quality separately with independent FP32 and llama.cpp full-vocabulary logits on identical histories, reporting max error, cosine and KL(reference || candidate) via FP64 log-sum-exp. Require finite rows and review any regression against the locked FP32 resident baseline before promotion. CPU top-1 alone cannot qualify strict mode.

## PR 3 · Packed target, CPU NEON DFlash2 and request-local SAM

**Files.** Extend `model/examples/resident.rs:80–182,248–310` with a proposed `packed-spec DRAFT` mode and plain, SAM-only, draft-only and combined controls. Factor packed opening from lines 296–310 using the reserve in `model/src/lib.rs:46–55`. The old speculative constructor at line 133 calls the default layout. Keep static hot vocabulary and validated 44-layer, 3,072-wide taps. Use the CPU pool and embedding callback at lines 99–131 first. A second Vulkan draft would compete for the same heap and queue. Reconsider only after measuring draft time and remaining budget.

Replace the 64-prompt, 512-draft-context and 256-step example limits for this mode with checked request bounds. Use `CTX=2560`, `BATCH=512`, `VERIFY=64` (`gpu/src/spirv_jit.rs:18–20`). Size draft context to the bounded request including lookahead. Chunk tapped prefill at 512, push each chunk's features before scratch reuse and match plain chunk boundaries. Validate hot-head IDs against the full target vocabulary. Use `model/src/dflash.rs:2883–2908,3109–3134,7565–7589,7729–7785,10454–10482` for feature ingestion, drafting and SAM semantics.

**Commit protocol.** At loop entry target KV, draft feature history and SAM cover exactly p consumed inputs. The already emitted anchor is pending at p. Initialize SAM with the prompt, observe prompt and first winner in the draft's token tracker. SAM queries append the anchor internally.

```text
cap = min(7, context_limit - p - 1, remaining_outputs - 1)  // check room first
proposal = SAM.try_draft(anchor, min_match=6, min_avail=2, max_draft=cap)
if miss: proposal = DFlash2.draft_block(pool, anchor, embedding, p, cap, None)
block = [anchor] + proposal[:cap]                         // cap zero skips both
winners, taps = verify_in_place(block)                    // one causal target forward
for i in 0..block.len:
    emit winners[i]
    c = i + 1
    break on EOG, output limit, c == block.len or winners[i] != block[c]
target.truncate(p + c)
draft.push_target_features(pool, taps[:c * tap_dim], p, c)
SAM.extend_slice(block[:c])
draft.observe_tokens(winners[:c])
p += c
anchor = winners[c - 1]
```

On first rejection commit only the anchor input. On seven hits commit eight inputs and carry the bonus winner. Stop at EOG even within copied spans. Never insert the pending correction twice. The proposed match threshold is a tuning parameter. Reuse `Resident::truncate` (`gpu/src/resident.rs:1077–1116`) after the fence. Rejected positions become unreachable and are overwritten before any read. No KV clone, export, gather or transfer. Only IDs and taps cross the target boundary in timed mode. On failed submission discard the poisoned session. On explicit rewind rebuild all three histories from the same accepted prefix.

**Readback.** Add a winner op to `gpu/src/spirv_jit.rs` and a bounded result path at `gpu/src/resident.rs:1188–1205,1436–1507`. After the head barrier, use one workgroup per row with strided scans and deterministic pair reduction matching `best` (`model/examples/resident.rs:16–22`, total order including signed zero, smallest ID on ties). OR a nonfinite flag, reject the whole block before emission on error. Read eight IDs plus status after the host barrier/fence instead of copying 5,316,608 logit bytes. Retain full rows in audit mode. Test winner equality against that mode. The draft's own KV is separate.

**Throughput gate.** The old eight-row probe took 8/34.25 = 233.6 ms with no draft. At that cost, 20 tok/s requires 4.67 committed predictions/block on average, or 5.07 with 20 ms of other work. Recompute using the exact pair's measured cost. Report total committed outputs divided by total wall seconds including drafting, taps, SAM misses, waits, rejected work and final partial block. Exclude the first prompt prediction from both numerator and decode time. Log the histogram of c, arm hits, proposal survival by depth and phase p50/p95. Shorten weak proposals or revert to plain when faster. Gate the goal on three-run median prose 54/128, report code 65/160 and cold/warm edit separately. Full prefix reuse cannot qualify prose.

## PR 4 · Register fragments, fewer dependencies and bounded KV

**Projection experiment.** Edit `gpu/src/spirv_jit.rs:633–789,1530–1660` and `gpu/src/resident.rs:390–416,1341–1378`. Retain FP32 shared-B as the control. Key pipelines by phase, format, tile, operand type, fragment layout and KV format. Restrict new GEMM variants to prompt processing.

1. Start with one subgroup, M=16/32, N=16, K step 32. Load A once per 8-row group and K slice, reuse across both output halves and gate/up. Decode TRIPLES once per strip. Keep FP32 C fragments live across K. Compare FP32 versus FP16 A/B converted once at the load boundary. Avoid a full unpacked weight mirror. Do not retry a 64-row pair without spill evidence (`resident.rs:1346–1351`).
2. Remove the B shared round trip only on a validated mapping. Probe matrix length and lane/component ownership by loading indexed 8×8 tiles in the production orientation and recording each component. Use the inverse map to shuffle decoded values into local B components, construct via component insertion and verify every basis product against shared load. The mapping is implementation-dependent. Key by device, driver and module, validate each specialization, and fall back to shared loads on any mismatch. Keep subgroup control flow uniform. Test gate/up fragment-wise SiLU × up before a direct store where accumulator mappings agree. This removes the shared epilogue for pairs. Single projections already store directly.
3. Measure dispatch count and timestamp deltas (`resident.rs:1405–1479`). Q/K/V already share one input barrier. Test a combined projection grid with explicit weight bindings and disjoint outputs, then fuse adjacent-pair RoPE and KV encoding where one owner has both elements. Preserve a global dependency before attention reads other rows. Preserve residual+norm fusion and the A-to-H scratch lifetime (`spirv_jit.rs:30–34`). Never substitute subgroup synchronization for a cross-workgroup dependency. Keep down separate until all hidden channels are available.
4. Ablate each change on identical warm runs. Track register count, spills/fills, shared bytes, dispatches, submit/fence and whole-prompt time. [Earlier FP16 casts](V071-APPLE-M2-SPIRV-JIT-V5-2X.md#L39-L45) and the hybrid wide tile lost. At 256 IDs the budget falls from 2.441 s to **1.280 s**. Reject microkernel wins that regress end-to-end latency. Repeat at 512 and 2,414 new tokens with cold logical state and report TTFT.

**KV experiment.** Introduce `KvLayout` in `gpu/src/resident.rs:795,991–1000,1118–1153` and matching address/load/store helpers in `gpu/src/spirv_jit.rs:1072–1128,1290–1403`. Diagnostic rounding and export packers are insufficient because resident attention still reads FP32. Keep FP32 as control. For 44 layers × 2 planes × 8 heads × 128 elements, before alignment:

| Cache | Bytes/token | MiB at 2,560 |
|---|---:|---:|
| FP32 | 360,448 | 880 |
| FP16 | 180,224 | 440 |
| Q8_0, 34 bytes per 32 | 95,744 | 233.75 |

Index by layer, K/V plane, absolute position, KV head and 32-element block. Rotate K first, store V unrotated. FP16 uses one aligned word per pair. Q8_0 uses four blocks per head, each with a binary16 scale and 32 signed bytes. Specify a deterministic absmax/127, nearest-even signed rounding, clamp to ±127, all-zero handling and fail closed on nonfinite or unrepresentable scales. Pack two blocks into 17 disjoint words with one writer per word (compare `spirv_jit.rs:1210–1274`). Unpack in registers in both attention paths. Test adjacent positions, last head, zeros, extrema, rollback and byte guards. No FP32 shadow. Disable incompatible export paths. Each format is a distinct numerical backend requiring fresh plain/spec and reference gates.

Check all products and aligned offsets in u64 before narrowing. Bound by maxStorageBufferRange, actual allocation requirements, available heap budget and host/cgroup headroom after draft, scratch and 1,536 MiB host reserve. The measured heap was only 8,201,961,472 bytes. Reject before partial allocation when infeasible. Never extrapolate this profile to MiniCPM5. Keep private KV out of StateStore and PrefixStore. Future persisted keys must include model, backend, arithmetic version, KV layout and prompt schedule. Preserve strict prefill and clamp reuse and persistence at fast_taint_pos on any future mode switch.

## Merge checklist on M2 Linux

- **Every PR** records sanitized `vulkaninfo` Mesa/driver output, tuple report, commit, toolchain, build flags, GGUF and draft digests, prompt/output counts, cache state, clocks/thermal conditions and three interleaved passes. Run under `MemorySwapMax=0`. Capture cgroup memory.peak, memory.swap.peak, process VmHWM, VmSwap and major faults before teardown. Require **0 B** scope peak swap and process swap, no OOM events. Record host pressure separately.
- **PR 2 onward** require 100% SHA-256 equality against plain resident on the identical backend, schedule and layout. Hash emitted IDs as LE u32 and independently hash all committed full-vocabulary rows as LE binary32, including first prediction, excluding surplus. Check greedy free-running and forced-history replay, Fibonacci 65 IDs, long 512+ outputs, repeated prompts, fresh vs reused prefixes, A/B/A isolation, every rejection index, all-hit, EOG and ragged tails. Run audit and timed ID paths. Any discrepancy blocks that variant.
- **PR 3 and PR 4** report both throughput goals on the same qualifying configuration. Preserve a slower passing control if either goal fails. No automatic server promotion. Before any later default change repeat live HTTP/SSE, proxy, chat and tokenizer measurements (target under 1–3 ms added), resident idle CPU near 0%, memory, strict isolation and numerical gates.
- **Code PR checks** require installed `spirv-val` for `gpu/src/spirv_jit.rs:1710–1862`, validation-layer clean device runs and expanded basis tests beside `gpu/src/resident.rs:1680–1954`. Run `cargo test --locked -p oxe-gpu --features jit`, explicitly run the ignored hardware tests on the matching device, and run `cargo test --locked -p gguf --test env_documented`. Every PR including documentation runs `git diff --check` and `python3 -I tools/ci/scan_tree.py` with **0 findings**. Publish only sanitized receipts and original implementation work.
