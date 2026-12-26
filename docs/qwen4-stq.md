# Qwen4-35B-A3B routed experts for `:fast`

Use this experimental sidecar to reduce routed weight size. It changes model outputs. Keep the GGUF for prompt prefill, shared weights and exact decoding. The M2 measurements below show a cost in warm projection latency.

For experimental OXQSTQ2 packing, add `--features stq-fisher` before `--bin` in the pack command. The packer uses down-column energy to try three to five trellis scales per tile for paired gate and up rows. This costs extra packing time. The output size, reader and decode path stay the same. The default packer remains unchanged.

## Pack and serve

Run the packer once using the same first shard the server opens. Choose `2.0`, `2.25`, `2.5`, `3.0` or (OXQSTQ2 only) `3.5`. Supported routed source blocks are IQ4_XS, Q4_K, Q5_K and Q6_K. The CLI defaults to OXQSTQ2. Pass `--format oxqstq1` for older readers. The packer buffers at most two expanded matrices, writes a temporary file beside the destination and refuses to overwrite an existing file.

```sh
cargo run --release --locked -p qwen4exp --bin qwen4-stq-pack -- \
  /models/model.gguf /models/model.oxqstq 2.25
```

Serve the original GGUF using the Qwen4 engine with a fast alias enabled. For example, with the alias `qwen4:fast`, request that alias for approximate decode and the base model for strict decode.

Choose `OXE_QWEN4_STQ` for `:fast` decode. The server trims whitespace and ignores case.

* `auto` (unset or empty) keeps native experts when all 256 experts per layer fit in RAM. The other fast-mode settings still apply. Partial residency enables sibling discovery. An explicit path selects STQ at either residency level.
* `on` also allows sibling discovery at full residency. Selecting a pack releases the native CPU arena and can slow warm decoding.
* `off` disables STQ even with an explicit path.

`oxe serve` forwards the mode and both path overrides. The first nonempty path wins, starting with `OXE_QWEN4_STQ_PATH` and then `OXE_QWEN4_STQ_SIDECAR`. Both accept lowercase `.oxqstq` and `.oxstq` extensions. For example, set `OXE_QWEN4_STQ_PATH=/other/path/model.oxqstq`.

When sibling discovery is enabled and neither path is set, the engine replaces the first shard's extension and looks for `model.oxqstq` first, then `model.oxstq`. An invalid selected pack fails validation even if the other file is valid. Run `oxe status` to see sibling files. A badge reports file presence only. It does not confirm validation or use.

* Strict requests, prompt prefill, strict copy verification and turbo never activate STQ. Generation resets the selector when leaving the decode loop. Existing fast KV taint limits still apply to reuse and persistence.
* The first fast decode that selects a pack validates it. A missing automatic sibling keeps the existing GGUF path. An explicit missing file or invalid selected sidecar fails the fast request. The mapped fallback follows the partial-residency discovery rules and fails the request if a pack is selected because STQ requires the unified expert callback. The server keeps the validated read-only mapping until it releases the expert cache. Keep the GGUF and sidecar immutable while in use. Restart to change files.
* The CPU callback assigns each active expert to one worker and gathers its hits in token order. Each four-row weight group serves all hits before the worker advances. Portable Rust decodes each block once across the batch. ARM DOTPROD processes panels of 8, 4 or 1 from the same group. Each worker reserves 656 KiB of projection scratch at sidecar load. The graph retains its original routing, combination, shared FFN, attention, GDN, embeddings and LM head. The STQ callback accepts widths 1–64. The generation graph still schedules widths 1–25. Accelerator prefill remains separate.
* Linux AArch64 and Apple Silicon use DOTPROD when available. Set `OXE_ASM_KERNELS=off` at build time for portable Rust. The portable codec also works on x86-64. The existing full Flash graph requires AArch64.

## Expert memory during mode changes

Strict prompt prefill can populate the native CPU expert arena. Before scanning a newly discovered sidecar and again when entering STQ decode, the engine drains pending reads, drops native CPU slots and returns their pages to the OS. Background prewarming stays parked. The graph reads the immutable sidecar directly through its file mapping, so the OS can retain clean pages across turns or reclaim them under pressure. A warm hit depends on available RAM.

Leaving STQ decode discards the mapping’s resident pages with `MADV_DONTNEED`. Strict and turbo can then refill the original CPU arena on demand. The first strict turn may need to reread expert records. Accelerator-owned rpcmem slots remain separate.

## Profile and budget the routed weights

For automatic KL calibration, replace the positional rate with `--target-bpw 3.5` (range 3.0–3.5). The packer samples aligned rows from all three projections of each expert, scores the four rates and spends the available bytes on promotions that reduce KL without raising squared error. The target covers the entire indexed OXQSTQ2 file. The [W3.2 lab note](lab-notes/V011-W3-MIXED-35BPW-KLD-1.md) gives the byte accounting and synthetic comparisons.

On an AArch64 inference host, run the survey with the first GGUF shard. It opens the normal CPU expert cache and may build its R4 sidecar. Use a new output path. The vocabulary audit and packer also work on x86-64.

```sh
cargo run --release --locked -p qwen4exp --bin qwen4_xray -- --vocab-only model.gguf
cargo run --release --locked -p qwen4exp --bin qwen4_xray -- model.gguf --out profile.json
cargo run --release --locked -p qwen4exp --bin qwen4-stq-pack -- \
  --format oxqstq2 model.gguf model.oxqstq --xray-profile profile.json --target-gb 11.5
```

The profiler clears the graph between prompts and records normalized top-eight router weights for every input token across 40 layers. The Nemo v1 profile uses `layers[].layer` and `experts[].expert_id`, category masses, keep and foreign mass, hits, distinct positive-mass prompts, bucket and bpw. The checkpoint field contains the sidecar SHA-256 fingerprint. The vocabulary breakdown uses the shared tokenizer classifier and leaves every token available.

Use `--prompts-json atlas.json` to replace the built-in prompts. Each JSON key maps to an array of nonempty strings. The protected categories are `en_everyday` (including cooking and childcare), `en_world`, `no_general`, `nordic_eu` and `coding`. The comparison groups are `cjk`, `arabic` and `other_nonlatin`.

* Any positive protected mass gives High (3.0 bpw), including multilingual experts.
* ForeignSpecialist (2.0 bpw) requires all protected categories to be sampled, zero protected mass, at least three hits across two prompts and at least one unit of mass.
* SafeUnknown (2.5 bpw) covers the remainder, including unobserved experts. All 10,240 experts remain present.

Omit `--target-gb` to use the recommendations unchanged. The optional decimal GB limit covers the complete sidecar file only. Process RSS also depends on dense weights, context and caches. Each High to 2.5 demotion saves exactly 196,608 bytes. The packer stops as soon as the file fits, choosing the smallest (keep mass, hits, prompts, layer, expert) first. It rejects a budget below the protected floor. Profile mode replaces the positional rate and requires OXQSTQ2. Evaluate output quality on your workload before deploying.

## OXQSTQ1 layout

The 48-byte header contains eight bytes `OXQSTQ1\0` (a final NUL), version byte 1, rate byte 4/9/5/6 respectively, six reserved zero bytes and a SHA-256 fingerprint. Hash the four dimensions (40, 256, 2048, 512) as little-endian u64s followed by each shard's little-endian u64 length and full contents in loader order. The final 32 bytes are SHA-256 over the header and all records. Cold validation reads all source shards and the sidecar once.

Records are in layer, expert, gate/up/down order. In mixed files even expert IDs use 2 bits and odd IDs use 2.5 bits. The signed normalized Walsh-Hadamard transform rotates each weight row and activation with the same signs. Each four-row by 128-column tile stores four little-endian FP16 scales then four 32-column blocks. Four independent two-state Viterbi paths per row start at state zero per block. At 2.5 bits the branch width alternates between two and three. The dot kernels reconstruct signed levels with TBL, accumulate Q8 products with SDOT and apply both scales before FP32 addition.

## OXQSTQ2 layout

The header uses `OXQSTQ2\0` and version 2. The model fingerprint stays SHA-256. The final 32 bytes contain BLAKE3 over the header and all records. Existing positional rates retain the v1 offsets and sizes. Uniform 3.5 uses rate byte 7. Profile and calibrated packs use header rate byte 10 and add a 10,240-byte layer-major index immediately after the header. Each byte gives twice the nominal bpw (4, 5, 6 or 7). Record offsets follow from cumulative tile sizes. BLAKE3 covers the index too. Older readers reject this new rate code.

At 3.5 bpw each 32-column block keeps the 48 bytes of the three-bit layout and adds eight bytes for the fourth bit of odd steps. For lane `i` in 0–15 and odd step `t` in 1–7, byte `48 + i % 8` holds this bit at `t / 2 + 4 * (i / 8)`. The extra bit selects the upper half of a 32-entry level table. The state transition still uses the low bit. A complete tile costs 232 bytes.

Gate and up alternate by row within the first two matrices of each record, starting with gate. A four-row dot produces two gate/up pairs. The callback writes `silu(gate) * up` directly into 512 FP32 values per token. Down retains the v1 input rotation and dense layout. SwiGLU has no hard negative cutoff, so every channel contributes.

All three matrices use finite nonzero signed FP16 scales. The packer alternates signs by output channel within each matrix. It starts with RMS / 42, clamped to a minimum magnitude of the least positive FP16 subnormal. After trellis search it fits the magnitude to each 128-value segment using the dot product of the weights and selected levels divided by the sum of squared levels. It keeps the starting scale if the fit is undefined, nonfinite, zero or changes sign. This adds work only during packing.

## Routed weight footprint

The 40 × 256 × 3 × 2048 × 512 weights total 32,212,254,720 values. Scales cost 0.125 bpw. Positional packs add 80 bytes to the payload and indexed packs add 10,320 bytes. The uniform Q4_K baseline uses 144 bytes per 256 weights (16.875 GiB). Uniform IQ4_XS uses 136 bytes (15.9375 GiB) or 140 bytes after the existing LUT4 transcode (16.40625 GiB).

| Nominal bpw | Effective bpw | File bytes | Payload GiB | GiB saved vs Q4_K | GiB saved vs LUT4 |
|---:|---:|---:|---:|---:|---:|
| 2.0 | 2.125 | 8,556,380,240 | 7.96875 | 8.90625 | 8.43750 |
| 2.25 | 2.375 | 9,563,013,200 | 8.90625 | 7.96875 | 7.50000 |
| 2.5 | 2.625 | 10,569,646,160 | 9.84375 | 7.03125 | 6.56250 |
| 3.0 | 3.125 | 12,582,912,080 | 11.71875 | 5.15625 | 4.68750 |
| 3.5 | 3.625 | 14,596,178,000 | 13.59375 | 3.28125 | 2.81250 |

These are calculated payload differences. The sidecar uses reclaimable file-backed pages and 98 KiB of projection scratch per worker (up to 64). The original exact cache stays available. Budget separately for that cache, dense weights, KV, page cache and graph workspace. Total RSS, 16 GiB residency, LPDDR traffic and end-to-end throughput remain unmeasured.

## Apple M2 projection measurements

Asahi Linux on Apple M2, CPU 7, Rust 1.100.1, release profile. Each number is the median of five runs of the per-run median of 21 warmed calls, in microseconds per projection. M is the number of rows sharing one expert. IQ4_XS uses the production LUT4 layout and Q4_K uses the production 8×8 repack. Both include Q8_K activation preparation. STQ includes input copy, rotation, Q8 preparation, dot products and scaling. Gate and up share input preparation in the complete expert. The portable column uses the Rust integer oracle with the same packed weights. These synthetic hot-cache measurements exclude routing, loading, packing and graph execution.

| Projection | M | IQ4_XS | Q4_K | 2.0 ASM | 2.0 Rust | 2.5 ASM | 2.5 Rust | 3.0 ASM | 3.0 Rust |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gate/up 2048→512 | 1 | 20.96 | 18.83 | 35.62 | 2662.64 | 41.83 | 2754.72 | 45.54 | 2644.43 |
| Gate/up 2048→512 | 4 | 39.58 | 49.04 | 84.54 | 2912.22 | 90.92 | 2954.51 | 93.92 | 2951.89 |
| Gate/up 2048→512 | 8 | 66.29 | 83.29 | 151.21 | 3589.52 | 157.50 | 4460.69 | 160.38 | 4435.60 |
| Down 512→2048 | 1 | 20.79 | 18.62 | 29.54 | 2654.09 | 35.79 | 2750.64 | 39.75 | 2627.18 |
| Down 512→2048 | 4 | 38.54 | 48.12 | 60.04 | 2892.35 | 66.42 | 2931.64 | 69.83 | 2924.22 |
| Down 512→2048 | 8 | 63.96 | 82.42 | 102.25 | 3542.39 | 108.42 | 4396.65 | 111.71 | 4413.60 |

All nine TBL/SDOT tile entry points and nine fused row kernels had zero stack accesses in Linux LLVM disassembly. The 2.0/2.5/3.0 tile counts including return were 46/57/63 instructions for M1, 80/91/97 for M4 and 126/137/143 for M8. Tests compare 90,000 randomized integer tiles and the bits of all full-shape FP32 outputs with the portable reference. A thread-local allocator counter checks the warmed projection and routed callback. This equality concerns two implementations of the same lossy representation.

## Synthetic projection quality

Eight inputs per shape, xorshift32 seed 2026, uniform byte-derived inputs near ±1 and weights near ±0.05. Compare projected outputs against the corresponding unquantized FP32 dot products. SNR is 10 log10 of signal energy divided by squared error. Mixed metrics pool the 2.0 and 2.5 results equally before computing ratios. This measures single-projection error. Model perplexity and generation quality have not been evaluated.

| Nominal bpw | Gate/up SNR dB | RMSE | Cosine | Down SNR dB | RMSE | Cosine |
|---:|---:|---:|---:|---:|---:|---:|
| 2.0 | 9.268 | 0.263940 | 0.940478 | 9.252 | 0.130477 | 0.940576 |
| 2.25 | 9.911 | 0.245110 | 0.948648 | 9.891 | 0.121223 | 0.948586 |
| 2.5 | 10.666 | 0.224708 | 0.956827 | 10.640 | 0.111201 | 0.956640 |
| 3.0 | 14.846 | 0.138876 | 0.983492 | 14.874 | 0.068298 | 0.983605 |

Run the measurement on Linux after building the test binary.

```sh
cargo test --release --locked -p qwen4exp --lib --no-run
taskset -c 7 cargo test --release --locked -p qwen4exp --lib stq::tests::measure -- --ignored --nocapture
```

## OXQ2H SwiGLU

For an alternative lossy `:fast` expert pack, run this command on the first GGUF shard. Choose `titan32` or `titan48`. Both rank gate, up and down weights together by product without calibration. The default `vq` coding uses OXVQ4-6 and Q4_HAD. Use `--coding legacy` for the older codec.

```sh
cargo run --release --locked -p qwen4exp --bin qwen4-oxq2h-pack -- \
  model.gguf model.qwen4.oxq2h --profile titan32 --coding vq
```

Set `OXE_QWEN4_OXQ2H=auto` when serving the original GGUF, or set it to the sidecar path. The default is `off`. Auto replaces the first shard’s extension with `.qwen4.oxq2h`. A selected pack takes precedence over STQ even at full residency. An absent automatic sibling leaves STQ discovery unchanged. Restart to change packs and keep both files immutable during use.

The first fast request validates the whole-shard SHA-256 fingerprint, index, file CRC and every expert record before activation. A missing explicit file, invalid selected pack or unavailable unified callback fails the fast request. Fast prompt processing and copy verification keep strict controls and use the selected routed experts. Fast KV is marked from the first affected prompt row and excluded from strict reuse and persistence. Strict and turbo requests retain native weights. By default the engine skips R4 prewarming and reserves 32 demand-streamed slots per layer. Set `OXE_QWEN4_OXQ2H_SKIP_R4=0` to restore normal R4 sizing and prewarming. The R4 file is still required for native requests and can be built at startup. The callback groups routed rows by expert in panels of up to eight and uses the shared OXQ2H kernels, including ARM64 assembly on supported builds. Full-model RSS and throughput need device measurements.
