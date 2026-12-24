# oxe v0.9.9 — Apple M4 Pro benchmark report

**Apple M4 Pro · 48 GiB unified memory · macOS 27.3 ARM64 · Metal**  
**Release:** [`v0.9.9` · `60d67681`](https://github.com/oxstack/oxe/commit/60d6768157fb85321ed80d335eaa7f63ce24a376)  
**Measured:** 24 December 2026 · 24 successful server processes · 120 timed requests

## 1. Website-ready throughput

Whole-prompt prefill and sustained generation in **tok/s**, higher is better. Three-run medians for each oxe mode. Bold indicates the highest median among the three modes.

| Model | Engine / mode | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B UD-Q4_K_S** | oxe `:strict` | **710.18** | **73.81** | **77.25** | 127.03 | 152.88 |
| | oxe `:fast` | 701.70 | 42.30 | 65.99 | 116.71 | 128.85 |
| | oxe `:turbo` | 708.69 | 67.75 | 61.57 | **143.31** | **167.39** |
| | llama.cpp v1.2.0¹ | 528.09 | 43.74 | 43.62 | 43.76 | 43.54 |
| **MiniCPM5-15B-A2.5B Q4_K_M + DSpark** | oxe `:strict` | **984.42** | 77.03 | 78.28 | 124.93 | 188.99 |
| | oxe `:fast` | 978.84 | 82.64 | **82.18** | 80.00 | **203.79** |
| | oxe `:turbo` | 977.40 | **85.95** | 72.41 | **130.23** | 150.59 |
| | llama.cpp v1.2.0¹ | — | — | — | — | — |

¹ [Archived Apple M4 Pro llama.cpp v1.2.0 measurements](https://github.com/oxstack/oxe/blob/60d6768157fb85321ed80d335eaa7f63ce24a376/docs/lab-notes/V091-APPLE-M4-PRO-FINAL.md), revision `7b923e60`. No equivalent published MiniCPM5 baseline was available.

### Qwen4 speedup over archived llama.cpp

| Mode | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| `:strict` | 1.34× | 1.69× | 1.77× | 2.90× | 3.51× |
| `:fast` | 1.33× | 0.97× | 1.51× | 2.67× | 2.96× |
| `:turbo` | 1.34× | 1.55× | 1.41× | 3.27× | 3.84× |

### Key findings

- **Qwen4 strict remains the strongest general-purpose configuration.** It led both relaxed modes on prose and code.
- **Qwen4 turbo improves editing.** Cold edit gained **12.8%** and warm edit gained **9.5%** over strict, with identical emitted edit tokens across all three passes.
- **MiniCPM5 fast reached 203.79 tok/s on warm editing**, but its responses differed substantially from strict. Cold-edit performance fell by 36.0%.
- **MiniCPM5 turbo reached 85.95 tok/s on prose**, 11.6% above strict.
- Neither model demonstrated consistently increasing throughput from strict through fast to turbo.

## 2. Output agreement and quality

Exact positional token-ID agreement against the corresponding strict response, pooled across three passes.

| Model | Mode | 4K output | Prose | Code | Cold edit | Warm edit | Overall |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 | `:strict` | 100% | 100% | 100% | 100% | 100% | **100%** |
| | `:fast` | 49.0% | 19.5% | 9.2% | 100% | 100% | **61.82%** |
| | `:turbo` | 80.7% | 11.5% | 6.7% | 100% | 100% | **62.64%** |
| MiniCPM5 | `:strict` | 100% | 100% | 100% | 100% | 100% | **100%** |
| | `:fast` | 18.8% | 24.2% | 12.5% | 21.9% | 21.9% | **19.97%** |
| | `:turbo` | 29.7% | 6.5% | 14.4% | 100% | 100% | **59.01%** |

Each mode generated 2,208 tokens across its three passes.

| Model | Mode | Matching token IDs | Total |
|---|---|---:|---:|
| Qwen4 | `:fast` | 1,365 | 2,208 |
| Qwen4 | `:turbo` | 1,383 | 2,208 |
| MiniCPM5 | `:fast` | 441 | 2,208 |
| MiniCPM5 | `:turbo` | 1,303 | 2,208 |

### Qualitative inspection

| Configuration | Observed behavior |
|---|---|
| Qwen4 `:fast` | Coherent technical explanations and recognizable Rust LRU-cache implementations. Substantial wording and implementation differences. Both edit workloads reproduced strict exactly. |
| Qwen4 `:turbo` | Coherent prose and Rust code fragments. Different explanations and implementation choices. Both edits reproduced strict exactly. |
| MiniCPM5 `:fast` | Coherent prose and code fragments. The edit response spent considerably more of its token budget discussing the rename, matching only 42/192 strict tokens per edit. |
| MiniCPM5 `:turbo` | Coherent technical summaries, prose and code fragments. Both edits reproduced strict exactly. |

No obvious output collapse appeared in the inspected samples. Code completion, compilation and functional correctness were not evaluated. Positional agreement is sensitive to early wording changes and should not be interpreted as a semantic quality score.

### Strict exactness verification

| Check | Qwen4 | MiniCPM5 |
|---|---:|---:|
| Emitted IDs matching independent plain decoding | **2,208/2,208** | **2,208/2,208** |
| Repeatable strict outputs | 15/15 | 15/15 |
| Repeatable strict score digests | 15/15 | 15/15 |
| Score digests matching plain control | 9/15 | **15/15** |
| Archived Strike #6 input hashes | 15/15 | — |
| Archived Strike #6 output hashes | 15/15 | — |
| Archived Strike #6 score digests | 15/15 | — |

**Qwen4 numerical caveat:** Strict speculative decoding reproduced every archived score digest and every plain-control token. The independently measured plain control produced different top-1 FP32 score digests on prose and code. Consequently, these measurements establish emitted-token parity on the tested workloads, but do not establish bitwise score parity across all execution paths.

## 3. Speculative acceptance

Average accepted draft tokens per logged verification pass, pooled across the three runs. Acceptance percentage is computed from total accepted and proposed draft tokens.

| Model | Mode | 4K | Prose | Code | Cold edit | Warm edit | Overall length | Acceptance |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | `:strict` | 1.25 | 1.33 | 1.44 | 10.00 | 24.00 | **3.29** | 75.29% |
| | `:fast` | 1.15 | 1.20 | 1.57 | 9.81 | 11.17 | **3.02** | 75.17% |
| | `:turbo` | 1.25 | 1.34 | 1.48 | 9.05 | 16.88 | **3.16** | 75.01% |
| MiniCPM5 | `:strict` | 1.50 | 1.31 | 1.75 | 9.46 | 31.00 | **4.64** | 68.13% |
| | `:fast` | 1.29 | 1.28 | 1.76 | 2.70 | 30.94 | **3.35** | 59.57% |
| | `:turbo` | 2.21 | 1.46 | 1.84 | 8.43 | 31.00 | **5.16** | 69.48% |

### Aggregate counters

| Model | Mode | Accepted | Proposed | Verification passes |
|---|---|---:|---:|---:|
| Qwen4 | `:strict` | 1,725 | 2,291 | 525 |
| | `:fast` | 1,644 | 2,187 | 545 |
| | `:turbo` | 1,663 | 2,217 | 527 |
| MiniCPM5 | `:strict` | 1,447 | 2,124 | 312 |
| | `:fast` | 1,267 | 2,127 | 378 |
| | `:turbo` | 1,409 | 2,028 | 273 |

The HTTP `mean_accepted_len` field returned zero with adaptive drafting disabled. The table therefore uses actual MTP verification traces and DSpark pass-counter differences, cross-checked against `draft_n` and `draft_n_accepted`.

Long edit acceptance lengths include copy/SAM speculation and can exceed the neural drafter's nominal depth. Accepted proposals are engine counters and can include a final speculative suffix beyond the output budget.

### Did the relaxed modes actually activate?

**Yes, on both models.**

- All 90 primary requests returned the requested `timings.mode`.
- Qwen4 fast and turbo produced distinct non-edit token sequences, verification-pass counts and draft statistics. Both modes preserved the strict edit output while changing acceptance behavior.
- MiniCPM5 logged distinct router configurations with `moe_k_mid=0`, `14` and `11` for strict, fast and turbo respectively. `oxq3p_active=false` throughout.
- The measurements provide no evidence for treating either alias as a global no-op. Identical output on individual edit workloads does not establish identical internal execution.

## 4. Optional Qwen4 Metal step tiling

Separate `OXE_METAL_STEP_TILES=1` experiment. One balanced **fast → turbo → turbo → fast** block, arithmetic means of two runs per mode.

| Mode | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| `:fast` · Tiles=1 | 692.81 | 45.57 | 69.63 | 103.90 | 159.15 |
| `:turbo` · Tiles=1 | 710.21 | 53.12 | 75.05 | 132.90 | 165.26 |

| Mode | Token agreement vs default strict | Mean accepted length | Acceptance |
|---|---:|---:|---:|
| `:fast` · Tiles=1 | 903/1,472 · 61.35% | 3.03 | 75.62% |
| `:turbo` · Tiles=1 | 910/1,472 · 61.82% | 3.20 | 74.70% |

Both tiled modes retained 100% edit-token agreement. Results were mixed, with substantial run-to-run variation. The evidence does not support enabling tiling universally for relaxed decoding.

## 5. Raw throughput observations

All observations retained, including slow runs. Values are chronological within each mode, in tok/s.

### Qwen4 — default Metal configuration

| Workload | `:strict` | `:fast` | `:turbo` |
|---|---|---|---|
| 4K | 695.86 / 711.49 / 710.18 | 696.18 / 701.70 / 712.87 | 708.04 / 709.59 / 708.69 |
| Prose | 73.68 / 74.07 / 73.81 | 50.47 / 42.30 / 31.72 | 67.75 / 77.58 / 67.32 |
| Code | 75.86 / 78.47 / 77.25 | 49.40 / 68.06 / 65.99 | 61.57 / 47.96 / 88.32 |
| Cold edit | 126.89 / 127.11 / 127.03 | 138.00 / 99.15 / 116.71 | 122.76 / 146.72 / 143.31 |
| Warm edit | 153.11 / 152.45 / 152.88 | 91.85 / 128.85 / 157.02 | 167.39 / 173.71 / 164.32 |

### MiniCPM5 — Metal + DSpark

| Workload | `:strict` | `:fast` | `:turbo` |
|---|---|---|---|
| 4K | 979.40 / 984.42 / 988.25 | 978.84 / 987.62 / 977.29 | 986.71 / 977.12 / 977.40 |
| Prose | 85.61 / 76.76 / 77.03 | 85.24 / 82.64 / 61.41 | 86.29 / 85.95 / 74.78 |
| Code | 84.23 / 62.09 / 78.28 | 82.18 / 82.78 / 58.67 | 72.41 / 78.05 / 71.61 |
| Cold edit | 139.52 / 106.01 / 124.93 | 95.69 / 80.00 / 80.00 | 130.23 / 117.47 / 131.21 |
| Warm edit | 188.99 / 149.00 / 194.67 | 222.16 / 203.79 / 161.63 | 142.59 / 199.17 / 150.59 |

### Qwen4 — Tiles=1

| Workload | `:fast` | `:turbo` |
|---|---|---|
| 4K | 686.50 / 699.11 | 709.92 / 710.49 |
| Prose | 33.44 / 57.70 | 67.59 / 38.64 |
| Code | 77.83 / 61.43 | 75.37 / 74.73 |
| Cold edit | 75.87 / 131.93 | 151.43 / 114.37 |
| Warm edit | 164.68 / 153.61 | 169.45 / 161.07 |

### Independent plain-decoding controls

Single process per model, `--spec-type none`, primarily for correctness verification.

| Model | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| Qwen4 | 733.93 | 24.66 | 24.34 | 22.71 | 22.83 |
| MiniCPM5 | 1,005.17 | 107.19 | 101.38 | 101.00 | 87.71 |

MiniCPM5 plain decoding outperformed every speculative mode on prose and code in this single control run. A balanced plain-versus-DSpark comparison would be needed to establish the size of that advantage.

## 6. Reproduction methodology

### Release build

Verified remote annotated release tag and checkout HEAD against the same full commit.

```text
60d6768157fb85321ed80d335eaa7f63ce24a376
```

```sh
export CARGO_INCREMENTAL=0
export RUSTUP_TOOLCHAIN=1.100.1
export CARGO_PROFILE_RELEASE_LTO=off
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export CARGO_TARGET_DIR="$TEMP_BENCH/target"

cargo build --offline --locked --release \
  -p server --features server/flash --bin oxe-server
```

| Build property | Observed |
|---|---|
| Architecture | Mach-O arm64 |
| Build time | 7m 32s |
| Binary SHA-256 | `c11e050d920bbd35566db1c073262c7e0182d9d3d73ea2709daaab9a88fc9a2a` |

### Qwen4 server configuration

```sh
OXE_METAL=on \
OXE_MTP_TREE_TRACE=1 \
oxe-server \
  --host 127.0.0.1 --port "$PORT" \
  --model "$QWEN4_GGUF" \
  --engine qwen4 \
  --alias qwen \
  --fast-alias qwen:fast \
  --turbo-alias qwen:turbo \
  --ctx-size 21504 \
  --spec-type mtp \
  --spec-draft-n-max 3 \
  --no-idle-reprefill \
  --reasoning off
```

- UD-Q4_K_S, native built-in MTP-3.
- Existing 18.06 GiB R4 expert pack reused.
- 256/256 experts per layer resident across all 14 Qwen4 processes.
- 40-layer Metal execution confirmed.
- Eight decode, verification and prefill threads.
- Optional tiled experiment added `OXE_METAL_STEP_TILES=1`.

### MiniCPM5 server configuration

```sh
OXE_METAL=on \
OXE_DSPARK_LOG=1 \
oxe-server \
  --host 127.0.0.1 --port "$PORT" \
  --model "$MINICPM5_GGUF" \
  --alias mini \
  --fast-alias mini:fast \
  --turbo-alias mini:turbo \
  --ctx-size 8192 \
  --cache-type-k f16 \
  --cache-type-v f16 \
  --spec-type draft-dspark \
  --draft-model "$DSPARK_GGUF" \
  --spec-draft-n-max 7 \
  --no-idle-reprefill \
  --reasoning off
```

- Q4_K_M target, FP16 KV.
- Five-layer DSpark, depth 7, Q4_K draft, 16,384-row draft vocabulary.
- Resident MiniCPM5 Metal prefill confirmed across all ten processes.
- Eight decode and twelve prefill threads.
- Existing packed weights reused through temporary APFS copy-on-write clones.

### HTTP routing

Both alias flags were verified using the freshly built `oxe-server --help`.

| Mode | Qwen4 request model | MiniCPM5 request model | Returned `timings.mode` |
|---|---|---|---|
| Strict | `qwen` | `mini` | `strict` |
| Fast | `qwen:fast` | `mini:fast` | `fast` |
| Turbo | `qwen:turbo` | `mini:turbo` | `turbo` |

Requests used `POST /apply-template` followed by streaming `POST /completion` with explicit prompt token IDs.

**`X-Oxe-Mode` was omitted.** Mode selection used the model aliases exclusively. Header-based routing was not independently benchmarked.

```json
{
  "model": "qwen:turbo",
  "prompt": ["<archived token IDs>"],
  "n_predict": 192,
  "temperature": 0,
  "seed": 42,
  "repeat_penalty": 1,
  "stream": true,
  "return_tokens": true,
  "cache_prompt": false,
  "exactness": false
}
```

`exactness=true` was used for strict and plain controls. The server requires strict decoding for that diagnostic. `cache_prompt=true` was used only for warm edits.

### Workloads and scheduling

[Archived Strike #6 fixture](https://github.com/oxstack/oxe/blob/60d6768157fb85321ed80d335eaa7f63ce24a376/docs/lab-notes/QWEN4-M4-STRIKE6.json) and [v0.5.18 prompt templates](https://github.com/oxstack/oxe/blob/60d6768157fb85321ed80d335eaa7f63ce24a376/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json).

| Workload | Qwen4 input/output | MiniCPM5 input/output | KV reuse |
|---|---:|---:|---|
| 4K prefill | 4,096 / 64 | 4,096 / 64 | 0 |
| Prose | 44 / 128 | 32 / 128 | 0 |
| Code | 53 / 160 | 44 / 160 | 0 |
| Cold edit | 985 / 192 | 983 / 192 | 0 |
| Warm edit | 985 / 192 | 983 / 192 | 985 / 983 |

- Archived source SHA-256 verified as `83b5a3b26d08c0aecbe7cc98547f9d5e9d155fa1449b1334614cc1692534cfbb`.
- Three balanced rotating passes per model.

| Pass | First | Second | Third |
|---|---|---|---|
| 1 | Strict | Fast | Turbo |
| 2 | Fast | Turbo | Strict |
| 3 | Turbo | Strict | Fast |

- Fresh process, isolated HOME and XDG runtime cache per arm.
- Six-second settling period after prompt preparation.
- Greedy generation with thinking disabled.
- Server-reported `prompt_per_second` for whole-prompt prefill and `predicted_per_second` for sustained decode.
- Medians computed before rounding. Diagnostic tracing enabled throughout.
- All timed observations retained. System background activity, thermal state and OS file caches were uncontrolled.

## 7. Disk hygiene and completion

| Check | Result |
|---|---|
| Initial free disk | 16 GiB displayed |
| Lowest observed free disk | 14.549 GiB |
| Final free disk | 16 GiB displayed |
| Exact initial / final available space | 17,280,000 / 17,240,000 KiB |
| Temporary build, runtime caches and measurement files | Removed |
| Model downloads | None |
| Completed redundant weight packs | None |
| Successful timed requests | 120/120 |
| Git working tree | Clean |
| Commits, pushes, PRs | None |

One initial MiniCPM5 startup encountered the protective file-size limit before any timed request. The subsequent runs reused the existing packed weights through APFS clones. The final filesystem reading was approximately 39 MiB below the initial reading despite removal of the temporary benchmark directory. Exact byte-for-byte free-space restoration could not be confirmed.

---

## Recommended website headline

> **Run Qwen4-35B locally on Apple M4 Pro at 710 tok/s prefill and 153 tok/s warm editing in strict mode.** Up to **3.51×** the archived llama.cpp warm-edit throughput, with every tested strict output token matching plain decoding. Optional turbo mode reached **167 tok/s** on the same warm-edit workload.

Keep relaxed-mode results explicitly labeled as approximate. The strongest publication evidence from this run is the strict Qwen4 comparison and the workload-specific turbo editing improvement.
