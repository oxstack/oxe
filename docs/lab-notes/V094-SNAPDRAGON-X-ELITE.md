# Snapdragon X Elite — v0.9.4 Physical Silicon Verification

**Hardware:** Snapdragon X Elite · 12-core Oryon (3 × 4-core clusters, 36 MiB L2) · Hexagon v73 · 32 GiB · Linux `aarch64` · AC power.

All launches verified graceful `SIGTERM` teardown, `0` lingering servers, `0 B` benchmark-scope swap, and `0 KiB` net reserved CMA allocator leak (`506,640` available pages before and after).

---

## 1. Qwen4-35B-A3B UD-Q4_K_S (`:strict`, 256/256 Resident)

Measured across four paired AC ABBA blocks comparing `v0.9.1` (`7eea9d0c`) against the `v0.9.4` bounded-barrier-wait build (`#546` + `#553`, 8 compute workers on `[0,4,8,1,5,9,2,6]` spanning all 3 L2 clusters, disjoint I/O `[3,7,10,11]`, MTP-5, 16,384 context, 2,048 ubatch, fresh servers, warm OS file cache). Archived `llama.cpp v1.2.0` comparison baselines are preserved in the [v0.9.1 X Elite report](https://github.com/oxstack/oxe/blob/v0.9.1/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md).

| Workload | `v0.9.1` median (tok/s) | `v0.9.4` median (tok/s) | Delta |
|---|---:|---:|---:|
| 4K prefill (`4,096 → 16`, whole prompt) | `392.71` | `389.81` | `-0.74%` |
| Prose (`44 → 128`) | `35.94` | **`36.09`** | **`+0.42%`** |
| Code (`53 → 160`) | `43.08` | `42.03` | `-2.44%` |
| Cold edit (`985 → 192`) | `82.11` | **`97.27`** | **`+18.46%`** |
| Warm edit (`985 → 192`) | `115.57` | **`127.46`** | **`+10.29%`** |
| Sampled (`44 → 128`, T=0.6, seed 42) | `42.41` | `42.39` | `-0.05%` |

- **Strict correctness:** Matched plain decoding on **40/40** greedy sequences (`0` divergences). One `v0.9.1` release Code run diverged from its own plain reference while `v0.9.4` matched plain on all runs.
- **Scheduler root cause fixed (`#553`):** Code voluntary context switches dropped **16×** from `191,515–193,235` to `10,988–12,631`.
- **9-core (`3+3+3`) test:** Symmetric 9-core placement (`[0,4,8,1,5,9,2,6,10]` compute, `[3,7,11]` I/O) split decode 1–1 against 8 cores and shifted 4K FP reduction order via batch width; 8 remains default.

---

## 2. Mistral NemoChonk-Nano-95B-A7B-Preview (`OXQ2H-TITAN`, opt-in `:fast`)

Packed all **14,848 / 14,848** real experts into `model.oxq2h` (`21,474,436,352` bytes = **19.9996 GiB**, packed in 29m 12.1s, `0 B` swap). Greedy decoding, 8,192 context (and 2,048 context in the thread sweep), 128 output tokens, `cache_prompt` disabled (`0` reused KV tokens), **`all_q4_head_q5`** dense trunk.

- **Measured engine RSS:** **23.53 GiB** overall peak RSS across loading, prefill, and generation (`22.95 GiB` peak RSS through resident code decode; `62.6%` resident THP coverage; `0 B` benchmark-scope swap; `0 KiB` CMA leak).
- **Comparison baselines:** Prior `v0.9.3` `:strict` (`q45_had + MXFP4`, `19.74 GiB`) and `:fast` (`q45_had + OXSTQ2-2.5`, `15.02 GiB`) receipts are preserved in the [v0.9.3 X Elite report](https://github.com/oxstack/oxe/blob/v0.9.3/docs/lab-notes/V093-SNAPDRAGON-X-ELITE-FINAL.md).

| Configuration (`all_q4_head_q5` dense) | Plain | Prose | Code | Warm edit | Residency / Misses |
|---|---:|---:|---:|---:|---|
| `10c` default (`8K` ctx, pre-`#550`) | `21.48–23.53` | **`23.45–24.49`** | `24.69–25.00` | **`64.95–66.24`** | `14,848/14,848` (`0` misses, `0` post-first-token disk reads; `22.95 GiB` decode / `23.53 GiB` overall peak RSS) |
| `9c` Rayon (`0–2,4–6,8–10`, pre-`#550`) | **`27.04`** | `18.49`* | **`31.30`** | `64.41` | `14,848/14,848` (`0` misses on prose/code) |
| `10c` Rayon (`2K` ctx, `resident_k=off`, pre-`#550`) | `26.79` | **`26.29`** | `7.57` (bounded) | `67.16` | Bounded cache (`6,244–6,830` resident) |
| `12c` (`2K` ctx, pre-`#550`) | `23.45` | `22.96` | `30.48` | **`71.21`** | Bounded cache (`5,683–8,339` resident) |

*\*Measured prior to PR `#550`, which fixed a Block-40 resident filter bug that rejected all STQ/`OXQ2H` experts during DMTP drafting (`0/3` neural proposals accepted on prose -> `1.04–1.08` mean burst width).*

- **Quality note:** On six identical greedy 128-token prompts (English technical, Swedish nuance, Japanese, Rust code, math, bread fermentation), v1 `SyAv` `OXQ2H-TITAN` scored **3/6** vs **4/6** for strict `MXFP4` (passing English technical, Rust with 720,918 edge-case checks, and Math `36`; failing Swedish, Japanese, and bread fermentation). Strict `MXFP4` remains the default.
