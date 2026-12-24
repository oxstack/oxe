# V011-XPLUS-CORE-SWEEP · Snapdragon X Plus Core-Count & Cluster Placement ABBA

Physical measurements on **Snapdragon X Plus** (8-core Oryon in `2 × 4` L2 clusters `0–3` and `4–7`, 32 GiB RAM, Hexagon v73, Linux AArch64), running `oxe-server` under `MemorySwapMax=0`, `MemoryMax=22G` (`24G` for Qwen4), `OXN_ATTENDED=1`, `0 B` swap, `temperature = 0.0`, `ctx = 8192`.

## 1. Core-Count & Cluster-Topology Exploration (`4c`, `6c`, `7c`, `8c`)

| Model & Mode | `4c` 1-cluster (`4,5,6,7`) | `4c` 2×2 (`4,1,5,2`) | `6c` prior default (`4,1,5,2,6,3`) | `7c` quiet (`4,1,5,2,6,3,7`) | `8c` (+CPU 0) |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 Plain prose / code | — | `47.16 / 46.97` | `54.36 / 54.13` | **`54.99 / 57.65`** | `56.48 / 47.27` |
| MiniCPM5 DSpark prose / code | — | `36.37 / 44.11` | `47.41 / 52.21` | **`47.95 / 55.97`** | `51.87 / 57.43` |
| Nanbeige4.3 Plain prose | `8.87` | **`11.00`** (`11.87` run 1) | `9.79` (`9.90` run 1) | `10.71` | `9.47` |
| Nanbeige4.3 DFlash2 prose / code | — | `22.34 / 23.25` | `30.04 / 33.00` | **`30.29 / 33.96`** | `21.63 / 23.96` |

Key structural findings:
1. **Both L2 clusters are required to saturate memory bandwidth:** On Nanbeige4.3 plain decode, `4c` split `2+2` across both clusters (`4,1,5,2` = `11.00 tok/s`) beat 1-cluster `4c` (`4,5,6,7` = `8.87 tok/s`) by **`+24.0%`**.
2. **CPU 0 IRQ preemption causes severe spin-barrier cliffs:** Including CPU 0 (`8c`) dropped Nanbeige4.3 DFlash2 code by **`-29.4%`** (`33.96 → 23.96`) and MiniCPM5 plain code by **`-18.0%`** (`57.65 → 47.27`).

## 2. Alternating ABBA — `6c` Default vs `7c` Quiet (`4,1,5,2,6,3,7`)

All runs checked for exact greedy output equality (`parity = EXACT`).

### MiniCPM5-15B-A2.5B (`Q4_K_M` + DSpark, `:strict`)

| Workload | A1 (`6c`) | B1 (`7c`) | B2 (`7c`) | A2 (`6c`) | A mean (`6c`) | B mean (`7c`) | Delta | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Prose (128 tok) | 45.80 | 52.26 | 52.24 | 49.47 | 47.64 | **52.25** | **+9.68%** | EXACT |
| Code (128 tok) | 43.28 | 54.50 | 56.11 | 49.74 | 46.51 | **55.30** | **+18.90%** | EXACT |
| Cold edit (160 tok) | 47.77 | 52.40 | 52.92 | 48.72 | 48.24 | **52.66** | **+9.16%** | EXACT |
| Warm edit (160 tok) | 137.88 | 127.68 | 138.46 | 115.42 | 126.65 | **133.07** | **+5.07%** | EXACT |

### Nanbeige4.3-3B (`Q6_K` + DFlash2, `:strict`)

| Workload | A1 (`6c`) | B1 (`7c`) | B2 (`7c`) | A2 (`6c`) | A mean (`6c`) | B mean (`7c`) | Delta | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Prose (128 tok) | 29.30 | 29.14 | 30.26 | 29.11 | 29.20 | **29.70** | **+1.70%** | EXACT |
| Code (128 tok) | 17.24 | 29.31 | 33.59 | 28.07 | 22.65 | **31.45** | **+38.81%** | EXACT |
| Cold edit (160 tok) | 27.19 | 26.95 | 27.30 | 27.12 | 27.15 | 27.13 | -0.10% | EXACT |
| Warm edit (160 tok) | 67.81 | 69.05 | 66.75 | 64.82 | 66.32 | **67.90** | **+2.38%** | EXACT |

## 3. Qwen4-35B-A3B Alternating ABBA (`6t` Default vs `8t` All Cores) — Rejected

Qwen4 uses its independent `qwen4_thread_settings` path (unaffected by `cpu_pools.rs`). Although `8t` reached a `114.27 tok/s` warm-edit peak on `B1`, CPU 0 IRQ preemption on `B2` collapsed cold edit to `18.77 tok/s` and warm edit to `52.67 tok/s`, losing on every ABBA mean:

| Workload | A1 (`6t`) | B1 (`8t`) | B2 (`8t`) | A2 (`6t`) | A mean (`6t`) | B mean (`8t`) | Delta | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Prose | 34.83 | 30.88 | 33.68 | 35.18 | **35.00** | 32.28 | -7.78% | EXACT |
| Code | 36.30 | 36.78 | 27.62 | 34.31 | **35.31** | 32.20 | -8.80% | EXACT |
| Cold edit | 43.10 | 41.22 | 18.77 | 42.08 | **42.59** | 30.00 | -29.57% | EXACT |
| Warm edit | 76.92 | 114.27 | 52.67 | 91.55 | **84.23** | 83.47 | -0.91% | EXACT |

Qwen4 therefore stays at its `6t` default on 8-core Snapdragon X Plus.

## 4. `7c` Quiet Hexagon Prefill Check (MiniCPM5 Cold + Warm Edit)

| Mode | Cold prefill (tok/s) | Cold decode (tok/s) | Warm decode (tok/s) |
|---|---:|---:|---:|
| CPU prefill (`7c`) | 247.6 | 51.22 | 154.01 |
| Hexagon W8 (`:strict`, `7c`) | **601.2** | 46.53 | **165.90** |
| Hexagon W4A8 (`:fast`, `7c`) | **762.6** | **54.62** | 141.50 |
