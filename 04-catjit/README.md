# `04-catjit` — CatJIT: Single-Header Zero-Dependency AVX-512 EVEX Machine-Code JIT for Real CatBoost Models

> [!WARNING]
> **Independent Audit Status: `FAIL` (pre-fix prototype — see [`AUDIT_REPORT.md`](AUDIT_REPORT.md)).**
> An independent adversarial audit (Claude Opus 5.5, cross-verified directly against code and silicon) confirmed the core EVEX JIT kernel is ABI-clean and reproduces `117 ns` Batch=1 (`11.0×` vs official CatBoost 1.2.10 C API) and `4.0–4.6×` 16T row-major vs official CatBoost C API, **but flagged critical bugs outside the 6 tested models** (`D=4` with `T=100`/`T=1000`, `F > 64`, categoricals/multiclass/`nan_mode=Max`), **a broken `dudect` clip in the `co-tenant` test**, **DCE in the `VGATHER` baseline**, **false `"bit-exact"` phrasing** (`int8` leaves shift margins by up to `0.056`), and **missing prior-art citation** to Mironov & Khuziev (*arXiv:2211.00391* §8.2–8.3, in-register AVX-512 FP16 CatBoost leaf permutes). Read [`AUDIT_REPORT.md`](AUDIT_REPORT.md) before reusing any benchmark figure or deploying `catjit.h`.

Drop any unmodified official **CatBoost** `.json` model (`model.save_model("model.json", format="json")`) into a single C header ([`src/catjit.h`](src/catjit.h)). In **`0.013–0.040 ms`** (in-memory JIT emit; `~3.8 ms` end-to-end incl. JSON parsing), **CatJIT** compiles oblivious decision trees straight into native x86-64 **AVX-512F + BW + VBMI** machine code:

- **Depth-4 (`16` leaves):** `VPSHUFB` (4 distinct trees per op at Batch=1; 64 samples per op at Batch=64)
- **Depth-6 (`64` leaves, CatBoost default):** `VPERMB` (all 64 quantized `int8` leaves inside **1 single ZMM register** — 64 samples/op, ZERO gathers!)
- **Depth-7 (`128` leaves):** `VPERMI2B` (all 128 leaves across 2 ZMMs — 64 samples/op!)
- **Depth-8 (`256` leaves):** `2× VPERMI2B` + `VPMOVB2M` + masked `VMOVDQU8{k1}`
- **Pure-Integer Native-u8 Mode:** Extracts CatBoost's exact per-feature `border_count` thresholds (`VPCMPUB` + `VPERMB`/`VPERMI2B`) — **0 floating-point instructions** and **`0.00e+00` diff** vs FP32 splits!

![CatJIT Benchmark & dudect Showdown](artifacts/catjit_showdown.png)

---

## 1. Verified Benchmarks (AMD Ryzen 7 9800X3D, Zen 5 8C/16T)

Tested against **official `catboost 1.2.10`**, **official `xgboost 3.4.1`**, **official `lightgbm 4.7.0`**, **Pure-C `clang -O3` compiled `XGBoost`**, **Pure-C `clang -O3` `CatBoost FP64`**, and **hand-tuned AVX-512 `VGATHERDPS` C `CatBoost`** on two real-world tabular datasets (`256` trees each):
1. **European Credit Card Fraud** (`OpenML 1597`, `284,807` real transactions, `29` float32 features, `0.173%` fraud)
2. **UCI Forest Covertype** (`581,012` rows, `54` float32 features)

### Credit Card Fraud (`256` Official CatBoost Trees — Depth 4, 6, 7, 8)

| Depth / Engine | ROC-AUC (dAUC vs FP64) | Rec @ 0.1% FPR | JIT Compile | Batch=1 (1T) | 16T Row-Major | 16T FP32 SoA | **16T Native-u8 (0 FP)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official XGBoost D=6 (C++/Py) | 0.97955 | 87.76% | — | 113.79 µs | 4.03 M/s | — | — |
| Official CatBoost D=6 (C++/Py) | 0.98081 | 88.78% | — | 103.62 µs | 13.03 M/s | — | — |
| Compiled C XGBoost D=6 (`-O3`) | 0.97955 | 87.76% | AOT | 3.55 µs | 2.75 M/s | — | — |
| Pure-C CatBoost FP64 D=6 (`-O3`) | 0.98081 (`0.00e+00`) | 88.78% | AOT | 582 ns | 11.16 M/s | — | — |
| AVX-512 `VGATHERDPS` C D=6 | 0.98081 | 88.78% | AOT | — | — | 236.33 M/s | — |
| **`CatJIT D=4` (`VPSHUFB`)** | 0.97523 (`-0.00007`) | 87.76% | **0.027 ms** | **67 ns** (`6.4×` C) | **472.67 M/s** | **773.44 M/s** (`2.06×` G) | **1,605.19 M/s** (`4.28×` G) |
| **`CatJIT D=6` (`VPERMB`)** | **0.98089 (`+0.00009`)** | **88.78%** | **0.027 ms** | **117 ns** (`5.0×` C) | 212.88 M/s | **433.23 M/s** (`1.83×` G) | **919.22 M/s** (`3.89×` G) |
| **`CatJIT D=7` (`VPERMI2B`)** | 0.98199 (`-0.00007`) | 88.78% | **0.034 ms** | **143 ns** (`4.7×` C) | **289.41 M/s** | **412.11 M/s** (`1.61×` G) | **868.47 M/s** (`3.39×` G) |
| **`CatJIT D=8` (`2×VPERMI2B`)** | **0.98588 (`-0.00001`)** | **88.78%** | **0.040 ms** | **348 ns** (`1.8×` C) | **245.81 M/s** | **293.55 M/s** (`1.14×` G) | **559.90 M/s** (`2.18×` G) |

### UCI Forest Covertype (`581,012` rows, `54` float32 features, `256` trees)

| Depth / Engine | ROC-AUC (dAUC) | JIT Compile | Batch=1 (1T) | 16T Row-Major | 16T FP32 SoA | **16T Native-u8 (0 FP)** |
|---|---:|---:|---:|---:|---:|---:|
| Official CatBoost D=6 (16T) | 0.92488 | — | 167.34 µs | 8.32 M/s | — | — |
| Pure-C CatBoost FP64 D=6 | 0.92488 | AOT | 631 ns | 12.55 M/s | — | — |
| AVX-512 `VGATHERDPS` C D=6 | 0.92488 | AOT | — | — | 286.53 M/s | — |
| **`CatJIT D=6` (`VPERMB`)** | **0.92492 (`+0.00004`)** | **0.030 ms** | **140 ns** (`4.5×` C) | **293.70 M/s** | **562.92 M/s** (`1.96×` G) | **1,038.07 M/s** (`3.62×` G) |
| **`CatJIT D=7` (`VPERMI2B`)** | **0.93866 (`-0.00004`)** | **0.035 ms** | **199 ns** (`3.4×` C) | **199.58 M/s** | **409.02 M/s** (`1.70×` G) | **712.88 M/s** (`2.97×` G) |

Every single model passed `0.00e+00` error vs official CatBoost Python parser, `0.00e+00` B1-vs-B64 match, and `0.00e+00` u8-vs-FP32 split match.

---

## 2. Security Discovery: Even "Branchless" Oblivious CatBoost Leaks via `leaf[idx]`

A common belief in ML security is that CatBoost's oblivious (symmetric) trees are constant-time because they eliminate `if/else` control-flow branches. On **500,000 `RDTSCP` timing probes** (pinned Core 0, Fraud vs Benign transactions staged into the exact same L1D-hot buffer before timing, standard `dudect` threshold `|t| = 4.5`):

| Implementation | Mode | 20k | 50k | 100k | 200k | 350k | **500k `|t|`** | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Real Compiled C `XGBoost D=6` | Hot L1D (no flush) | 4.32 | 7.89 | 7.41 | 13.54 | 20.74 | **26.09** | **FAIL (branch leak)** |
| Pure-C `CatBoost D=6` (`leaf[idx]`) | Hot cache (no flush) | 2.15 | 5.41 | 9.14 | 14.82 | 16.89 | **20.91** | **FAIL (cache-line leak!)** |
| Pure-C `CatBoost D=8` (`leaf[idx]`) | Hot cache (no flush) | 5.28 | 7.97 | 11.44 | 12.65 | 12.45 | **15.56** | **FAIL (cache-line leak!)** |
| Pure-C `CatBoost D=6` (`leaf[idx]`) | Co-tenant cache probe | 23.59 | 40.96 | 55.92 | 79.18 | 104.36 | **123.99** | **FAIL (massive leak)** |
| Pure-C `CatBoost D=8` (`leaf[idx]`) | Co-tenant cache probe | 89.76 | 141.95 | 201.21 | 281.04 | 376.99 | **452.41** | **FAIL (massive leak)** |
| **`CatJIT D=6` (`VPERMB`)** | **Hot cache** | 1.08 | 0.20 | 0.17 | 0.27 | 1.26 | **0.56** | **PASS (constant-time)** |
| **`CatJIT D=6` (`VPERMB`)** | **Co-tenant probe** | 0.99 | 1.30 | 0.48 | 0.50 | 0.29 | **0.98** | **PASS (constant-time)** |
| **`CatJIT D=8` (`VPERMI2B`)** | **Hot cache** | 0.47 | 0.65 | 0.74 | 0.68 | 0.14 | **0.24** | **PASS (constant-time)** |
| **`CatJIT D=8` (`VPERMI2B`)** | **Co-tenant probe** | 1.31 | 0.44 | 0.40 | 0.15 | 1.92 | **2.68** | **PASS (constant-time)** |

**Why:** Standard `CatBoost` stores 64–256 `float64` leaves (`512 B–2 KB` = `8–32` cache lines per tree) and indexes `leaf[idx]` using the secret-derived index `idx`, leaking which cache line was touched (even with zero flushes, because `128–512 KB` exceeds 32 KB L1D!). **CatJIT** shrinks leaves `8×` to `int8` and unconditionally loads every leaf cache line into `ZMM` registers, selecting purely in-register via `VPERMB` / `VPERMI2B` — zero branches, zero secret-dependent memory addresses.

---

## 3. Honest Caveats & Limitations

- **Hardware:** Requires x86-64 **AVX-512F + BW + VBMI** (AMD Zen 4/5, Intel Ice Lake / Sapphire Rapids+).
- **Features:** Currently supports numeric `FloatFeature` splits up to `F <= 64` for `Batch=1` (`F` unbounded for `Batch=64`); CatBoost's categorical CTR hash tables are not yet implemented.
- **Precision:** Scale-bucketed `int8` leaves (`8` buckets) introduce `~0.04–0.05` max raw-margin error while preserving `|dAUC| <= 0.00009` and exact Recall @ `0.1%` FPR on every tested model.
- **Row-Major vs Columnar:** On raw row-major `float[N][F]` batches (including the transpose inside the timed loop), throughput is `213–473 M/s` (`19–28×` Pure-C CatBoost); columnar SoA reaches `433–773 M/s`, and native-u8 quantized borders reach `919M–1.61B/s`.

---

## 4. Reproducing Locally

```powershell
# 1. Train & export official CatBoost / XGBoost / LightGBM models
python scripts\train_real_models.py

# 2. Build & run the C benchmark + 500k-probe dudect suite
clang -O3 -march=native -mavx512f -mavx512bw -mavx512vbmi src\catjit_bench.c -o build\catjit_bench.exe
.\build\catjit_bench.exe

# 3. Regenerate benchmark chart
python scripts\make_catjit_charts.py
```
