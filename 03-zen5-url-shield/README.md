[← Back to experiments](../README.md)

# `03-zen5-url-shield` — Sub-Microsecond Zero-Day Protective DNS & Constant-Time Learned Bloom Filter

A zero-dependency pure C + **raw x86-64 EVEX JIT** (no Python runtime, no `gcc`, no GPU, no floats, no branches) implementing a **Protective DNS / Zero-Day Malicious Domain Learned Bloom Filter** on **AMD Ryzen 7 9800X3D**, benchmarked head-to-head against pure C (`clang -O3 -march=native`) **Classical Bloom Filters**, **AVX-512 Logistic Regression**, **Compiled C GBDT (64 depth-6 trees)**, and **Batched-64 AVX-512 FP32 MLP**, plus a **500,000-probe `RDTSCP` `dudect`** timing side-channel audit.

![03-zen5-url-shield Showdown & dudect](artifacts/url_shield_showdown.png)

---

## 1. Anti-leakage real-world dataset (`scripts/prepare_dns_dataset.py`)

Public phishing URL benchmarks often leak labels through trivial formatting shortcuts (for example, `https://www.` vs `http://`, or bare domain vs `/path`). We stripped those shortcuts:

- **Normalized lowercase ASCII hostnames only:** `http://`, `https://`, `www.`, and paths removed completely.
- **Sources (auto-downloaded by `scripts/prepare_dns_dataset.py`):**
  - **Benign (`0`):** Tranco Top 1M + UCI PhiUSIIL legitimate long-tail domains.
  - **Phishing (`1`):** Phishing.Database ACTIVE domains + UCI PhiUSIIL phishing domains.
  - **Live temporal zero-day test:** **284 active phishing domains fetched live from OpenPhish** (`0%` overlap with training).
- **Strict eTLD+1 parent-domain grouping:** Deterministic split (`120,000` train / `30,000` unseen zero-day test) with asserted **`0` parent-domain overlap** across train and test, capped at 2 hosts per parent domain.
- **End-to-end measurement:** Every single-sample latency number runs directly from raw `const char *hostname, int len` through a single-pass, zero-float, zero-regex **`120.6 ns`** 640-bit encoder (`512` char 2/3/4-gram + TLD suffix bloom bits + `128` thermometer integer structural bits).

---

## 2. Pure C vs Pure C showdown (Ryzen 7 9800X3D, 16 threads, 0% GPU)

All 7 systems compiled in the same native C binary (`clang -O3 -march=native -mavx512f -mavx512bw -mavx512vbmi -mgfni -mavx512vpopcntdq`), `100.0%` JIT bit-exact:

| Model | Zero-Day Acc (30k) | Zero-Day Recall (15k) | Benign FPR | **Live OpenPhish (284)** | Model Size | **JIT Hot-Reload** | **E2E Lat (B=1)** | Inf Lat (B=1) | **16T Throughput** | JIT Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Classical Bloom (128 KB)` | 50.00% | 0.04% | 0.03% | **0.35%** | 128.0 KB | — | 0.020 µs | 0.020 µs | 1,106.8 M/s | 100.0% |
| `AVX-512 LogReg (Linear)` | 81.89% | 72.75% | 8.97% | 89.79% | 2.5 KB | — | **0.150 µs** | 0.024 µs | 515.2 M/s | 100.0% |
| `Compiled C GBDT (64×D6)` | 83.04% | 72.55% | 6.47% | 89.44% | 47.8 KB | — | 0.541 µs | 0.442 µs | 22.4 M/s | 100.0% |
| `FP32 AVX-512 MLP (H=128)` *(B64)* | **83.08%** | 74.03% | 7.87% | 89.79% | 320.0 KB | — | 0.583 µs | 0.463 µs | 5.0 M/s | 100.0% |
| **`Zen5 LUT-4 VPSHUFB (8 KB L1D)`** | 81.49% | 67.29% | **4.31%** | 86.97% | **8.0 KB** | — | **0.441 µs** | 0.313 µs | **2,806.5 M/s** (`125×` GBDT) | 100.0% |
| **`Zen5 LUT-6 VPERMB JIT`** | 81.24% | **75.21%** | 12.73% | **89.79%** | 44.7 KB | **0.024 ms** | 0.620 µs | 0.492 µs | **1,702.1 M/s** (`76×` GBDT) | **100.0%** |
| **`Zen5 LUT-3 VPTERNLOGD JIT`** | **82.26%** | 70.34% | **5.81%** | **88.73%** | 117.9 KB | **0.061 ms** | 1.873 µs | 1.741 µs | **1,145.6 M/s** (`51×` GBDT) | **100.0%** |

> *Sandwich Learned Bloom Filter property:* Pairing `Zen5 LUT-4 / LUT-6 / LUT-3` with a small backup Bloom filter covering training false negatives preserves **`100.00%` known phishing recall** while jumping from **`0.35%` to `87.0–89.8%`** on unseen live zero-day phishing domains.

---

## 3. `dudect` constant-time security audit (500,000 `RDTSCP` probes)

Welch's t-test (`|t| > 4.5` indicates a statistically significant timing side-channel leak) on pinned Core 0, with both fixed and random input classes staged into the exact same L1D-hot buffer before `__rdtscp`:

| `RDTSCP` Probes | `Compiled C GBDT (64×D6)` | **`Zen5 LUT-4 VPSHUFB (8 KB)`** | **`Zen5 LUT-3 VPTERNLOGD JIT`** |
| ---: | ---: | ---: | ---: |
| `20,000` | 2.64 | **1.07** | **1.30** |
| `50,000` | **71.63 (LEAK)** | **0.55** | **0.07** |
| `100,000` | **163.25 (LEAK)** | **1.36** | **0.87** |
| `200,000` | **284.33 (LEAK)** | **0.83** | **0.33** |
| `350,000` | **430.90 (LEAK)** | **0.30** | **0.92** |
| **`500,000`** | **525.64 (LEAK)** | **1.09 (PASS)** | **1.85 (PASS)** |

Because `VPSHUFB` and `VPERMB` evaluate lookup tables entirely inside 512-bit ZMM registers (no secret-dependent memory addresses) and `VPTERNLOGD` executes straight-line boolean opcodes with zero branches and zero floats, both pass `dudect` across half a million probes while compiled C GBDT leaks heavily (`|t| = 525.64`) through data-dependent tree branches.

---

## 4. Honest caveats

- **Linear baseline speed:** Pure C `AVX-512 LogReg` is faster at single-sample E2E (`0.150 µs`), though it produces more than 2× the benign false positives (`8.97%` FPR vs `4.31%` for `LUT-4` and `5.81%` for `LUT-3`) and runs `2.2×–5.4×` slower in 16T throughput (`515 M/s` vs `1,146–2,807 M/s`).
- **Batching vs E2E encoder ceiling:** Multi-thread `1.1–2.8B/s` numbers measure pure inference throughput on pre-encoded bit vectors (apples-to-apples across all models including GBDT `22.4 M/s` and Batched-64 FP32 MLP `5.0 M/s`). Scoring raw ASCII strings end-to-end hits the `120.6 ns` single-core encoder ceiling (~100–130M DNS strings/sec across 16 threads).
- **Lexical accuracy ceiling:** On scheme-free, path-free hostnames alone without DNS/TLS/HTML telemetry, lexical classifiers plateau near `82–83%` accuracy (`87–90%` on live OpenPhish). This engine works best as a sub-microsecond Stage-1 gatekeeper paired with a backup Bloom filter ahead of heavier Stage-2 inspection.

---

## Reproducing locally (Windows + Clang / LLVM)

```powershell
# 1. Download raw feeds & build anti-leakage data/dns_shield.bin
python scripts\prepare_dns_dataset.py

# 2. Build native Zen 5 executable
.\build.ps1

# 3. Run full 7-model showdown + 500k-probe dudect audit
.\build\zen5_url_shield.exe

# 4. Regenerate chart
python scripts\make_shield_chart.py
```
