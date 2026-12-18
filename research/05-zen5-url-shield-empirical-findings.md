# Empirical Findings — `03-zen5-url-shield` Protective DNS & Constant-Time Audit

**Date:** 2026-12-18  
**Hardware:** AMD Ryzen 7 9800X3D (Zen 5, 8C/16T, 32 KB L1I / 48 KB L1D, 1 MB L2/core, 96 MB 3D V-Cache, AVX-512 + GFNI + VBMI + VPOPCNTDQ)  
**Compiler:** Clang 19 (`-O3 -march=native -mavx512f -mavx512bw -mavx512vbmi -mgfni -mavx512vpopcntdq`)  
**Codebase:** [`03-zen5-url-shield/`](../03-zen5-url-shield/)

---

## 1. Motivation: Why Learned Bloom Filters Rarely Ship in Production

Classical Bloom, XOR, and Ribbon filters run in tens of nanoseconds in DNS resolvers, proxies, and browsers, but they have zero generalization on newly registered phishing domains (zero-day recall ≈ `0%`). Learned Bloom Filters (Kraska et al.) solve zero-day recall in papers, yet rarely deploy inline for four engineering reasons:

1. **Inference latency gap:** Tree ensembles and float MLPs typically cost tens to hundreds of microseconds once feature extraction and runtime wrappers are counted.
2. **Tail latency & side channels:** Data-dependent `if/else` branches and cache misses in tree ensembles cause p99 jitter and leak input structure through execution timing.
3. **Runtime footprint:** Linking Python/ONNX/XGBoost runtimes inside a C DNS resolver or proxy adds megabytes of dependencies.
4. **Update latency:** Recompiling static C exports (like classic DiffLogic / DWN `gcc -O3` pipelines) takes seconds to minutes when phishing waves rotate.

`03-zen5-url-shield` tests whether the raw x86-64 EVEX JIT from `02-zen5-fpga` addresses all four constraints in pure C against fair native C baselines on real domains.

---

## 2. Anti-Leakage Dataset Discipline

Public phishing URL datasets frequently allow trivial classifiers to score >98% by exploiting formatting artifacts (`https://www.` on benign vs `http://` or long URL paths on phishing). To measure honest lexical generalization:

- **Input normalization:** Strip scheme (`http://`, `https://`), `www.`, ports, queries, and paths. Keep only lowercase printable ASCII hostnames (`4..120` chars).
- **Parent-domain isolation:** Group every host by eTLD+1 (accounting for multi-part TLDs and free hosting suffixes such as `pages.dev`, `web.app`, `github.io`, `duckdns.org`) and cap at 2 hosts per parent.
- **Deterministic disjoint split:** Hash each parent domain with BLAKE2b so **zero** parent domains cross between the `120,000` train set (`60k` benign / `60k` phishing) and the `30,000` unseen test set (`15k` / `15k`), verified by assertion.
- **Temporal zero-day holdout:** Hold out `284` active phishing domains fetched live from OpenPhish (`0` parent overlap with training).

---

## 3. Pure C vs Pure C Findings

All 7 engines compile into one native C binary and share the same `120.58 ns` zero-regex, zero-float single-pass ASCII encoder (640 bits: 512 hashed char 2/3/4-gram + TLD suffix bits, 128 thermometer integer structural features).

| Model | Zero-Day Acc (30k) | Benign FPR | Live OpenPhish (284) | Model Size | Hot-Reload JIT | E2E B=1 | 16T Pure Inf |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical Blocked Bloom | 50.00% | 0.03% | 0.35% | 128.0 KB | — | 0.020 µs | 1,106.8 M/s |
| AVX-512 LogReg (Linear) | 81.89% | 8.97% | 89.79% | 2.5 KB | — | 0.150 µs | 515.2 M/s |
| Compiled C GBDT (64×D6) | 83.04% | 6.47% | 89.44% | 47.8 KB | — | 0.541 µs | 22.4 M/s |
| FP32 AVX-512 MLP (H=128) | 83.08% | 7.87% | 89.79% | 320.0 KB | — | 0.583 µs | 5.0 M/s |
| **Zen5 LUT-4 VPSHUFB** | 81.49% | **4.31%** | 86.97% | **8.0 KB** | — | **0.441 µs** | **2,806.5 M/s** |
| **Zen5 LUT-6 VPERMB JIT** | 81.24% | 12.73% | **89.79%** | 44.7 KB | **0.024 ms** | 0.620 µs | **1,702.1 M/s** |
| **Zen5 LUT-3 VPTERNLOGD JIT** | 82.26% | **5.81%** | 88.73% | 117.9 KB | **0.061 ms** | 1.873 µs | **1,145.6 M/s** |

### Key takeaways
1. **L1D-resident non-linear filtering:** `Zen5 LUT-4 VPSHUFB` fits in `8.0 KB` (25% of a single Zen 5 L1D cache), beats Compiled C GBDT on single-sample E2E latency (`0.441 µs` vs `0.541 µs`), cuts benign false positives by a third (`4.31%` vs `6.47%` for GBDT and `8.97%` for LogReg), and runs **`125.4×`** faster in 16-thread batched throughput (`2,806.5` vs `22.4 M/s`).
2. **Sub-millisecond hot-reload:** `Zen5 LUT-6 VPERMB JIT` compiles into native AVX-512 machine code in **`0.024 ms`** (`24 µs`), and `LUT-3 VPTERNLOGD JIT` compiles in **`0.061 ms`**, allowing live rule refreshes without process restarts or external compilers.
3. **Honest encoder & linear tradeoffs:** Pure C AVX-512 LogReg still wins single-sample E2E latency (`0.150 µs`) when `8.97%` FPR is acceptable, and full raw-string 16T throughput is bounded by the `120.6 ns` single-core string encoder (~100–130M strings/sec across 16T).

---

## 4. `dudect` Constant-Time Side-Channel Audit

We ran a standard Welch's t-test (`|t| > 4.5` flags timing leakage) up to `500,000` `RDTSCP` probes on pinned Core 0, staging fixed-class and random-class inputs into the exact same L1D-hot buffer prior to timing:

| Probes | Compiled C GBDT | Zen5 LUT-4 VPSHUFB | Zen5 LUT-3 VPTERNLOGD JIT |
| ---: | ---: | ---: | ---: |
| 20,000 | 2.64 | 1.07 | 1.30 |
| 50,000 | **71.63** | 0.55 | 0.07 |
| 100,000 | **163.25** | 1.36 | 0.87 |
| 200,000 | **284.33** | 0.83 | 0.33 |
| 350,000 | **430.90** | 0.30 | 0.92 |
| 500,000 | **525.64** | **1.09** | **1.85** |

### Why this holds on real silicon
- **Compiled C GBDT** traverses 64 depth-6 trees via conditional branches and secret-dependent node indices, causing measurable branch-predictor and cache-line divergence by 50k probes (`|t| = 71.63 → 525.64`).
- **Zen5 LUT-4 (`VPSHUFB`)** and **Zen5 LUT-3 (`VPTERNLOGD`)** perform zero data-dependent branches, zero floating-point operations (avoiding IEEE-754 subnormal timing), and zero secret-indexed memory loads (`VPSHUFB` indexes 16-byte tables entirely inside ZMM registers). Both stay flat below the `4.5` threshold across all 500,000 probes (`482×` lower `|t|` than GBDT).

---

## 5. Architectural Role in Production

On hostname strings alone, lexical classifiers top out around `82–83%` zero-day accuracy (`87–90%` on live OpenPhish). Rather than replacing full TLS/HTML/reputation inspection, a Sandwich Learned Bloom Filter (`Zen5 LUT-4` + backup Bloom filter for training false negatives) fits cleanly as a **sub-microsecond, zero-dependency, constant-time Stage-1 gatekeeper** in front of heavier Stage-2 analysis.
