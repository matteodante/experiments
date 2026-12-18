# Independent Adversarial Audit Report — `04-catjit`

- **Auditor:** Claude Opus 5.5 (`effort: xhigh`, zero shared parent context, independent retraining + official CatBoost 1.2.10 C API benchmark + 838 random-model fuzz suite + 5M-probe `dudect` audit)
- **Cross-Verified By:** Gemini 4 Neon (line-by-line check of `catjit.h`, `catjit_bench.c`, Intel SDM, Zen 5 L1D specs, and `arXiv:2211.00391`)
- **Status:** **FAIL (pre-fix)** — preserved verbatim here as an honest engineering record before deciding whether to harden and publish.

---

## 1. What Held Up Under Hostile Audit (Verified)
- **Raw EVEX Encoding & Windows x64 ABI:** 100% valid disassembly; touches only volatile `zmm0-5` and `zmm16-31` (zero callee-saved `XMM6-15` corruption); zero data-dependent branches or addresses in emitted kernels.
- **Correctness Inside Tested Spec:** 838 random models tested (`D=6/7/8`, `T=1..258`, `D=4` with `T % 16 == 0`, plus `NaN`, `±inf`, exact threshold equality) — **0 errors**.
- **Subnormal & NaN Timing:** Zero timing shift (`553` / `551` / `553` cycles).
- **`CatJIT` Batch=1 (`catjit_predict_1`) Constant-Time:** Flat across **5,000,000 `dudect` probes** (both hot and flush, max `|t| = 2.67`).
- **Headline Silicon Numbers Reproduced:** `117 ns` Batch=1 (D=6) and `1.61 B/s` (D=4, native-u8, 16T) reproduced on the same 9800X3D.

## 2. True Apples-to-Apples vs Official CatBoost 1.2.10 C API (Measured by Auditor)
Our initial benchmark compared `CatJIT` against Python `cb.predict()` (which carries Python/NumPy overhead) and a scalar C loop (`eval_catboost_c_f64_1`). Measuring directly against the **official CatBoost 1.2.10 C API**:

| Metric (CreditCard Fraud, 256 trees) | D=4 | D=6 | D=7 | D=8 |
|---|---:|---:|---:|---:|
| Official CatBoost C API — Batch=1 | 1,031 ns | 1,291 ns | 1,401 ns | 1,597 ns |
| **`CatJIT` Batch=1 Speedup vs Official C API** | **15.3×** | **11.0×** | **9.8×** | **4.7×** |
| Official CatBoost C API — 16T Row-Major | 85.1 M/s | 71.4 M/s | 67.4 M/s | 56.2 M/s |
| `CatJIT` — 16T Row-Major (same input!) | 336 M/s | 319 M/s | 302 M/s | 260 M/s |
| **`CatJIT` 16T Row-Major Speedup vs Official C API** | **4.0×** | **4.5×** | **4.5×** | **4.6×** |

- **Understated before:** Batch=1 speedup is **`11.0×`** vs official CatBoost C API (not `5×`), and true FP32 SoA speedup vs un-DCE'd AVX-512 `VGATHER` is **`3.4–5.9×`** (our `catjit_bench.c:278` only summed `out64[0]`, letting Clang DCE 3 of 4 gathers!).
- **Overstated before:** `"71–125× vs official CatBoost"` compared pre-binned `uint8` SoA against Python; true apples-to-apples row-major speedup vs official C API is **`4.0–4.6×`**.
- **JIT vs C Intrinsics:** At Batch=1 (`116.6 ns` vs `117.4 ns`) and 1T (`0.84–1.02×`), plain C AVX-512 intrinsics using the exact same `int8` `VPERMB` layout match the raw EVEX JIT; the JIT only adds a `+18–37%` edge at 16T.

## 3. Critical Bugs & Methodological Flaws Found (Confirmed in Code)
1. **C1 — `"All 6 models bit-exact"` is false:** `int8` leaf quantization introduces up to `0.040–0.056` margin error and flips `184` (D=6) and `198` (D=7) out of `116,160` binary decisions on Covertype (only the FP64 parser, B1-vs-B64, and u8-vs-FP32 splits were bit-exact).
2. **C3 — `dudect` "co-tenant" test is invalid (`catjit_bench.c:373-434`):**
   - `clip` was calibrated *without* `clflush` and then applied *with* `clflush`, silently dropping up to 99.7% of samples on `CatJIT D=6`.
   - `leaf_f64` came from unaligned `calloc`, making D=6 results allocator-offset dependent (`|t| = 1.16..119`).
   - Calling `clflush` from the victim process is simulated self-eviction (`Evict+Time`), not a real co-tenant attack.
   - Real hot-cache `leaf[idx]` timing shift is real (`~5–10` cycles out of `~3,000`, single-probe attacker AUC `0.44–0.58`), NOT a practical 1-shot fraud oracle, and calling oblivious-tree constant-time a "myth" was a strawman.
3. **C4 — Crashes / silent wrong outputs on untested real CatBoost models (`catjit.h`):**
   - `D=4, T=1000` (CatBoost default): silent wrong predictions (mismatch between `:917` and `:992`).
   - `D=4, T=100`: access violation (`:935` indexes `leaves_b1` with stride 64 B instead of packed 16 B).
   - `F > 64`: buffer overflow on `n_borders[64]` (`:497`, `:738`).
   - Categoricals, multiclass, `nan_mode=Max`: no explicit rejection -> silent wrong predictions.
   - `border_count > 255`: NULL dereference on `fn_b64_u8` in `catjit_predict_64_fp32_fast` (`:1030`).
   - `> 258` trees in a bucket: potential `int16` accumulator wrap (`:706`).
4. **M1 / M5 / M6 / Minor:**
   - `0.027 ms` is only in-memory u8 JIT emission; end-to-end `.json` parse + compile is **`3.8 ms`** (D=6) / **`9.6 ms`** (D=8).
   - **Prior art to cite:** Mironov & Khuziev (*arXiv:2211.00391*, §8.2–8.3) already load all D=6 CatBoost leaves into AVX-512 registers (FP16) and select via vector permute; Ohrimenko et al. (USENIX Security 2016) & Secure XGBoost already explored data-oblivious trees.
   - AMD Zen 5 (9800X3D) has **48 KB L1D** (not 32 KB); `0x01`/`0x0E` in `VCMPPS` are `_OS` (signaling) rather than `_OQ` (`0x11`/`0x1E`); `strtod` is locale-dependent (breaks under `it-IT`); DRAM out-of-L3 throughput drops from `1,110 -> 939 M/s` (u8 D=4) and `625 -> 389 M/s` (FP32 SoA).
