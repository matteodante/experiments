# Independent Adversarial Audit Report — `02-zen5-fpga`

- **Auditor:** Claude Opus 5.5 (`effort: xhigh`, independent compile & re-run with Clang 19.1.5 on the same AMD Ryzen 7 9800X3D + custom harnesses + `llvm-objdump` disassembly + real CUDA round-trip measurement on the RTX 5070 Ti)
- **Cross-Verified By:** Gemini 4 Neon (direct line-by-line inspection of `zen5_showdown.c`, `bench_isa.c`, and `difflogic_ca.c`)
- **Status:** **FAIL as originally framed** — **CONDITIONAL PASS** with the audited numbers and corrected copy below.

---

## 1. What Held Up Under Hostile Audit (Verified)
- **JIT & Windows x64 ABI:** `llvm-objdump` confirms LUT-3 emits 3,840 `vpternlogd` instructions, 0 RIP-relative loads, reads only inputs and scratch buffers, and never touches callee-saved `zmm6-15`.
- **LUT-3 Exactness:** 0 bit differences across all gates and `10,000 / 10,000` predictions match scalar reference.
- **Game of Life (`difflogic_ca.c`):** 0 differences vs scalar across full `4096×2160` × 200 steps on 16 threads; all 224 truth-table bits genuinely learned from random initialization (succeeds in 4/60 seeds, 8th trial in repo), compiled to `689` bytes (`28` gates / `98` x86 instructions).
- **No DCE:** Peak `VPTERNLOGD` loop intact.
- **JIT Compile Time:** Median `0.06–0.09 ms` (`150.4 KB` lives in L2, not L1I).

## 2. Critical Findings (Confirmed in Source Code)
1. **`1.01B img/s` excludes popcount & argmax (`zen5_showdown.c:1350-1356`):** The timed loop only runs the gate kernel over the same 512 prepacked samples; popcount + argmax are only in verification (`:1576-1588`).
   - Measured with popcount + argmax across all 10k test images (prepacked): **`858–915 M img/s`** (16T).
   - Measured streaming inputs from DRAM: **`300–313 M img/s`**.
2. **`642× vs FP32 AVX-512` is not a fair baseline (`zen5_showdown.c:1281-1320`):** The FP32 MLP only uses 4 accumulators with no blocking (~24% FMA peak) and compares `98.27%` (`H=256`) against `94.93%` (`LUT-3`). Against a properly blocked FP32 MLP:
   - `H=256` (`98.27%`): `5.66 M/s` -> `~155×`
   - `H=24` (`96.19%`): `61 M/s` -> `~14×`
   - `H=12` (`94.72%`, accuracy-matched): `127 M/s` -> **`~7×`**
3. **`16.7× faster than even dispatching a kernel to an RTX 5070 Ti (23.6 µs)` is false:** A real empty CUDA kernel round-trip on the same RTX 5070 Ti takes **`5.2 µs`** median (`6.1 µs` with sync). `23.59 µs` was Vulkan RT inference of a different model (`01-rt-polytope`, `92.86%`).
4. **A float MLP beats `LUT-4` at Batch=1:** With the repo's own trainer/evaluator, `H=64` hits **`97.78%` in `1.07 µs`** (from pre-converted floats) vs `LUT-4` **`97.57%` in `1.42 µs`** (`1.46 µs` from raw pixels). Also, `LUT-4` (`1.41 µs`) is scalar C (`:1106-1114`, `:1424`), NOT JIT and NOT `VPSHUFB`.
5. **`ITLB wall` at 64 MB is the wrong root cause (`bench_isa.c:329-333`):** Sweep B only ran 1 warmup + 8 reps; `8.8 GB/s` at 64 MB was a warmup transient (`17–30 GB/s` noisy steady-state; real drop occurs near L3 capacity at `80–88 MB`). `VPERMB` table streaming actually reaches `120–136 GB/s` (1T) and `708–753 GB/s` (16T) on an idle machine.

## 3. Major / Minor Corrections
- `"21/21 100% bit-exact"`: 6 of 21 rows hardcoded `100.0` (`:1602`, `:1654`); the other 15 check argmax match.
- `difflogic_ca.c`: wiring of the 28-gate DAG is hand-authored (`:105-137`); only the 224 truth-table bits are learned; 4K 16T median FPS is `~18,036 FPS` (`14.3k–18.7k`), and hand-written AVX-512 achieves `~19,226 FPS` on **1 thread**.
- AMD Zen 5 L1D is **48 KB** (verified via CPUID), not 32 KB; `"~780,000× vs gcc"` has no benchmark measurement in the repo.
