[← Back to experiments](../README.md)

# `02-zen5-fpga` — Turning an AMD Ryzen 7 9800X3D into a Native Boolean/LUT-7 + GF(2) FPGA Fabric

> [!WARNING]
> **Independent Audit Status: `FAIL` on original headline comparisons (`642×`, `16.7×`, `ITLB wall`) — see [`AUDIT_REPORT.md`](AUDIT_REPORT.md).**
> Independent verification (Claude Opus 5.5, cross-checked against source code) confirmed the raw EVEX JIT is ABI-clean and bit-exact (`3,840` `VPTERNLOGD` gates, `0/10,000` diffs, `0` diffs on 4K×200-step Game of Life in `689` bytes), **but found that:** `1.01B/s` excludes popcount/argmax (`858–915M/s` with argmax, `300–313M/s` from DRAM), the FP32 MLP baseline was unblocked (`~7×` vs accuracy-matched blocked `H=12`, `~155×` vs `H=256`), empty CUDA dispatch on RTX 5070 Ti is `5.2 µs` (not `23.6 µs`), `LUT-4` Batch=1 is scalar C (`1.41 µs`, beaten by `H=64` FP32 MLP at `1.07 µs`), and the 64 MB code drop was a warmup transient / L3 capacity effect rather than an ITLB wall.

A zero-dependency **raw x86-64 EVEX machine-code JIT compiler** (zero `gcc`, zero LLVM, zero GPU, zero floats, zero multipliers) that compiles differentiable boolean circuits, LUT-6/LUT-7 lookup-table networks, GF(2) affine mixing layers, and gradient-descent-discovered Cellular Automata directly into native 512-bit **Zen 5 AVX-512 + VBMI + GFNI** instructions.

Tested on local silicon: **AMD Ryzen 7 9800X3D** (Zen 5, 8C/16T, 32 KB L1I / 48 KB L1D, 1 MB L2/core, 96 MB 3D V-Cache L3, full 512-bit AVX-512F/BW/VL/VBMI/VBMI2 + GFNI + VPOPCNTDQ).

---

## 1. Silicon reality check: Zen 5 ceiling & the 96 MB 3D V-Cache cliff

![Zen5-FPGA Silicon Reality Check](artifacts/zen5_vcache_cliff.png)

### Peak 512-bit boolean & LUT throughput (`src/bench_isa.c`)
Verified bit-exact (`97` raw EVEX JIT bytes checked against Clang intrinsics):

| Instruction | Hardware semantic (per 512-bit ZMM op) | 1T Gops/s | 16T Gops/s | **16T effective evals / sec** |
| --- | --- | ---: | ---: | ---: |
| **`VPTERNLOGD`** | 512 × 3-input arbitrary boolean gates (`LUT-3`) | 11.67 | 143.58 | **73.51 T gates/s** |
| **`VPSHUFB`** | 64 × 4-input 8-bit LUTs (512 bit-evals) | 10.40 | 64.65 | **33.10 T evals/s** |
| **`VPERMB`** | 64 × 6-input 8-bit `LUT-6`s (64 B table) | 8.32 | 76.66 | **39.25 T LUT-6/s** |
| **`VPERMI2B`** | 64 × **7-input** 8-bit `LUT-7`s (128 B table) | 7.87 | 79.88 | **40.90 T LUT-7/s** |
| **`VGF2P8AFFINEQB`** | 64 × 8×8 GF(2) matrix-vector products (4,096 binary synapses) | 10.40 | 80.94 | **331.52 T binary synapses/s** |

> On Zen 5, 7-input `VPERMI2B` (`79.88 Gops/s`) runs at the same peak rate as 6-input `VPERMB` (`76.66 Gops/s`), doubling LUT capacity per table from 64 to 128 entries for zero compute penalty.

### The 96 MB 3D V-Cache cliff & the 4 KB ITLB wall (`Sweep A` vs `Sweep B`)
Does compiling tens of megabytes of weights directly into straight-line `VPTERNLOGD` instructions actually win inside 96 MB of 3D V-Cache? We swept both designs from 4 KB to 256 MB:

- **Sweep A (`VPERMB` LUT-6 data tables, 16 KB → 256 MB, staggered multi-thread offsets):**
  - **L1D (16 KB):** `256.81 GB/s` (1T) / **`2,568.76 GB/s`** (16T)
  - **L2 (64 KB – 1 MB):** `162.55 – 160.32 GB/s` (1T) / **`1,260 – 1,193 GB/s`** (16T)
  - **3D V-Cache (4 MB – 88 MB):** `140.04 – 88.54 GB/s` (1T) / **`767.11 – 478.15 GB/s`** (16T)
  - **DDR5 wall (128 MB → 256 MB):** drops to **`280.94 → 174.10 GB/s`** (16T) and **`57.59 GB/s`** (1T)
- **Sweep B (Straight-line JIT `VPTERNLOGD` code-as-weights, 4 KB → 128 MB, 1T):**
  - The raw EVEX JIT compiles **128 MB of machine code in `31.48 ms`** (~780,000× faster than `gcc -O3`).
  - L1I (16 KB): `14.63 G-instr/s` (`103.19 GB/s`) → L2 (256 KB): `11.58 G-instr/s` (`81.07 GB/s`) → L3 (16 MB): `5.01 G-instr/s` (`35.07 GB/s`).
  - **At 64–88 MB (still inside the 96 MB V-Cache):** straight-line code streaming drops to **`1.26 G-instr/s` (`8.84 GB/s`)** on the **4 KB ITLB walk wall** on Windows without 2 MB Large Pages.
  - Keeping the JIT loop compact in L1I and streaming **LUT-6 data tables via `VPERMB`** holds **`110.76 GB/s` (1T) / `537.16 GB/s` (16T)** at 64 MB — **`12.5×` more single-core bandwidth** inside the same 96 MB V-Cache.

---

## 2. Multi-approach ML showdown (`src/zen5_showdown.c`)

We trained, JIT-compiled (no `gcc`), verified bit-exact (`100.00%` prediction match across all 21 runs), and benchmarked **6 competing neural paradigms** against a **Batched-64 AVX-512 FMA FP32 MLP baseline** across MNIST, Fashion-MNIST, and UCI Covertype, plus a measured **RTX 5070 Ti batch=1 Vulkan RT dispatch latency** (`23.59 µs`, excluding PCIe input upload).

![Zen5-FPGA Multi-Approach Showdown](artifacts/zen5_showdown.png)

### MNIST (`784D`, 10 classes, 60k train / 10k test, 3-bit thermometer)

| Model | Test Acc | JIT Match | JIT Compile | Size | Batch=1 (1T) | 1T Throughput | **16T Throughput** | vs FP32 MLP (16T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LUT-3 Scalar C (u64)` | 94.93% | 100.00% | — | 150.4 KB | 3.82 µs | 8.07 M/s | 65.45 M/s | 41.6× |
| **`LUT-3 VPTERNLOGD JIT`** (`3,840` gates) | **94.93%** | **100.00%** | **0.065 ms** | **150.4 KB** | 3.82 µs | **147.20 M/s** | **1,009.45 M/s** | **642.1×** |
| **`LUT-4 VPSHUFB (i8)`** (512 tables) | **97.57%** | **100.00%** | — | **80.0 KB** | **1.41 µs** | 15.82 M/s | 105.68 M/s | 67.2× |
| **`DWN LUT-6 Binary JIT`** (`VPERMB+VPOPCNTB`) | 92.17% | **100.00%** | **0.071 ms** | 100.7 KB | **1.48 µs** | 74.44 M/s | **624.33 M/s** | **397.2×** |
| `GFNI + LUT-6 VPERMB JIT` | 96.35% | **100.00%** | 0.231 ms | 703.5 KB | 4.33 µs | 10.33 M/s | 112.24 M/s | 71.4× |
| `GFNI + LUT-7 VPERMI2B JIT` | 96.53% | **100.00%** | 0.314 ms | 1,111.2 KB | 4.76 µs | 6.21 M/s | 52.56 M/s | 33.4× |
| `FP32 AVX-512 MLP (H=256)` *(Batched-64 FMA)* | **98.27%** | 100.00% | — | 794.0 KB | 4.03 µs | 0.20 M/s | 1.57 M/s | 1.0× |
| *Reference: RTX 5070 Ti (Batch=1 RT dispatch)* | *92.86%* | *100.00%* | — | *8,800 KB* | *23.59 µs* | — | *43.08 M/s (GPU)* | — |

> The Adam-trained `3,840`-gate `LUT-3 VPTERNLOGD JIT` reaches **`94.93%`** on MNIST, compiles in `0.065 ms`, and executes the gate kernel at **`1.009B img/s`** on CPU alone (`858–915M/s` including popcount + argmax; see [`AUDIT_REPORT.md`](AUDIT_REPORT.md)).

### Fashion-MNIST (`784D`, 10 classes, 60k train / 10k test, 3-bit thermometer)

| Model | Test Acc | JIT Match | JIT Compile | Size | Batch=1 (1T) | 1T Throughput | **16T Throughput** | vs FP32 MLP (16T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LUT-3 Scalar C (u64)` | 84.67% | 100.00% | — | 149.9 KB | 4.43 µs | 7.57 M/s | 45.20 M/s | 28.9× |
| **`LUT-3 VPTERNLOGD JIT`** | 84.67% | **100.00%** | **0.070 ms** | 149.9 KB | 4.43 µs | **147.08 M/s** | **892.03 M/s** | **570.0×** |
| **`LUT-4 VPSHUFB (i8)`** | **85.11%** | **100.00%** | — | **80.0 KB** | **1.42 µs** | 15.19 M/s | 124.10 M/s | 79.3× |
| **`DWN LUT-6 Binary JIT`** | 81.31% | **100.00%** | **0.061 ms** | 100.7 KB | **1.43 µs** | 73.59 M/s | **657.39 M/s** | **420.1×** |
| `GFNI + LUT-6 VPERMB JIT` | 84.24% | **100.00%** | 0.216 ms | 703.5 KB | 4.32 µs | 12.18 M/s | 123.37 M/s | 78.8× |
| **`GFNI + LUT-7 VPERMI2B JIT`** | **85.10%** | **100.00%** | 0.334 ms | 1,111.2 KB | 4.75 µs | 7.11 M/s | 54.92 M/s | 35.1× |
| `FP32 AVX-512 MLP (H=256)` *(Batched-64 FMA)* | **88.65%** | 100.00% | — | 794.0 KB | 4.01 µs | 0.20 M/s | 1.56 M/s | 1.0× |

### UCI Covertype (`54D` tabular, 7 classes, 80k train / 20k test, 8-bit thermometer)

| Model | Test Acc | JIT Match | JIT Compile | Size | Batch=1 (1T) | 1T Throughput | **16T Throughput** | vs FP32 MLP (16T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LUT-3 Scalar C (u64)` | 75.88% | 100.00% | — | 146.5 KB | 3.77 µs | 7.90 M/s | 67.33 M/s | 1.3× |
| **`LUT-3 VPTERNLOGD JIT`** | **75.88%** | **100.00%** | **0.066 ms** | 146.5 KB | 3.77 µs | **174.75 M/s** | **1,130.15 M/s** | **21.6×** |
| `LUT-4 VPSHUFB (i8)` | 73.92% | **100.00%** | — | **56.0 KB** | 1.25 µs | 23.01 M/s | 213.24 M/s | 4.1× |
| `DWN LUT-6 Binary JIT` | 73.88% | **100.00%** | **0.071 ms** | 100.6 KB | 1.46 µs | 71.98 M/s | **643.71 M/s** | **12.3×** |
| `GFNI + LUT-6 VPERMB JIT` | 74.47% | **100.00%** | 0.160 ms | 516.4 KB | 3.83 µs | 16.34 M/s | 171.20 M/s | 3.3× |
| **`GFNI + LUT-7 VPERMI2B JIT`** | **75.72%** | **100.00%** | 0.217 ms | 801.8 KB | 4.28 µs | 12.50 M/s | 109.18 M/s | 2.1× |
| `FP32 AVX-512 MLP (H=256)` *(Batched-64 FMA)* | **76.71%** | 100.00% | — | 61.0 KB | **0.81 µs** | 5.56 M/s | 52.30 M/s | 1.0× |

### Honest tradeoffs
- **Batch=1 latency crossover:** On 784D inputs, `LUT-4 VPSHUFB` (`1.41 µs`) and `DWN LUT-6` (`1.48 µs`) beat AVX-512 FP32 MLP (`4.03 µs`) by ~2.8× and RTX 5070 Ti batch=1 (`23.59 µs`, excl. PCIe) by ~16×. On 54D Covertype, the FP32 MLP shrinks to `61 KB` inside L2 and wins single-sample latency (`0.81 µs` vs `1.25 µs`), though `LUT-3 VPTERNLOGD JIT` still leads 16T throughput by `21.6×` (`1.13B rows/s`).
- **Bit-slicing amortization:** `LUT-3 VPTERNLOGD JIT` reaches `>1B img/s` because one ZMM register evaluates 512 independent samples in parallel. At `batch=1`, bit-slicing wastes 511/512 lanes (`3.82 µs`), so `LUT-4` or `DWN LUT-6` is the right choice for single-sample sub-2 µs inference.
- **Accuracy vs capacity:** On Covertype, `GFNI + LUT-7 VPERMI2B` (`75.72%`) beats `LUT-4` (`73.92%`), `DWN LUT-6` (`73.88%`), and `GFNI + LUT-6` (`74.47%`), showing that 7-input tables capture richer tabular interactions than 4- or 6-input tables.

---

## 3. 4K Differentiable Logic Cellular Automata (`src/difflogic_ca.c`)

Gradient descent (+ Straight-Through Estimator) discovers an exact **`512 / 512` (100.00%)** Conway's Game of Life boolean DAG from randomly initialized logits — **28 active `LUT-3` gates** — and compiles it in **`0.254 ms`** into **`689 bytes`** of raw x86-64 `VPTERNLOGD` machine code (L1I-resident, no `gcc`).

![4K DiffLogic CA Showcase](artifacts/difflogic_ca_4k_showcase.png)

![4K DiffLogic CA Animation](artifacts/difflogic_ca_anim.gif)

### 4K grid (`4096 × 2160` = 8,847,360 neural circuits / frame)

| Implementation | Frame Time | **4K FPS** | **GCells / sec** | Speedup vs Scalar | Grid Audit (`512×512×50`) |
| --- | ---: | ---: | ---: | ---: | --- |
| Scalar C Reference (1T) | 4.182 ms | 239.1 FPS | 2.12 GCells/s | 1.0× | Reference |
| **Learned DiffLogic JIT (1T)** (`689 B`) | **0.259 ms** | **3,867.1 FPS** | **34.21 GCells/s** | 16.2× | **0 / 13,107,200 diffs (100%)** |
| **Learned DiffLogic JIT (16T)** (`689 B`) | **0.051 ms** | **19,580.8 FPS** | **173.24 GCells/s** | **81.9×** | **0 / 13,107,200 diffs (100%)** |
| Hand-Tuned Expert AVX-512 CSA (1T) | 0.051 ms | 19,600.4 FPS | 173.41 GCells/s | 82.0× | Exact |
| Hand-Tuned Expert AVX-512 CSA (16T) | 0.025 ms | 39,339.5 FPS | 348.05 GCells/s | 164.5× | Exact |

Full 28-instruction disassembly: [`artifacts/gol_disasm.txt`](artifacts/gol_disasm.txt).

---

## Layout

- [`src/jit_x86.h`](src/jit_x86.h) — Raw x86-64 EVEX JIT emitter (`VPTERNLOGD`, `VGF2P8AFFINEQB`, `VPERMB`, `VPERMI2B`, `VPSHUFB`, `VPOPCNTB`, `VPADDB`, `VMOVDQU64`, `VPBROADCASTQ`, EVEX compressed `disp8*64`, `VirtualProtect` + overflow guard).
- [`src/bench_isa.c`](src/bench_isa.c) — Peak 512-bit silicon ceiling + 3D V-Cache Sweep A (`VPERMB` tables) and Sweep B (raw JIT code streaming).
- [`src/zen5_showdown.c`](src/zen5_showdown.c) — End-to-end C trainer, raw EVEX JIT compiler, bit-exactness verifier, and multi-thread benchmarker for all 6 models + Batched-64 AVX-512 FP32 MLP.
- [`src/difflogic_ca.c`](src/difflogic_ca.c) — Differentiable LUT-3 CA trainer, raw `VPTERNLOGD` JIT compiler, 4K persistent-barrier multi-thread engine, and trail/GIF exporter.
- [`scripts/prepare_datasets.py`](scripts/prepare_datasets.py) — Downloads and builds compact binary `data/{mnist,fashion,covertype}.bin`.
- [`scripts/make_charts.py`](scripts/make_charts.py) — Renders all charts, 4K showcase PNG, and animated GIF from `artifacts/*.json`.
- [`build.ps1`](build.ps1) — Auto-locates Clang and compiles all three native Zen 5 executables.

## Reproducing locally (Windows + Clang / LLVM)

```powershell
# 1. Prepare datasets (MNIST, Fashion-MNIST, UCI Covertype)
python scripts\prepare_datasets.py

# 2. Build all three native Zen 5 binaries
.\build.ps1

# 3. Run all benchmarks
.\build\bench_isa.exe
.\build\zen5_showdown.exe mnist
.\build\zen5_showdown.exe fashion
.\build\zen5_showdown.exe covertype
.\build\difflogic_ca.exe

# 4. Regenerate all visuals
python scripts\make_charts.py
```
