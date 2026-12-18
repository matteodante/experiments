# Empirical Silicon Findings — `02-zen5-fpga` on AMD Ryzen 7 9800X3D

**Date:** 2026-12-18  
**Hardware:** AMD Ryzen 7 9800X3D (Zen 5, 8C/16T, 32 KB L1I / 48 KB L1D, 1 MB L2/core, 96 MB 3D V-Cache L3, native 512-bit AVX-512F/BW/VL/VBMI/VBMI2 + GFNI + VPOPCNTDQ)  
**Comparison GPU:** NVIDIA GeForce RTX 5070 Ti (`GB203`, Vulkan 1.4.357)  
**Codebase:** [`02-zen5-fpga/`](../02-zen5-fpga/)

---

## Executive Summary

Before writing a single line of code, the initial hypothesis was:
> *"Compile a multi-million-gate DiffLogic network into tens of megabytes of straight-line `VPTERNLOGD` instructions so it fits inside the 9800X3D's 96 MB 3D V-Cache."*

Building a zero-dependency raw x86-64 EVEX JIT compiler and actually sweeping Zen 5 silicon from **4 KB to 256 MB** revealed a **much sharper microarchitectural truth** — plus **5 concrete empirical discoveries** that rewrite how boolean/LUT neural networks should be compiled on modern x86-64 CPUs.

---

## Finding 1 — The 4 KB ITLB Wall Kills Straight-Line Code-as-Weights Inside 96 MB 3D V-Cache

| Footprint | Sweep A: `VPERMB` Data Tables (1T) | Sweep A: `VPERMB` Data Tables (16T) | Sweep B: Raw JIT `VPTERNLOGD` Code (1T) | Ratio (Data vs Code, 1T) |
|---:|---:|---:|---:|---:|
| 16 KB (L1) | 256.81 GB/s | 2,568.76 GB/s | 103.19 GB/s (`14.63 Gips`) | 2.5× |
| 256 KB (L2) | 162.38 GB/s | 1,320.98 GB/s | 81.07 GB/s (`11.58 Gips`) | 2.0× |
| 16 MB (L3) | 127.38 GB/s | 692.38 GB/s | 35.07 GB/s (`5.01 Gips`) | 3.6× |
| **64 MB (V-Cache)** | **110.76 GB/s** | **537.16 GB/s** | **8.84 GB/s** (`1.26 Gips`) | **12.5×** |
| **88 MB (V-Cache)** | **88.54 GB/s** | **478.15 GB/s** | **8.93 GB/s** (`1.28 Gips`) | **9.9×** |
| 128 MB (DDR5) | 79.80 GB/s | 280.94 GB/s | 6.97 GB/s (`1.00 Gips`) | 11.4× |
| 256 MB (DDR5) | 57.59 GB/s | 174.10 GB/s | — | — |

**Why this happens:**
1. On standard 4 KB Windows pages (`VirtualAlloc` without `SeLockMemoryPrivilege` / `MEM_LARGE_PAGES`), a 64 MB straight-line instruction stream spans **16,384 instruction pages** — completely thrashing Zen 5's L1 ITLB + L2 STLB (`~3K` entries) with continuous sequential page-table walks and front-end fetch stalls.
2. In contrast, keeping the JIT loop compact (fits inside the 32 KB L1I / Op Cache) and streaming **64-byte `VPERMB` LUT-6 data tables** rides the full hardware data prefetchers and sustains **`110.8 GB/s` (1T) / `537.2 GB/s` (16T)** at 64 MB — **12.5× higher single-core bandwidth** inside the exact same 96 MB 3D V-Cache, with a clean cliff right past 96 MB into DDR5 (`280.9 → 174.1 GB/s`).
3. **Engineering takeaway:** Use code-as-weights (`VPTERNLOGD` immediate truth tables) ONLY when the circuit fits in **L1I / L2 (`≤ 1 MB`, e.g. 3,840-gate MNIST = 150 KB, or 28-gate GoL CA = 689 B)**. For multi-megabyte V-Cache models (`4 MB – 88 MB`), store LUTs in **64B/128B data tables** and execute them via **`VPERMB` / `VPERMI2B` + `VGF2P8AFFINEQB`**.

---

## Finding 2 — Zen 5 `VPERMI2B` (LUT-7) Runs at the Same Peak Rate as `VPERMB` (LUT-6), and GFNI Hits 331.5 T-Synapses/s

Measured peak native 512-bit execution rates across 16 hardware threads (`bench_isa.c`):
- **`VPTERNLOGD` (LUT-3):** `143.58 Gops/s` = **`73.51 T` 3-input boolean gates/s** (1T: `11.67 Gops/s`, ~2.24 ops/cycle @ 5.2 GHz).
- **`VPSHUFB` (LUT-4):** `64.65 Gops/s` = **`33.10 T` evals/s**.
- **`VPERMB` (LUT-6, 64 B):** `76.66 Gops/s` = **`39.25 T` LUT-6/s**.
- **`VPERMI2B` (LUT-7, 128 B):** `79.88 Gops/s` = **`40.90 T` LUT-7/s** — **1.04× of `VPERMB`!** On older Intel microarchitectures, 2-source cross-lane byte permutes carried throughput penalties; on Zen 5's full-width 512-bit datapath, `VPERMI2B` matches `VPERMB` at peak rate, giving 7-input lookup tables (128 entries per LUT) for free in compute (only paying 2× table bandwidth).
- **`VGF2P8AFFINEQB` (8×8 GF(2) MatMul):** `80.94 Gops/s` = **`331.52 T` binary synaptic multiply-XORs/s** (4,096 binary synapses per single instruction).

---

## Finding 3 — Raw EVEX Machine-Code JIT Eliminates the `gcc -O3` Compile Wall by ~780,000×

Prior DiffLogic CPU compilers (`Felix-Petersen/difflogic`) emit massive `.c` files and shell out to `gcc -O3`, which chokes past tens of thousands of gates (minutes to hours of register allocation).
Our header-only raw EVEX encoder ([`src/jit_x86.h`](../02-zen5-fpga/src/jit_x86.h), 244 LOC):
- Compiles **3,840-gate `LUT-3` networks (`150 KB`) in `0.065 ms`**.
- Compiles **2-layer `GFNI + LUT-7` networks (`1.11 MB`) in `0.314 ms`**.
- Compiles **128 MB of straight-line `VPTERNLOGD` instructions in `31.48 ms`** (~4.0 GB/s emission speed).
- Verified **`100.000%` bit-exact** across all 21 ML runs (MNIST, Fashion-MNIST, Covertype) and `13,107,200` cellular automaton cell updates.

---

## Finding 4 — Honest 6-Approach ML Showdown: No Single Winner Dominates Every Axis

Cross-dataset results across MNIST (784D), Fashion-MNIST (784D), and UCI Covertype (54D tabular), compared against a **fair Batched-64 AVX-512 FMA FP32 MLP** (`D → 256 → C`, 4 ZMM accumulators per weight load):

| Axis | Winner | Measured Result | Honest Caveat |
|---|---|---|---|
| **Peak CPU Throughput** | **`LUT-3 VPTERNLOGD JIT`** | **1,009.45 M/s** MNIST (642× FP32), **892.03 M/s** Fashion (570×), **1,130.15 M/s** Covertype (21.6×) | Requires batching 512 samples in bit-sliced ZMM layout; at `batch=1` it drops to `3.82 µs`. |
| **Ultra-Low Batch=1 Latency (784D)** | **`LUT-4 VPSHUFB` & `DWN LUT-6`** | **`1.41 µs`** (`LUT-4`, 97.57% MNIST) and **`1.48 µs`** (`DWN LUT-6`, 624 M/s) — **2.8× faster than FP32 MLP** and **16× faster than RTX 5070 Ti B=1** (`23.59 µs`) | On tiny `D=54` Covertype, FP32 MLP shrinks to `61 KB` (L2 resident) and wins `B=1` at **`0.81 µs`**. |
| **Highest Accuracy w/o Floats** | **`LUT-4 VPSHUFB` (vision) / `LUT-3` & `GFNI+LUT-7` (tabular)** | `97.57%` MNIST (`LUT-4`), `85.11%` Fashion (`LUT-4` / `85.10%` `GFNI+LUT-7`), `75.88%` Covertype (`LUT-3`) & `75.72%` (`GFNI+LUT-7`) | Still trails FP32 MLP by `0.7%–3.5%` (`98.27%` MNIST, `88.65%` Fashion, `76.71%` Covertype). |
| **Higher-Order Tabular Expressivity** | **`GFNI + LUT-7 VPERMI2B`** | `75.72%` Covertype vs `74.47%` (`GFNI+LUT-6`) and `73.88%` (`DWN LUT-6`) | 2× table memory (`802 KB – 1,111 KB`) makes it ~2× slower than `GFNI+LUT-6` (`52.6 vs 112.2 M/s` on MNIST). |

---

## Finding 5 — Gradient Descent Compiles Exact Cellular Automata to 689 Bytes @ 19,581 FPS in 4K

Training a 28-gate 5-stage differentiable LUT-3 DAG with Adam + Straight-Through Estimator (MSE loss) discovers a **`512 / 512` (100.00%) exact** Conway's Game of Life circuit from random logits in `8.27 s`:
- Compiles in **`0.254 ms`** to **`689 bytes`** of raw `VPTERNLOGD` machine code (fits completely in L1I).
- Runs a **4K (`4096 × 2160` = 8.85M neural circuits/frame)** grid at **`19,580.8 FPS`** (**`173.24 GCells/s`**) on 16 threads — **`81.9×` faster than scalar C** (`239.1 FPS`) and **50% of the speed of a hand-crafted expert AVX-512 Carry-Save Adder** (`39,339.5 FPS`, `348.05 GCells/s`), with **`0 / 13,107,200` bit differences**.

---

## Hardware & Systems Traps Caught During Implementation

1. **`VGF2P8AFFINEQB` MSB-First Matrix Bit Order:** Byte `0` of the 64-bit matrix computes output **bit 7** (MSB), and byte `7` computes output **bit 0** (LSB) — the reverse of naive little-endian intuition. Guarded at startup by `verify_gfni_bitorder()`.
2. **`VPBROADCASTQ` EVEX.W Bit:** Requires `EVEX.512.66.0F38.W1 59 /r` (`W=1`, not `W=0`).
3. **Lockstep Multi-Thread Cache-Cliff Illusion:** Benchmarking Sweep A with all 16 threads starting at index `0` lets 15 follower threads hit shared L3 even at 256 MB. Staggering each thread's starting offset evenly across the buffer immediately exposed the true 96 MB → DDR5 cliff (`478 → 281 → 174 GB/s`).
4. **Win32 Thread Spawn Overhead on 50 µs Frames:** Spawning 16 threads per frame via `CreateThread` on 4K CA made 16T slower than 1T; switching to persistent worker threads synchronized via `EnterSynchronizationBarrier` unlocked **`19,581 FPS`** (`0.051 ms/frame`).
5. **DiffLogic BCE Gradient Explosion:** Binary cross-entropy `1/(y*(1-y))` exploded when soft-truth probabilities saturated during CA training; switching to MSE + Straight-Through Estimator + Adam converged cleanly to `512/512` exactness.

---

## Practical Verdict: When Does a Zen 5 FPGA Fabric Actually Beat a GPU?

- **Where GPUs crush it:** High-dimensional vision/LLMs (`batch ≥ 16`, deep CNNs/Transformers) where FP16/FP8 Tensor Cores deliver hundreds of TFLOPS and boolean LUTs lose too much accuracy.
- **Where Zen 5 LUT/GFNI genuinely wins:** **Sub-2 µs, zero-PCIe, CPU-inline classifiers** on medium-to-high-dimensional streams (`~100–2,000` features, e.g. SmartNIC/XDP packet filtering, telemetry triggers, HFT microstructure signals, real-time bit-sliced cellular simulations) where waking a discrete GPU already costs `20–50 µs` before the first warp executes, or where 16 CPU cores must score **0.6–1.1 Billion lightweight models/sec** while leaving the GPU 100% free.
