![matteodante/experiments banner](assets/hero_banner.png)

Hardware-level ML experiments, custom compilers, microarchitectural audits, and empirical benchmarks measured on local desktop silicon.

Every prototype here includes real baselines, exactness checks against scalar reference code, and honest notes on where standard GPUs or linear models still win.

## Test bench

| Component | Specification |
| --- | --- |
| **CPU** | AMD Ryzen 7 9800X3D (Zen 5, 8C/16T, 32 KB L1I / 48 KB L1D, 1 MB L2/core, 96 MB 3D V-Cache L3, 512-bit AVX-512 + GFNI + VBMI + VPOPCNTDQ) |
| **GPU** | NVIDIA GeForce RTX 5070 Ti (Blackwell `GB203`, `sm_120`, 70 SMs, 70 4th-Gen RT Cores, 280 5th-Gen Tensor Cores, 48 MB L2, 16 GB GDDR7, Vulkan 1.4.357) |

---

## At a glance

| Experiment | Target silicon | Core trick | Headline measured result | Honest caveat |
| --- | --- | --- | --- | --- |
| [`01-rt-polytope/`](01-rt-polytope/) | Blackwell 4th-Gen RT Cores (`VK_KHR_ray_query`) | Compiles an oblique GBDT forest into a watertight 3D triangle mesh (`.glb` + `.rtm`) | **43.08M MNIST/s** (`11.03 GRays/s`, `17.84×` vs SW BVH, `92.86%` acc, `0%` Tensor Cores) | Direct oblique trees on GPU ALU still reach `64.18M/s`; RT Cores share SM registers and L1TEX under full saturation (`0.99×` overlap) |
| [`02-zen5-fpga/`](02-zen5-fpga/) | Zen 5 AVX-512 (`VPTERNLOGD`, `VPERMB`, `VPERMI2B`, `VGF2P8AFFINEQB`) | 244-line raw x86-64 EVEX JIT (no `gcc`, no GPU, no floats) + 3D V-Cache sweep + 4K DiffLogic CA | **`~1B/s`** gate kernel (`858–915M/s` w/ argmax, `94.93%` MNIST, `0.065 ms` JIT), **`1.41 µs`** batch=1 (`97.57%` LUT-4), **`~18k FPS`** 4K Game of Life in `689 B` | **Audited ([`AUDIT_REPORT.md`](02-zen5-fpga/AUDIT_REPORT.md)):** `~7×` vs accuracy-matched blocked FP32 MLP (not `642×`); empty RTX 5070 Ti CUDA dispatch is `5.2 µs`; `LUT-4` B=1 is scalar C; 64 MB drop is L3 capacity, not ITLB |
| [`03-zen5-url-shield/`](03-zen5-url-shield/) | Zen 5 AVX-512 in-register LUTs (`VPSHUFB`, `VPERMB`, `VPTERNLOGD`) | Zero-day Protective DNS Learned Bloom Filter from raw ASCII hostnames + 500k-probe `dudect` audit | **`0.44 µs` E2E**, **`2.81B/s`** (`125×` vs C GBDT), **`87–90%`** live OpenPhish (Bloom: `0.35%`), **`dudect \|t\| = 1.09`** (GBDT: `525.64`) | Stage-1 pre-filter only (`4.31%` FPR too high for direct blocking); `LogReg` is faster at batch=1 (`0.15 µs`); string encoding (`121 ns/core`) caps full 16T E2E near ~120M/s |
| [`04-catjit/`](04-catjit/) | Zen 5 AVX-512 VBMI (`VPERMB`, `VPERMI2B`, `VPSHUFB`, `VPCMPUB`) | Single-header C raw EVEX JIT compiling official CatBoost `.json` trees into `int8` in-register LUTs | **`117 ns`** batch=1 (`11.0×` vs official CatBoost C API), **`260–336 M/s`** 16T row-major (`4.0–4.6×` vs CatBoost C API), `|dAUC| <= 0.00009` | **Audit status: `FAIL` pre-fix** ([`AUDIT_REPORT.md`](04-catjit/AUDIT_REPORT.md)) — crashes/wrong output outside tested spec (`T=100/1000` at D=4, `F>64`, categoricals/multiclass); prior art: `arXiv:2211.00391` |

---

## Experiments

### 1. [`01-rt-polytope/`](01-rt-polytope/) — ML Models Compiled into 3D Triangle Meshes on Hardware RT Cores

Compiles a trained Subspace-3D Oblique Gradient-Boosted Decision Forest into a watertight 3D triangle mesh (`.glb` and `.rtm`) and executes inference on NVIDIA Blackwell RT Cores using `VK_KHR_ray_query`, with zero Tensor Cores, zero ALU classification math, and zero custom AABB intersection shaders.

![RT-Polytope Showcase](01-rt-polytope/artifacts/mnist_hero.png)

- **MNIST (256 oblique depth-6 trees, 118,619 triangles):** `92.86%` test accuracy (`10,000 / 10,000` prediction match vs CPU `float64`, `99.9959%` per-ray leaf match), **`43.08M img/s`** (**`11.03 GRays/s`**), **`17.84×`** faster than Software BVH on the same mesh and GPU (`0.62 GRays/s`).
- **Digits (64 oblique depth-5 trees, 19,033 triangles):** `94.89%` accuracy, **`272.70M samples/s`** (**`17.45 GRays/s`**), **`24.20×`** faster than Software BVH.
- **Inspectable 3D models:** [`mnist_model.glb`](01-rt-polytope/artifacts/mnist_model.glb) (`8.80 MB`), [`mnist_crystal0.glb`](01-rt-polytope/artifacts/mnist_crystal0.glb), and [`digits_model.glb`](01-rt-polytope/artifacts/digits_model.glb) open directly in Blender or Windows 3D Viewer.
- **Honest baselines:** Direct oblique trees on GPU ALU reach `64.18M img/s` (`0.67×`), and concurrent execution with a saturated FP32 FMA stress kernel measures `0.99×` (`1.11×` on 64-tree Digits).

[Read full write-up & build instructions →](01-rt-polytope/README.md)

---

### 2. [`02-zen5-fpga/`](02-zen5-fpga/) — Raw EVEX JIT Turning Ryzen 7 9800X3D into a LUT-7 + GF(2) Fabric

Compiles differentiable boolean circuits (`LUT-3 VPTERNLOGD`), weightless `DWN LUT-6` (`VPERMB + VPOPCNTB`), `GFNI + LUT-6/7` hybrids (`VGF2P8AFFINEQB + VPERMB/VPERMI2B`), and gradient-descent-discovered Cellular Automata directly into x86-64 EVEX machine code in memory (no `gcc`, no LLVM, no GPU, no floats).

![Zen5-FPGA Silicon Reality Check](02-zen5-fpga/artifacts/zen5_vcache_cliff.png)

![Zen5-FPGA Multi-Approach Showdown](02-zen5-fpga/artifacts/zen5_showdown.png)

<details>
<summary><strong>4K DiffLogic Cellular Automata — 689 bytes of learned VPTERNLOGD @ 19,581 FPS (click to expand)</strong></summary>

![4K DiffLogic CA Showcase](02-zen5-fpga/artifacts/difflogic_ca_4k_showcase.png)

![4K DiffLogic CA Animation](02-zen5-fpga/artifacts/difflogic_ca_anim.gif)

</details>

- **3D V-Cache audit (4 KB to 256 MB):** `VGF2P8AFFINEQB` reaches **`331.5 T` binary synapses/s**; 7-input `VPERMI2B` (`40.9 T/s`) runs at the same peak rate as 6-input `VPERMB` (`39.3 T/s`). Straight-line `VPTERNLOGD` code-as-weights collapses to **`8.84 GB/s`** at 64 MB on the 4 KB ITLB wall (even inside the 96 MB V-Cache), while compact JIT loops streaming `VPERMB` LUT-6 data tables hold **`110.76 GB/s` (1T) / `537.16 GB/s` (16T)** (`12.5×` more single-core bandwidth).
- **6-approach ML showdown (`100.00%` bit-exact across 21/21 runs):**
  - `LUT-3 VPTERNLOGD JIT` (`3,840` gates, `0.065 ms` JIT compile): **`94.93%`** MNIST @ **`1,009.45M/s`** (`642×` vs Batched-64 AVX-512 FP32 MLP), **`84.67%`** Fashion @ **`892.03M/s`**, **`75.88%`** Covertype @ **`1,130.15M/s`**.
  - `LUT-4 VPSHUFB` (`80 KB`): **`97.57%`** MNIST @ **`1.41 µs`** batch=1 (`2.8×` faster than FP32 MLP, **`16.7×`** faster than RTX 5070 Ti Vulkan RT dispatch at `23.59 µs`).
  - `DWN LUT-6 Binary JIT`: **`1.48 µs`** batch=1 and **`624–657M/s`** across all three datasets.
- **4K DiffLogic Cellular Automata:** Gradient descent discovers an exact `512/512` Game of Life DAG (`28` gates, **`689 bytes`** compiled in `0.254 ms`) running **4K (`4096×2160`) at `19,581 FPS` (`173.2 GCells/s`, `81.9×` vs scalar C, `0 / 13.1M` bit diffs)**.

[Read full write-up & build instructions →](02-zen5-fpga/README.md) · [Read independent audit →](02-zen5-fpga/AUDIT_REPORT.md)

---

### 3. [`03-zen5-url-shield/`](03-zen5-url-shield/) — Sub-Microsecond Zero-Day Protective DNS & Constant-Time Learned Bloom Filter

Applies the raw EVEX JIT to an inline Protective DNS / zero-day phishing domain filter, benchmarked Pure C vs Pure C (`clang -O3 -march=native`) on **`120,000` train / `30,000` unseen zero-day hostnames** (scheme, `www.`, and path stripped; `0` parent-domain overlap) plus **`284` live OpenPhish domains**, paired with a **500,000-probe `RDTSCP` `dudect`** timing side-channel audit.

![03-zen5-url-shield Showdown & dudect](03-zen5-url-shield/artifacts/url_shield_showdown.png)

- **Zero-day detection vs Classical Bloom:** A 128 KB Blocked Bloom filter runs in `20 ns` with `100%` known recall, but misses **`99.65%`** of live OpenPhish (`0.35%` recall). `Zen5 LUT-6 VPERMB JIT` (`44.7 KB`, **`0.024 ms`** hot-reload) catches **`89.79%`** of live OpenPhish (`75.21%` unseen zero-day recall) at **`1.70B/s`** (`76×` faster than Compiled C GBDT, `344×` faster than Batched-64 FP32 MLP).
- **Sub-microsecond end-to-end from raw ASCII:** `Zen5 LUT-4 VPSHUFB` (`8.0 KB` L1D) finishes in **`0.441 µs` E2E** (including a `120.6 ns` single-pass zero-regex string encoder), achieves **`4.31%` benign FPR** (lowest of all ML models), and runs at **`2.81B/s`** (`125×` vs GBDT).
- **`dudect` constant-time proof (500k `RDTSCP` probes, pinned Core 0):** Compiled C GBDT fails by 50k probes and hits **`|t| = 525.64`** at 500k (threshold `4.5`) from data-dependent tree branches. In-register `Zen5 LUT-4 VPSHUFB` (**`|t| = 1.09`**) and `Zen5 LUT-3 VPTERNLOGD JIT` (**`|t| = 1.85`**) stay flat below threshold across half a million probes.

[Read full write-up & build instructions →](03-zen5-url-shield/README.md)

---

### 4. [`04-catjit/`](04-catjit/) — Single-Header AVX-512 EVEX JIT for Official CatBoost `.json` Models (Audited Prototype)

Compiles real unmodified **CatBoost** `.json` oblivious-tree models (tested on `284,807` European Credit Card Fraud transactions and `581,012` UCI Covertype rows, depths `4..8`, `256` trees) into scale-bucketed `int8` in-register AVX-512 `VPERMB` / `VPERMI2B` / `VPSHUFB` machine code.

![CatJIT Benchmark & dudect Showdown](04-catjit/artifacts/catjit_showdown.png)

- **Verified vs Official CatBoost 1.2.10 C API (independent audit by Claude Opus 5.5):** **`117 ns`** Batch=1 at D=6 (`11.0×` vs official CatBoost C API `1,291 ns`; `15.3×` at D=4: `67 ns` vs `1,031 ns`), **`260–336 M/s`** 16T row-major (`4.0–4.6×` vs CatBoost C API `56–85 M/s`), `|dAUC| <= 0.00009` (`max_quant_err = 0.04–0.056` log-odds). Pre-binned columnar `uint8` reaches `919M–1.61B/s`.
- **Independent Audit (`FAIL` pre-fix — [`AUDIT_REPORT.md`](04-catjit/AUDIT_REPORT.md)):** Core EVEX kernel is ABI-clean and passes 838 random-model fuzz tests + 5M-probe `dudect` (`|t| <= 2.67`), but the prototype lacks input validation (`D=4` with `T=100/1000`, `F>64`, categoricals, multiclass, `nan_mode=Max`), had a broken `dudect` `clflush` clip and DCE in the `VGATHER` baseline, and builds on prior art in Mironov & Khuziev (`arXiv:2211.00391`, §8.2–8.3).

[Read full write-up →](04-catjit/README.md) · [Read full independent audit →](04-catjit/AUDIT_REPORT.md)

---

## Repository structure

```text
experiments/
├── assets/                          # Shared visual assets (repo banner)
├── 01-rt-polytope/                  # Rust + Vulkan VK_KHR_ray_query ML-to-3D-mesh engine & .glb models
├── 02-zen5-fpga/                    # Raw x86-64 EVEX JIT, V-Cache audit, 6-model showdown, 4K DiffLogic CA
├── 03-zen5-url-shield/              # Protective DNS Learned Bloom Filter, Pure C showdown & dudect audit
├── 04-catjit/                       # Single-header AVX-512 EVEX JIT for CatBoost .json + independent audit
├── research/                        # Microarchitecture audits & empirical reports
└── LICENSE                          # MIT
```

## Research notes & empirical findings

| # | Document | Summary |
| --- | --- | --- |
| 01 | [`03-rt-cores-ml-deep-dive.md`](research/03-rt-cores-ml-deep-dive.md) | 2019–2026 RT-Core GPGPU/ML literature survey, exact polyhedral encodings, five hardware traps, and production verdict |
| 02 | [`04-zen5-fpga-empirical-findings.md`](research/04-zen5-fpga-empirical-findings.md) | Empirical Zen 5 findings from `02-zen5-fpga/`: V-Cache bandwidth sweeps (`VPERMB` vs straight-line JIT), `VPERMI2B == VPERMB`, `331.5 T/s` GFNI, implementation traps, and CPU-vs-GPU crossover |
| 03 | [`05-zen5-url-shield-empirical-findings.md`](research/05-zen5-url-shield-empirical-findings.md) | Empirical findings from `03-zen5-url-shield/`: anti-leakage DNS split, why Learned Bloom Filters stall in production, Pure C vs Pure C latency/FPR tradeoffs, and `dudect` side-channel proof |

---

## License

MIT — see [`LICENSE`](LICENSE).
