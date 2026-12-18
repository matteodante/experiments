[← Back to experiments](../README.md)

# `01-rt-polytope` — ML Models Compiled into 3D Triangle Meshes on Hardware RT Cores

Compiles a trained **Subspace-3D Oblique Gradient-Boosted Decision Forest** into an exact, watertight **3D triangle mesh (`.glb` + `.rtm`)** and runs inference directly on **NVIDIA Blackwell 4th-Gen RT Cores** via Vulkan `VK_KHR_ray_query`, with **0% Tensor Cores**, **0 classification math on GPU ALUs**, and **0 custom AABB intersection shaders**.

![RT-Polytope 3D Crystal City Showcase](artifacts/mnist_hero.png)

## How it works (First-Hit Shared-Wall Polyhedral Partition)

Each oblique tree operates on 3 raw input features $(x_a, x_b, x_c) \in [-0.95, 0.95]^3$ and partitions the cube $[-1, 1]^3$ into convex polyhedral leaf cells via oblique hyperplanes $\mathbf{w}\cdot\mathbf{x} + b = 0$.

1. **Exact BSP mesh compilation (`compiler/compile_model.py`):** Every internal decision wall separating adjacent leaves $(C_{\text{neg}}, C_{\text{pos}})$ is clipped and triangulated once (zero coplanar duplicates, zero z-fighting) with geometric normal pointing $C_{\text{neg}} \to C_{\text{pos}}$. Each tree becomes a faceted 3D glass crystal arranged in a 3D city inside one hardware BVH.
2. **Pure hardware triangle ray query (`shaders/rt_infer.comp`):** For each `(sample, tree)`, the shader fires 1 opaque hardware ray (`gl_RayFlagsOpaqueEXT`, no `AnyHit`/`ClosestHit` shaders) from $\mathbf{o} = \text{offset}_m + (x_a, x_b, x_c)$ along a fixed irrational direction $\mathbf{d}$.
3. Because $\mathbf{o}$ starts inside cell $C_k$, the hardware closest-hit triangle `primIdx` is an exit wall of $C_k$, and the 1-bit hardware winding flag `isFrontFace` identifies the cell:
   $$\text{leaf} = \text{isFrontFace}\ ?\ \text{cell\_pos}[\text{primIdx}]\ :\ \text{cell\_neg}[\text{primIdx}]$$

## Verified results — NVIDIA GeForce RTX 5070 Ti (Blackwell `GB203`)

![RT-Polytope MNIST Benchmarks](artifacts/mnist_benchmark.png)

### MNIST (`784D`, 10 classes, 10,000 test images — 256 oblique depth-6 trees, 118,619 triangles)

| Engine (Same RTX 5070 Ti, `batch = 131,072`) | Test Acc | Pred Match vs CPU `f64` | Per-Ray Leaf Match | Throughput | Ray / Tree Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Hardware RT Core (`rt_infer.comp`)** | **92.86%** | **10,000 / 10,000 (100.00%)** | **2,559,895 / 2,560,000 (99.9959%)** | **43.08 M img/s** | **11.03 GRays/s** |
| Software BVH on ALU (`sw_bvh_infer.comp`, same mesh/rays) | 92.86% | 10,000 / 10,000 (100.00%) | — | 2.42 M img/s | 0.62 GRays/s |
| Direct Oblique Tree on ALU (`sw_tree_infer.comp`, honest baseline) | 92.86% | 10,000 / 10,000 (100.00%) | — | 64.18 M img/s | 16.43 GTrees/s |

- **Hardware RT Core vs Software BVH (same 118,619-tri mesh & rays):** **`17.84×` faster**, confirming fixed-function RT Core TTU execution.
- **Hardware BLAS+TLAS build:** `5.24 ms` (`7.00 MB` compressed BLAS, `8.80 MB` inspectable [`artifacts/mnist_model.glb`](artifacts/mnist_model.glb)).
- **Honest co-execution disclosure:** Running saturated RT inference (Queue 0) concurrently with a saturated FP32 FMA stress kernel (Async Compute Queue 1) measured `76.53 ms` vs `75.78 ms` serial (`0.99×` at 100% SM saturation; `1.11×` on smaller 64-tree `digits`). Unlike NVDEC, RT Cores sit inside SMs and share register files and `L1TEX`, so they are not "free 0% SM" under full SM saturation.

### Digits (`64D`, 10 classes — 64 oblique depth-5 trees, 19,033 triangles)

- **Accuracy:** `94.89%` (`450 / 450` prediction match, `28,788 / 28,800 = 99.9583%` per-ray leaf match).
- **Hardware RT Core:** `272.70 M samples/s` (**`17.45 GRays/s`**), **`24.20×` faster** than Software BVH (`0.72 GRays/s`), `0.54×` vs Direct Oblique Tree on ALU (`509.52 M/s`).

## Inspectable 3D models

Open these directly in Blender, glTF viewers, or Windows 3D Viewer:
- [`artifacts/mnist_model.glb`](artifacts/mnist_model.glb) — full 256-crystal MNIST city (`118,619` triangles)
- [`artifacts/mnist_crystal0.glb`](artifacts/mnist_crystal0.glb) — single MNIST oblique decision crystal
- [`artifacts/digits_model.glb`](artifacts/digits_model.glb) / [`artifacts/digits_crystal0.glb`](artifacts/digits_crystal0.glb) — 64-crystal Digits forest & single crystal

## Reproducing locally (Windows + Rust + Vulkan)

```powershell
# 1. Build the Rust + Vulkan ray-query engine
Push-Location engine
cargo build --release
Pop-Location

# 2. Train & compile model -> .rtm + .glb (requires numpy, scikit-learn, trimesh)
python compiler\compile_model.py --dataset mnist --trees 256 --depth 6

# 3. Run hardware RT Core benchmark + exactness audit + baselines + co-execution
.\engine\target\release\rt-polytope.exe bench artifacts\mnist.rtm --batch 131072 --iters 15

# 4. Launch live 60 FPS interactive 3D crystal city viewer on GPU
#    Controls: Arrows = orbit, W/S = zoom, Space = next digit, Tab = City/Crystal
.\engine\target\release\rt-polytope.exe live artifacts\mnist.rtm

# 5. Render high-res PNG frames + benchmark dashboard
.\engine\target\release\rt-polytope.exe render artifacts\mnist.rtm --mode city --sample 0 --width 1920 --height 1080 --out artifacts\mnist_city
.\engine\target\release\rt-polytope.exe render artifacts\mnist.rtm --mode crystal --sample 0 --tree 0 --width 1280 --height 720 --out artifacts\mnist_crystal
python compiler\make_visuals.py --bench artifacts\bench_mnist.json --rtm artifacts\mnist.rtm --city-png artifacts\mnist_city.png --crystal-png artifacts\mnist_crystal.png --sample 0
```
