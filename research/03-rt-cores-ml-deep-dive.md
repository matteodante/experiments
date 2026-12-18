# Research 03 — Hardware RT Cores for ML Inference: Prior Art, Math, Hardware Traps & Production Reality

Technical literature review and microarchitecture audit (prior art through Dec 2026, pure-triangle mathematical encodings, Blackwell RTX 5070 Ti constraints, and honest production-utility verdict).

---

## 1. Exhaustive Prior-Art Catalog (2019–2026)

### A. ML / Nearest-Neighbor / Clustering / LLM Routing & Sparse Attention
| Project / Paper | Venue / Year | Repo / ID | What It Maps to RT Cores |
|---|---|---|---|
| **Fast Radius Search** (Evangelou et al.) | JCGT 2021 | — | 3D fixed-radius search & k-NN via BVH |
| **RTNN** (Yuhao Zhu) | PPoPP 2022 | `arXiv:2201.01366`, `horizon-research/rtnn` | 2D/3D fixed-radius neighbor search (LiDAR / PointNet++) |
| **RT-DBSCAN** (Nagarajan & Kulkarni) | 2023 | `arXiv:2303.09655`, `vani-nag/OWLRayTracing` | DBSCAN $\varepsilon$-neighborhood queries |
| **TrueKNN / RT-kNNS Unbound** | ICS 2023 | `arXiv:2305.18356` | Iterative unbounded k-NN on RT cores |
| **Arkade** (Mandarapu et al.) | ICS 2024 | `arXiv:2311.09168` | Non-Euclidean k-NN via monotone transforms + refinement |
| **JUNO** (Zihan Liu et al.) | ASPLOS 2024 | `arXiv:2312.01712` | High-D PQ-codebook ANN pruning (RT + Tensor cores) |
| **JUNO++** (Zihan Liu et al.) | ACM TACO 2025 | DOI `10.1145/3768585` | **2.2×–8.5× ANNS** & **-46% $Q\cdot K^T$ latency** in LLM sparse attention |
| **RTOD** (Ziming Wang et al.) | IEEE TKDE 2024 | DOI `10.1109/TKDE.2024.3453901` | Distance-based outlier detection |
| **RT-RkNN** (Bai et al.) | 2026 | `arXiv:2605.26671` | Spatial reverse k-NN |
| **RT-HiSS** (Munugala & Gowanlock) | 2026 | `arXiv:2609.01975` | Exact high-D vector similarity search (up to **8.37×** over GPU SOTA) |
| **Spectral-AI** (Jordi Silvestre Lopez) | 2026 | `github.com/JordiSilvestre/Spectral-AI` | 3D-projected LLM **MoE expert routing** (already benchmarked on RTX 5070 Ti!) |
| **3DGRT** (NVIDIA) | SIGGRAPH 2024 | — | Differentiable ray tracing of 3D Gaussians (vs **Radiant Foam** 2025 Voronoi shader-based RT) |

### B. Databases / Indexing / Spatial Computing
- **RTX Beyond Ray Tracing** (Wald et al., HPG 2019 — tet-mesh point location)
- **RTIndeX** (Henneberg & Schuhknecht, VLDB 2023, `arXiv:2303.01139` — 1D DB keys mapped to 3D triangles)
- **RTXRMQ** (`arXiv:2306.03282`, FGCS 2024), **RTScan** (VLDB 2024), **RayJoin** (ICS 2024), **RTCUDB** (`arXiv:2412.09337`), **LibRTS** (PPoPP 2025), **RayBooster** (VLDB 2026, Apache SedonaDB)
- **2026 Survey:** *Ray Tracing Cores for General-Purpose Computing* (`arXiv:2603.28771`)
- **Skeptical Counterpoint:** *Raster is Faster: Rethinking Ray Tracing in Database Indexing* (Doraiswamy & Haritsa, CIDR 2026)

### C. Near-Misses / Inverses
- **Ha et al. (MICRO 2024):** Proposed *modified simulated* GPU silicon (TTAs) for decision trees — not commercial RT cores.
- **N-BVH** (Weier et al., SIGGRAPH 2024, `arXiv:2405.16237`) & Alex Nichol (*Rendering 3D Models as Decision Trees*): the **inverse** (using ML/trees to compress 3D graphics meshes).

### D. Confirmed Unclaimed Gap
Zero papers, repos, or posts as of Dec 2026 compile a trained supervised ML classifier (**Oblique GBDT / Decision Forest / ReLU Polytope MLP**) into an inspectable **3D triangle mesh (`.glb`/`.obj`)** executed via pure hardware ray-triangle intersection on unmodified commercial RT cores — **now implemented in `01-rt-polytope/`**.

---

## 2. Pure-Triangle Mathematical Encodings (Zero Custom AABB Shaders)

1. **First-Hit Shared-Wall Polyhedral Partition (Implemented in `01-rt-polytope/`):**
   - Triangulate every internal boundary wall $F = \partial C_{\text{neg}} \cap \partial C_{\text{pos}}$ of a polyhedral partition of $[-1, 1]^3$ **once** via exact float64 Sutherland-Hodgman BSP clipping with normal pointing $C_{\text{neg}} \to C_{\text{pos}}$.
   - Cast 1 opaque ray from $\mathbf{o} = \mathbf{x} \in [-0.95, 0.95]^3$ along fixed irrational direction $\mathbf{d} = (0.37139, 0.55709, 0.74278)$.
   - Closest hit is guaranteed to be an exit wall of the enclosing cell $C_k$; 1-bit hardware `isFrontFace` selects side:
     $$\text{leaf}(\mathbf{x}) = \text{isFrontFace}\ ?\ \text{cell\_pos}[\text{primIdx}]\ :\ \text{cell\_neg}[\text{primIdx}]$$
   - Scales to high-$D$ (`784D` MNIST) with zero SM matmul via **Subspace-3D Oblique GBDT** (each tree operates on 3 selected raw features and occupies a disjoint cube cell in a shared BVH).

2. **Polar-Polytope Dual Convex Hull (Exact Pure-Triangle 3D MIPS):**
   - For $K$ unit prototypes $\mathbf{w}_k \in \mathbb{R}^3$, form the convex polytope bounded by tangent planes $\mathbf{w}_k \cdot \mathbf{p} = 1$.
   - Cast 1 ray from $\mathbf{o} = \mathbf{0}$ with $\mathbf{d} = \mathbf{x}$. Plane hit distance is $t_k = 1 / (\mathbf{w}_k \cdot \mathbf{x})$, so hardware closest-hit ($t_{\min} > 0$) computes **exact $\arg\max_k (\mathbf{w}_k \cdot \mathbf{x})$** in $O(\log K)$ without bounding spheres, radius tuning, or CUDA refinement!

3. **Exact ReLU MLP 3D Linear Regions:**
   - Any 3D-input ReLU MLP partitions $\mathbb{R}^3$ into convex linear polytopes (affine map $A_k \mathbf{x} + \mathbf{b}_k$ per cell). Compilable with the exact same First-Hit Shared-Wall primitive, though region count grows exponentially with width/depth.

---

## 3. The 5 Real Hardware Traps (Blackwell RTX 5070 Ti Context)

1. **Opaque BVH Black Box:** Neither Vulkan (`VK_KHR_acceleration_structure`) nor OptiX allows writing custom decision-tree nodes directly into hardware BVH memory. The driver runs its own SAH builder over your primitives; overlapping geometry degrades traversal toward $O(N)$. *(Our BSP-clipped disjoint crystal cells prevent overlap.)*
2. **3D `float32` Dimensionality Wall:** Hardware rays are fixed to 3D `float32` (24-bit mantissa; grazing-plane edge cases exist — measured at `0.0041%` of rays on MNIST in our prototype, causing `0.000%` prediction mismatch).
3. **"0% SM" Is Physically Impossible (Unlike NVDEC):** NVIDIA embeds 1 RT Core (TTU) **inside each SM** (driven via undocumented `TTUOPEN`/`TTUGO`/`TTUCLOSE` SASS ops, Purdue *EoSS*), and BVH fetches pass through the SM's unified **`L1TEX`** cache. Our own RTX 5070 Ti multi-queue co-execution benchmark confirmed this: **`0.99×` overlap** under 100% SM saturation (`1.11×` on smaller workloads). Never claim "0% SM" — claim **"0% Tensor Cores, 0% classification math on ALU"**.
4. **Performance Ceiling vs Tensor Cores & cuML FIL:**
   - RTX 5070 Ti specs: 70 SMs, 70 4th-gen RT Cores (**4 ray-box + 8 ray-tri/clk/SM** = 1.373T ray-tri/s peak, 2× Ada's ray-tri), 43.9 TFLOPS FP32, ~175 dense FP16 TFLOPS / 1,406 sparse FP4 TOPS Tensor.
   - For shallow decision trees (depth 5–6), direct ALU tree evaluation is still faster (`64.18M` vs `43.08M` MNIST img/s in our own measurement) because 6 `dot()` ops cost fewer cycles than a full BVH roundtrip. RT Cores genuinely beat ALU when **spatial/polyhedral lookup complexity is $O(K)$ on ALU vs $O(\log K)$ in BVH** (large $K \ge 512$ codebooks/Voronoi/Polar-Polytopes or native 3D radius queries).
5. **Consumer Hardware Profiling Limits:** Direct `rtcore__cycles_executed` counters require Nsight Graphics Pro (NDA). Public proof relies on: (a) **same-mesh Software-BVH comparison** (we measured **`17.84×–24.20×` speedup** for identical rays & output), (b) `VK_KHR_pipeline_executable_properties` shader stats, and (c) Nsight Graphics Ray Tracing Inspector.

---

## 4. Brutally Honest Production Verdict

- **Production-deployed uses of RT Cores for AI (2026):** 3D LiDAR / Point Cloud neural nets (`PointNet++` ball queries), Vector Search / Product Quantization / Long-Context LLM Sparse Attention (`JUNO++`, `RT-HiSS`), and 3D Gaussian Ray Tracing (`3DGRT`). All of these already have published academic systems.
- **`01-rt-polytope` (ML-to-3D-Mesh Compiler):** Not a production replacement for Tensor Cores or XGBoost (`cuML FIL`). Its value is being a **mathematically exact (`100.00%` prediction match on MNIST), inspectable 3D decision-geometry compiler (`.glb` crystal mesh traced by 256 hardware rays), with honest GPU ALU and SW-BVH baselines.**
