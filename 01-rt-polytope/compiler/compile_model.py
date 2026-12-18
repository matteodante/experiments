#!/usr/bin/env python3
"""
RT-Polytope Compiler: Trains a Subspace-3D Oblique GBDT ("Polytope Forest")
and compiles every learned decision boundary into an exact, watertight 3D
triangle mesh (.rtm binary for Vulkan RT Cores + .glb/.obj for Blender/3D viewers).

Key property: ZERO classification math runs on GPU ALU/Tensor cores.
Every tree m lives as a faceted 3D polyhedral crystal in [-1, 1]^3 at world
offset_m. Every internal decision wall separating leaf C_neg and leaf C_pos is
triangulated ONCE with normal pointing C_neg -> C_pos.

At inference time, firing 1 hardware ray from o = offset_m + (x_a, x_b, x_c)
in fixed irrational direction d hits an exit wall of the enclosing leaf cell
first. Hardware closest-hit returns (primIdx, isFrontFace):
    leaf = isFrontFace ? cell_pos[primIdx] : cell_neg[primIdx]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# Fixed irrational-like unit direction to avoid edge/parallel degeneracies
RAY_DIR = np.array([0.3713906763541037, 0.5570860145311556, 0.7427813527082074], dtype=np.float64)
RAY_DIR /= np.linalg.norm(RAY_DIR)

# Crisp 10-class jewel/neon palette (RGBA float) for .glb crystal visualization
CLASS_PALETTE = np.array([
    [0.10, 0.75, 0.98, 0.58],  # 0: cyan
    [0.98, 0.35, 0.25, 0.58],  # 1: coral red
    [0.20, 0.90, 0.48, 0.58],  # 2: emerald
    [0.98, 0.78, 0.12, 0.58],  # 3: gold
    [0.68, 0.38, 0.98, 0.58],  # 4: violet
    [0.98, 0.32, 0.72, 0.58],  # 5: magenta
    [0.18, 0.92, 0.85, 0.58],  # 6: turquoise
    [0.99, 0.55, 0.14, 0.58],  # 7: amber
    [0.45, 0.62, 0.99, 0.58],  # 8: cobalt
    [0.75, 0.96, 0.22, 0.58],  # 9: lime
], dtype=np.float32)

# Precompute 12 Fibonacci-hemisphere oblique candidate unit normals
def _fibonacci_normals(n: int = 12) -> np.ndarray:
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    dirs = []
    for i in range(n):
        z = (i + 0.5) / n  # upper hemisphere [0, 1]
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = 2.0 * math.pi * i / golden
        v = np.array([r * math.cos(theta), r * math.sin(theta), z], dtype=np.float64)
        v /= np.linalg.norm(v)
        dirs.append(v)
    return np.array(dirs, dtype=np.float64)

BASE_CANDIDATE_NORMALS = np.vstack([
    np.eye(3, dtype=np.float64),
    _fibonacci_normals(14),
])


@dataclass
class ObliqueNode:
    depth: int
    is_leaf: bool = False
    w: Optional[np.ndarray] = None  # unit normal in R^3
    b: float = 0.0                  # left iff w.x + b <= 0
    left: Optional["ObliqueNode"] = None
    right: Optional["ObliqueNode"] = None
    leaf_id: int = -1               # global leaf index
    logits: Optional[np.ndarray] = None  # shape [C]
    node_id: int = -1               # global internal node index


def softmax(F: np.ndarray) -> np.ndarray:
    Fm = F - np.max(F, axis=1, keepdims=True)
    e = np.exp(Fm)
    return e / np.sum(e, axis=1, keepdims=True)


def select_3_features(
    X: np.ndarray,
    G: np.ndarray,
    active_feats: np.ndarray,
    rng: np.random.Generator,
    colsample: float = 0.35,
) -> Tuple[int, int, int]:
    """Pick 3 diverse, high-gradient-signal raw features via fast residualized correlation."""
    n_active = len(active_feats)
    if n_active <= 3:
        feats = list(active_feats)
        while len(feats) < 3:
            feats.append(feats[-1])
        return int(feats[0]), int(feats[1]), int(feats[2])

    k = max(6, int(n_active * colsample))
    k = min(k, n_active)
    cand = rng.choice(active_feats, size=k, replace=False)

    Xc = X[:, cand]
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    var = np.sum(Xc * Xc, axis=0) + 1e-8

    G_rem = G.copy()
    chosen_local: List[int] = []
    chosen_global: List[int] = []

    for step in range(3):
        # Single BLAS GEMM: [k, C]
        proj = Xc.T @ G_rem
        scores = np.sum(proj * proj, axis=1) / var
        for idx in chosen_local:
            scores[idx] = -1.0

        # Pick among top-2 with slight randomness for ensemble diversity
        top_k = min(3 if step == 0 else 2, k - len(chosen_local))
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_scores = np.maximum(scores[top_idx], 1e-12)
        probs = top_scores / np.sum(top_scores)
        pick = int(rng.choice(top_idx, p=probs))

        chosen_local.append(pick)
        chosen_global.append(int(cand[pick]))

        # Residualize G_rem against chosen feature column so next feature is complementary
        col = Xc[:, pick]
        denom = float(np.dot(col, col)) + 1e-8
        beta = (col @ G_rem) / denom  # [C]
        G_rem = G_rem - np.outer(col, beta)

    return chosen_global[0], chosen_global[1], chosen_global[2]


def find_best_oblique_split(
    X3: np.ndarray,
    G: np.ndarray,
    H: np.ndarray,
    l2_reg: float,
    min_leaf: int,
    n_quantiles: int = 16,
) -> Optional[Tuple[np.ndarray, float, float, np.ndarray]]:
    """
    Find optimal 3D oblique hyperplane w.x + b = 0 maximizing multi-class Newton gain.
    Combines coordinate axes, Fibonacci-sphere normals, and Hessian-weighted Ridge/LDA normals.
    """
    n = X3.shape[0]
    if n < 2 * min_leaf:
        return None

    G_tot = np.sum(G, axis=0)
    H_tot = np.sum(H, axis=0)
    parent_score = float(np.sum((G_tot * G_tot) / (H_tot + l2_reg)))

    # Build node-adaptive oblique normals via 3x3 Ridge-Newton solve on top gradient classes
    X_mean = X3.mean(axis=0)
    Xc = X3 - X_mean
    adaptive_normals = []

    class_energy = np.sum(G * G, axis=0)
    top_classes = np.argsort(class_energy)[::-1][:3]
    I3 = 1e-2 * np.eye(3, dtype=np.float64)
    for c in top_classes:
        if class_energy[c] < 1e-12:
            continue
        hc = H[:, c]
        gc = G[:, c]
        # (Xc^T diag(hc) Xc + reg*I) w = Xc^T gc
        A = (Xc * hc[:, None]).T @ Xc + I3
        rhs = Xc.T @ gc
        try:
            w = np.linalg.solve(A, rhs)
            norm = float(np.linalg.norm(w))
            if norm > 1e-9:
                adaptive_normals.append(w / norm)
        except np.linalg.LinAlgError:
            pass

    # Also top SVD direction of Xc^T G (multi-class linear discriminant direction)
    try:
        M = Xc.T @ G  # [3, C]
        U, S, _ = np.linalg.svd(M, full_matrices=False)
        for j in range(min(2, U.shape[1])):
            if S[j] > 1e-9:
                w = U[:, j]
                adaptive_normals.append(w / np.linalg.norm(w))
    except np.linalg.LinAlgError:
        pass

    if adaptive_normals:
        W = np.vstack([BASE_CANDIDATE_NORMALS, np.array(adaptive_normals, dtype=np.float64)])
    else:
        W = BASE_CANDIDATE_NORMALS

    # Project all samples onto all candidate normals at once: [n, K]
    Z = X3 @ W.T

    best_gain = 1e-7
    best_w = None
    best_b = 0.0
    best_left_mask = None

    q_probs = np.linspace(1.0 / (n_quantiles + 1), n_quantiles / (n_quantiles + 1), n_quantiles)

    for k in range(W.shape[0]):
        z = Z[:, k]
        z_min = float(z.min())
        z_max = float(z.max())
        if z_max - z_min < 1e-5:
            continue

        order = np.argsort(z, kind="mergesort")
        zs = z[order]
        Gs = G[order]
        Hs = H[order]

        # Prefix sums for instant O(1) gain evaluation at any split position
        G_cum = np.cumsum(Gs, axis=0)
        H_cum = np.cumsum(Hs, axis=0)

        # Evaluate candidate cut indices at quantiles (snap to exact gap between distinct values)
        raw_cuts = np.unique((q_probs * n).astype(np.int64))
        for cut in raw_cuts:
            if cut < min_leaf or cut > n - min_leaf:
                continue
            # Ensure strictly separated values so threshold sits cleanly in a gap
            if zs[cut] - zs[cut - 1] < 1e-6:
                # Advance to next distinct value within bounds
                nxt = cut
                while nxt < n - min_leaf and zs[nxt] - zs[nxt - 1] < 1e-6:
                    nxt += 1
                if nxt >= n - min_leaf or zs[nxt] - zs[nxt - 1] < 1e-6:
                    continue
                cut = nxt

            GL = G_cum[cut - 1]
            HL = H_cum[cut - 1]
            GR = G_tot - GL
            HR = H_tot - HL

            gain = 0.5 * (
                float(np.sum((GL * GL) / (HL + l2_reg)))
                + float(np.sum((GR * GR) / (HR + l2_reg)))
                - parent_score
            )
            if gain > best_gain:
                thresh = 0.5 * (float(zs[cut - 1]) + float(zs[cut]))
                best_gain = gain
                best_w = W[k].copy()
                best_b = -thresh
                # Note: recompute mask cleanly at end
                best_left_mask = (z <= thresh)

    if best_w is None:
        return None
    # Verify exact split counts under final float32-compatible plane
    best_w = best_w.astype(np.float64)
    best_w /= np.linalg.norm(best_w)
    if int(np.sum(best_left_mask)) < min_leaf or int(np.sum(~best_left_mask)) < min_leaf:
        return None
    return best_w, float(best_b), best_gain, best_left_mask


def build_oblique_tree(
    X3: np.ndarray,
    G: np.ndarray,
    H: np.ndarray,
    max_depth: int,
    min_leaf: int,
    l2_reg: float,
    lr: float,
    leaf_counter: List[int],
    node_counter: List[int],
) -> ObliqueNode:
    def _rec(idx: np.ndarray, depth: int) -> ObliqueNode:
        node = ObliqueNode(depth=depth)
        if depth >= max_depth or len(idx) < 2 * min_leaf:
            node.is_leaf = True
            node.leaf_id = leaf_counter[0]
            leaf_counter[0] += 1
            Gs = np.sum(G[idx], axis=0)
            Hs = np.sum(H[idx], axis=0)
            node.logits = (-lr * Gs / (Hs + l2_reg)).astype(np.float32)
            return node

        res = find_best_oblique_split(X3[idx], G[idx], H[idx], l2_reg=l2_reg, min_leaf=min_leaf)
        if res is None:
            node.is_leaf = True
            node.leaf_id = leaf_counter[0]
            leaf_counter[0] += 1
            Gs = np.sum(G[idx], axis=0)
            Hs = np.sum(H[idx], axis=0)
            node.logits = (-lr * Gs / (Hs + l2_reg)).astype(np.float32)
            return node

        w, b, _gain, left_mask = res
        node.is_leaf = False
        node.node_id = node_counter[0]
        node_counter[0] += 1
        node.w = w
        node.b = b
        node.left = _rec(idx[left_mask], depth + 1)
        node.right = _rec(idx[~left_mask], depth + 1)
        return node

    return _rec(np.arange(X3.shape[0]), 0)


def eval_tree_batch(root: ObliqueNode, X3: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate oblique tree analytically on float64 X3 -> (leaf_ids [N], logits [N, C])."""
    n = X3.shape[0]
    leaf_ids = np.empty(n, dtype=np.int32)
    # Find C from first leaf
    cur = root
    while not cur.is_leaf:
        cur = cur.left
    C = cur.logits.shape[0]
    logits = np.empty((n, C), dtype=np.float64)

    def _eval(node: ObliqueNode, idx: np.ndarray):
        if len(idx) == 0:
            return
        if node.is_leaf:
            leaf_ids[idx] = node.leaf_id
            logits[idx] = node.logits
            return
        # Match float32 hardware plane precision
        w32 = node.w.astype(np.float32).astype(np.float64)
        b32 = float(np.float32(node.b))
        d = X3[idx] @ w32 + b32
        left_m = d <= 0.0
        _eval(node.left, idx[left_m])
        _eval(node.right, idx[~left_m])

    _eval(root, np.arange(n))
    return leaf_ids, logits


# ==============================================================================
# Exact 3D Shared-Wall BSP Mesh Compiler (Sutherland-Hodgman in float64)
# ==============================================================================

def polygon_area_3d(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    v0 = poly[0]
    e1 = poly[1:-1] - v0
    e2 = poly[2:] - v0
    c = np.cross(e1, e2)
    return 0.5 * float(np.sum(np.linalg.norm(c, axis=1)))


def clip_polygon_halfspace(
    poly: np.ndarray,
    w: np.ndarray,
    b: float,
    keep_neg: bool = True,
    eps: float = 1e-11,
) -> Optional[np.ndarray]:
    """Clip convex 3D polygon to halfspace (w.x + b <= 0 if keep_neg else >= 0)."""
    if poly is None or len(poly) < 3:
        return None
    dists = poly @ w + b
    if not keep_neg:
        dists = -dists

    # Fast paths
    if np.all(dists <= eps):
        return poly
    if np.all(dists >= -eps):
        return None

    out: List[np.ndarray] = []
    n = len(poly)
    for i in range(n):
        v1 = poly[i]
        d1 = float(dists[i])
        v2 = poly[(i + 1) % n]
        d2 = float(dists[(i + 1) % n])

        in1 = d1 <= eps
        in2 = d2 <= eps

        if in1:
            out.append(v1)
            if not in2:
                denom = d1 - d2
                if abs(denom) > 1e-15:
                    t = d1 / denom
                    t = min(max(t, 0.0), 1.0)
                    out.append(v1 + t * (v2 - v1))
        elif in2:
            denom = d1 - d2
            if abs(denom) > 1e-15:
                t = d1 / denom
                t = min(max(t, 0.0), 1.0)
                out.append(v1 + t * (v2 - v1))

    if len(out) < 3:
        return None

    # Deduplicate near-identical consecutive vertices
    cleaned: List[np.ndarray] = []
    for v in out:
        if not cleaned or float(np.linalg.norm(v - cleaned[-1])) > 1e-9:
            cleaned.append(v)
    if len(cleaned) >= 2 and float(np.linalg.norm(cleaned[0] - cleaned[-1])) <= 1e-9:
        cleaned.pop()
    if len(cleaned) < 3:
        return None

    arr = np.array(cleaned, dtype=np.float64)
    if polygon_area_3d(arr) < 1e-10:
        return None
    return arr


def make_plane_quad(w: np.ndarray, b: float, radius: float = 6.0) -> np.ndarray:
    """Create a large square lying on plane w.x + b = 0 with cross(e1, e2) aligned to +w."""
    w = w / np.linalg.norm(w)
    ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = np.cross(w, ref)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)
    v /= np.linalg.norm(v)
    # Verify cross(u, v) == +w
    if float(np.dot(np.cross(u, v), w)) < 0.0:
        u, v = v, u
    p0 = -b * w
    return np.array([
        p0 - radius * u - radius * v,
        p0 + radius * u - radius * v,
        p0 + radius * u + radius * v,
        p0 - radius * u + radius * v,
    ], dtype=np.float64)


# Outer bounding box [-1, 1]^3 planes: w.x + b <= 0 inside the cube
BOX_PLANES: List[Tuple[np.ndarray, float]] = [
    (np.array([1.0, 0.0, 0.0]), -1.0),
    (np.array([-1.0, 0.0, 0.0]), -1.0),
    (np.array([0.0, 1.0, 0.0]), -1.0),
    (np.array([0.0, -1.0, 0.0]), -1.0),
    (np.array([0.0, 0.0, 1.0]), -1.0),
    (np.array([0.0, 0.0, -1.0]), -1.0),
]

# Exact oriented square faces of [-1, 1]^3 with outward normal n_out (cross(e1, e2) == +n_out)
BOX_FACES: List[Tuple[np.ndarray, np.ndarray]] = [
    (np.array([1.0, 0.0, 0.0]), np.array([[1,-1,-1],[1,1,-1],[1,1,1],[1,-1,1]], dtype=np.float64)),
    (np.array([-1.0, 0.0, 0.0]), np.array([[-1,-1,-1],[-1,-1,1],[-1,1,1],[-1,1,-1]], dtype=np.float64)),
    (np.array([0.0, 1.0, 0.0]), np.array([[-1,1,-1],[-1,1,1],[1,1,1],[1,1,-1]], dtype=np.float64)),
    (np.array([0.0, -1.0, 0.0]), np.array([[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1]], dtype=np.float64)),
    (np.array([0.0, 0.0, 1.0]), np.array([[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=np.float64)),
    (np.array([0.0, 0.0, -1.0]), np.array([[-1,-1,-1],[-1,1,-1],[1,1,-1],[1,-1,-1]], dtype=np.float64)),
]


def clip_polygon_down_tree(poly: np.ndarray, node: ObliqueNode) -> List[Tuple[np.ndarray, int]]:
    """Recursively clip a planar polygon down a subtree, tagging each piece with its leaf_id."""
    if poly is None or len(poly) < 3:
        return []
    if node.is_leaf:
        return [(poly, node.leaf_id)]

    w32 = node.w.astype(np.float32).astype(np.float64)
    b32 = float(np.float32(node.b))

    out: List[Tuple[np.ndarray, int]] = []
    p_left = clip_polygon_halfspace(poly, w32, b32, keep_neg=True)
    if p_left is not None:
        out.extend(clip_polygon_down_tree(p_left, node.left))
    p_right = clip_polygon_halfspace(poly, w32, b32, keep_neg=False)
    if p_right is not None:
        out.extend(clip_polygon_down_tree(p_right, node.right))
    return out


def compile_tree_to_triangles(
    root: ObliqueNode,
    tree_id: int,
    offset: np.ndarray,
    out_verts: List[np.ndarray],
    out_cells: List[Tuple[int, int]],
    out_meta: List[Tuple[int, int]],
) -> int:
    """Compile one oblique 3D decision tree into watertight, non-duplicated shared-wall triangles."""
    tri_count = 0

    def _emit_poly(poly: np.ndarray, normal: np.ndarray, cell_pos: int, cell_neg: int, depth: int, is_outer: int):
        nonlocal tri_count
        if len(poly) < 3:
            return
        # Ensure winding aligns with +normal
        v0 = poly[0]
        # Compute polygon normal via Newell / fan check
        fan_n = np.zeros(3, dtype=np.float64)
        for i in range(1, len(poly) - 1):
            fan_n += np.cross(poly[i] - v0, poly[i + 1] - v0)
        if float(np.dot(fan_n, normal)) < 0.0:
            poly = poly[::-1]
            v0 = poly[0]

        flags = (depth & 0xFF) | ((is_outer & 1) << 8)
        for i in range(1, len(poly) - 1):
            a = poly[0]
            b = poly[i]
            c = poly[i + 1]
            area2 = float(np.linalg.norm(np.cross(b - a, c - a)))
            if area2 < 1e-10:
                continue
            tri = np.vstack([a + offset, b + offset, c + offset]).astype(np.float32)
            out_verts.append(tri)
            out_cells.append((cell_pos, cell_neg))
            out_meta.append((tree_id, flags))
            tri_count += 1

    def _rec_internal(node: ObliqueNode, ancestor_planes: List[Tuple[np.ndarray, float]]):
        if node.is_leaf:
            return
        w32 = node.w.astype(np.float32).astype(np.float64)
        b32 = float(np.float32(node.b))

        poly = make_plane_quad(w32, b32, radius=6.0)
        for pw, pb in ancestor_planes:
            poly = clip_polygon_halfspace(poly, pw, pb, keep_neg=True)
            if poly is None:
                break

        if poly is not None:
            neg_pieces = clip_polygon_down_tree(poly, node.left)
            for p_neg, leaf_neg in neg_pieces:
                pos_pieces = clip_polygon_down_tree(p_neg, node.right)
                for p_both, leaf_pos in pos_pieces:
                    _emit_poly(p_both, w32, cell_pos=leaf_pos, cell_neg=leaf_neg, depth=node.depth, is_outer=0)

        _rec_internal(node.left, ancestor_planes + [(w32, b32)])
        _rec_internal(node.right, ancestor_planes + [(-w32, -b32)])

    _rec_internal(root, list(BOX_PLANES))

    # Emit 6 outer crystal boundary walls (normal outward, cell_pos = -1, cell_neg = leaf)
    for n_out, face_quad in BOX_FACES:
        pieces = clip_polygon_down_tree(face_quad, root)
        for p_face, leaf_neg in pieces:
            _emit_poly(p_face, n_out, cell_pos=-1, cell_neg=leaf_neg, depth=0, is_outer=1)

    return tri_count


def cpu_ray_verify(
    verts: np.ndarray,
    cells: np.ndarray,
    meta: np.ndarray,
    tree_offsets: np.ndarray,
    tree_feats: np.ndarray,
    test_X: np.ndarray,
    ref_leaf_ids: np.ndarray,
    n_check_trees: int = 8,
    n_check_samples: int = 80,
) -> Tuple[int, int]:
    """Exact CPU Möller-Trumbore verification of our First-Hit Shared-Wall formula."""
    T = len(tree_offsets)
    check_trees = np.linspace(0, T - 1, min(T, n_check_trees), dtype=int)
    check_samples = np.linspace(0, len(test_X) - 1, min(len(test_X), n_check_samples), dtype=int)

    d = RAY_DIR.astype(np.float32).astype(np.float64)
    matches = 0
    total = 0

    for t in check_trees:
        mask = meta[:, 0] == t
        tv = verts[mask].astype(np.float64)  # [M, 3, 3]
        tc = cells[mask]                     # [M, 2]
        v0 = tv[:, 0]
        e1 = tv[:, 1] - v0
        e2 = tv[:, 2] - v0
        normals = np.cross(e1, e2)
        h = np.cross(d[None, :], e2)
        a = np.sum(e1 * h, axis=1)
        valid_a = np.abs(a) > 1e-12
        f = np.where(valid_a, 1.0 / np.where(valid_a, a, 1.0), 0.0)

        fa, fb, fc = tree_feats[t]
        off = tree_offsets[t].astype(np.float64)

        for s_idx in check_samples:
            o = off + np.array([test_X[s_idx, fa], test_X[s_idx, fb], test_X[s_idx, fc]], dtype=np.float64)
            s = o[None, :] - v0
            u = f * np.sum(s * h, axis=1)
            q = np.cross(s, e1)
            v = f * np.sum(d[None, :] * q, axis=1)
            t_hit = f * np.sum(e2 * q, axis=1)

            hit = valid_a & (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0 + 1e-7) & (t_hit >= 0.0)
            total += 1
            if not np.any(hit):
                continue
            hit_indices = np.where(hit)[0]
            best = hit_indices[int(np.argmin(t_hit[hit_indices]))]
            is_front = float(np.dot(d, normals[best])) < 0.0
            pred_leaf = int(tc[best, 0] if is_front else tc[best, 1])
            if pred_leaf == int(ref_leaf_ids[s_idx, t]):
                matches += 1

    return matches, total


# ==============================================================================
# Pure-Python glTF 2.0 (.glb) Exporter (Openable directly in Blender / 3D Viewer)
# ==============================================================================

def export_glb(
    path: Path,
    verts: np.ndarray,
    cells: np.ndarray,
    meta: np.ndarray,
    leaf_logits: np.ndarray,
    include_outer: bool = False,
) -> None:
    """
    Export compiled decision-boundary triangles as a valid binary glTF 2.0 (.glb)
    with per-vertex class colors and normals so the model can be inspected directly
    in Blender / Three.js / Windows 3D Viewer.
    """
    if include_outer:
        sel = np.ones(len(verts), dtype=bool)
    else:
        # Internal oblique decision walls look like pure faceted crystals!
        sel = ((meta[:, 1] >> 8) & 1) == 0
        if not np.any(sel):
            sel = np.ones(len(verts), dtype=bool)

    tv = verts[sel].astype(np.float32)  # [M, 3, 3]
    tc = cells[sel]                     # [M, 2]
    tm = meta[sel]                      # [M, 2]
    M = tv.shape[0]

    # Compute flat face normals
    e1 = tv[:, 1] - tv[:, 0]
    e2 = tv[:, 2] - tv[:, 0]
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    fn = (fn / fn_len).astype(np.float32)

    # Color each wall by blending the dominant predicted classes on both sides
    leaf_cls = np.argmax(leaf_logits, axis=1)
    n_pal = len(CLASS_PALETTE)
    colors = np.empty((M, 4), dtype=np.float32)
    for i in range(M):
        cp, cn = int(tc[i, 0]), int(tc[i, 1])
        is_out = (int(tm[i, 1]) >> 8) & 1
        if is_out:
            colors[i] = [0.75, 0.85, 0.95, 0.14]
        else:
            c1 = CLASS_PALETTE[leaf_cls[cn] % n_pal]
            c2 = CLASS_PALETTE[leaf_cls[cp] % n_pal] if cp >= 0 else c1
            col = 0.5 * (c1 + c2)
            # Highlight deeper splits slightly brighter
            depth = int(tm[i, 1]) & 0xFF
            col[:3] = np.clip(col[:3] * (0.85 + 0.05 * depth), 0.0, 1.0)
            col[3] = 0.62
            colors[i] = col

    pos_flat = tv.reshape(-1, 3).astype(np.float32)
    norm_flat = np.repeat(fn, 3, axis=0).astype(np.float32)
    col_flat = np.repeat(colors, 3, axis=0).astype(np.float32)

    pos_bytes = pos_flat.tobytes()
    norm_bytes = norm_flat.tobytes()
    col_bytes = col_flat.tobytes()

    bin_blob = pos_bytes + norm_bytes + col_bytes
    while len(bin_blob) % 4 != 0:
        bin_blob += b"\x00"

    pmin = pos_flat.min(axis=0).tolist()
    pmax = pos_flat.max(axis=0).tolist()
    vcount = pos_flat.shape[0]

    gltf = {
        "asset": {"version": "2.0", "generator": "rt-polytope-compiler"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "PolytopeForest"}],
        "materials": [{
            "name": "DecisionCrystal",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.12,
                "roughnessFactor": 0.25,
            },
            "alphaMode": "BLEND",
            "doubleSided": True,
        }],
        "meshes": [{
            "name": "DecisionBoundaries",
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2},
                "material": 0,
                "mode": 4,
            }],
        }],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(norm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes) + len(norm_bytes), "byteLength": len(col_bytes), "target": 34962},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": vcount, "type": "VEC3", "min": pmin, "max": pmax},
            {"bufferView": 1, "componentType": 5126, "count": vcount, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": vcount, "type": "VEC4"},
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)


def serialize_nodes(trees: List[ObliqueNode], num_nodes: int) -> np.ndarray:
    """Pack all internal oblique tree nodes for the fair Software-Tree GPU baseline."""
    # Each node = 8 floats/ints (32 bytes): wx, wy, wz, b, left(i32), right(i32), pad0, pad1
    raw = bytearray(num_nodes * 32)

    def _pack(node: ObliqueNode) -> int:
        if node.is_leaf:
            return ~node.leaf_id  # negative encodes leaf_id
        left_ref = _pack(node.left)
        right_ref = _pack(node.right)
        w32 = node.w.astype(np.float32)
        b32 = float(np.float32(node.b))
        struct.pack_into("<ffffiiii", raw, node.node_id * 32,
                         float(w32[0]), float(w32[1]), float(w32[2]), b32,
                         left_ref, right_ref, 0, 0)
        return node.node_id

    for root in trees:
        _pack(root)
    return raw


def load_dataset(name: str, data_dir: Path):
    from sklearn.model_selection import train_test_split
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / f"{name}.npz"

    if cache_path.exists():
        d = np.load(cache_path)
        return d["X_train"], d["y_train"], d["X_test"], d["y_test"]

    if name == "digits":
        from sklearn.datasets import load_digits
        ds = load_digits()
        X = ds.data.astype(np.float32)
        y = ds.target.astype(np.int32)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
    elif name == "mnist":
        import urllib.request
        npz_tmp = data_dir / "mnist_keras.npz"
        if not npz_tmp.exists():
            print("[data] Downloading MNIST (11 MB)...")
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
                npz_tmp,
            )
        m = np.load(npz_tmp)
        X_train = m["x_train"].reshape(-1, 784).astype(np.float32)
        y_train = m["y_train"].astype(np.int32)
        X_test = m["x_test"].reshape(-1, 784).astype(np.float32)
        y_test = m["y_test"].astype(np.int32)
    elif name == "fashion":
        from sklearn.datasets import fetch_openml
        print("[data] Downloading Fashion-MNIST via OpenML...")
        ds = fetch_openml("Fashion-MNIST", version=1, as_frame=False, parser="liac-arff", data_home=str(data_dir))
        X = ds.data.astype(np.float32)
        y = ds.target.astype(np.int32)
        X_train, y_train = X[:60000], y[:60000]
        X_test, y_test = X[60000:], y[60000:]
    elif name == "covertype":
        from sklearn.datasets import fetch_covtype
        print("[data] Downloading Covertype via sklearn...")
        ds = fetch_covtype(data_home=str(data_dir))
        X = ds.data.astype(np.float32)
        y = (ds.target - 1).astype(np.int32)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=20000, train_size=80000, random_state=42, stratify=y
        )
    else:
        raise ValueError(f"Unknown dataset: {name}")

    np.savez_compressed(cache_path, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
    return X_train, y_train, X_test, y_test


def normalize_features(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale features strictly into [-0.95, 0.95] so points never touch [-1, 1]^3 outer walls."""
    fmin = X_train.min(axis=0).astype(np.float64)
    fmax = X_train.max(axis=0).astype(np.float64)
    span = fmax - fmin
    inv = np.where(span > 1e-8, 1.90 / np.where(span > 1e-8, span, 1.0), 0.0)

    Xtr_n = np.clip((X_train.astype(np.float64) - fmin) * inv - 0.95, -0.95, 0.95)
    Xte_n = np.clip((X_test.astype(np.float64) - fmin) * inv - 0.95, -0.95, 0.95)
    # Cast through float32 so training/reference/GPU share identical coordinates!
    Xtr_n = Xtr_n.astype(np.float32).astype(np.float64)
    Xte_n = Xte_n.astype(np.float32).astype(np.float64)
    scale_table = np.stack([fmin.astype(np.float32), inv.astype(np.float32)], axis=1)
    return Xtr_n, Xte_n, scale_table


def main():
    parser = argparse.ArgumentParser(description="Train & compile Polytope Forest to 3D Mesh (.rtm + .glb)")
    parser.add_argument("--dataset", choices=["digits", "mnist", "fashion", "covertype"], default="digits")
    parser.add_argument("--trees", type=int, default=64)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.18)
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--min-leaf", type=int, default=12)
    parser.add_argument("--subsample", type=float, default=0.6)
    parser.add_argument("--colsample", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="artifacts")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path("data")

    X_train_raw, y_train, X_test_raw, y_test = load_dataset(args.dataset, data_dir)
    X_train, X_test, scale_table = normalize_features(X_train_raw, X_test_raw)

    N_train, D = X_train.shape
    N_test = X_test.shape[0]
    C = int(max(y_train.max(), y_test.max()) + 1)
    print(f"[dataset={args.dataset}] train={N_train} test={N_test} D={D} C={C}")

    # Active non-constant features
    active_feats = np.where(X_train.std(axis=0) > 1e-4)[0]
    print(f"[features] {len(active_feats)}/{D} active non-constant features")

    # One-hot labels + class log-prior initialization
    Y_oh = np.eye(C, dtype=np.float64)[y_train]
    class_counts = np.bincount(y_train, minlength=C).astype(np.float64) + 1.0
    base_logits = np.log(class_counts / class_counts.sum()).astype(np.float32)

    F_train = np.tile(base_logits.astype(np.float64), (N_train, 1))
    F_test = np.tile(base_logits.astype(np.float64), (N_test, 1))

    rng = np.random.default_rng(args.seed)
    trees: List[ObliqueNode] = []
    tree_feats: List[Tuple[int, int, int]] = []
    leaf_counter = [0]
    node_counter = [0]
    ref_leaf_ids = np.empty((N_test, args.trees), dtype=np.uint32)

    sub_n = min(N_train, max(1024, int(N_train * args.subsample)))
    if N_train <= 4000:
        sub_n = N_train

    t_train = time.perf_counter()
    for m in range(args.trees):
        P = softmax(F_train)
        G = P - Y_oh
        H = np.maximum(P * (1.0 - P), 1e-4)

        if sub_n < N_train:
            s_idx = rng.choice(N_train, size=sub_n, replace=False)
            Xs, Gs, Hs = X_train[s_idx], G[s_idx], H[s_idx]
        else:
            Xs, Gs, Hs = X_train, G, H

        fa, fb, fc = select_3_features(Xs, Gs, active_feats, rng, colsample=args.colsample)
        tree_feats.append((fa, fb, fc))

        X3_sub = Xs[:, [fa, fb, fc]]
        root = build_oblique_tree(
            X3_sub, Gs, Hs,
            max_depth=args.depth,
            min_leaf=args.min_leaf,
            l2_reg=args.l2,
            lr=args.lr,
            leaf_counter=leaf_counter,
            node_counter=node_counter,
        )
        trees.append(root)

        # Update train & test logits
        _, tr_logits = eval_tree_batch(root, X_train[:, [fa, fb, fc]])
        te_leaves, te_logits = eval_tree_batch(root, X_test[:, [fa, fb, fc]])
        F_train += tr_logits
        F_test += te_logits
        ref_leaf_ids[:, m] = te_leaves.astype(np.uint32)

        if (m + 1) % max(1, args.trees // 8) == 0 or m == args.trees - 1:
            tr_acc = float(np.mean(np.argmax(F_train, axis=1) == y_train)) * 100.0
            te_acc = float(np.mean(np.argmax(F_test, axis=1) == y_test)) * 100.0
            elapsed = time.perf_counter() - t_train
            print(f"  tree {m+1:4d}/{args.trees} | leaves={leaf_counter[0]:6d} | train={tr_acc:5.2f}% | test={te_acc:5.2f}% | {elapsed:5.1f}s")

    ref_preds = np.argmax(F_test, axis=1).astype(np.uint32)
    final_acc = float(np.mean(ref_preds == y_test)) * 100.0
    print(f"[trained] {args.trees} oblique 3D trees | {leaf_counter[0]} leaves | {node_counter[0]} internal nodes | test acc = {final_acc:.2f}%")

    # Gather global leaf logits table
    num_leaves = leaf_counter[0]
    num_nodes = node_counter[0]
    leaf_logits = np.zeros((num_leaves, C), dtype=np.float32)

    def _collect_leaves(node: ObliqueNode):
        if node.is_leaf:
            leaf_logits[node.leaf_id] = node.logits
        else:
            _collect_leaves(node.left)
            _collect_leaves(node.right)

    for root in trees:
        _collect_leaves(root)

    # Arrange trees as a 3D crystal city on the XZ plane (pitch = 3.0 around [-1, 1]^3 cubes)
    grid_cols = int(math.ceil(math.sqrt(args.trees)))
    grid_rows = int(math.ceil(args.trees / grid_cols))
    pitch = 3.0
    tree_offsets = np.zeros((args.trees, 3), dtype=np.float32)
    for m in range(args.trees):
        col = m % grid_cols
        row = m // grid_cols
        cx = (col - 0.5 * (grid_cols - 1)) * pitch
        cz = (row - 0.5 * (grid_rows - 1)) * pitch
        tree_offsets[m] = [cx, 0.0, cz]

    # Compile every tree to exact watertight shared-wall 3D triangles!
    t_bsp = time.perf_counter()
    verts_list: List[np.ndarray] = []
    cells_list: List[Tuple[int, int]] = []
    meta_list: List[Tuple[int, int]] = []

    for m, root in enumerate(trees):
        compile_tree_to_triangles(root, m, tree_offsets[m].astype(np.float64), verts_list, cells_list, meta_list)

    verts = np.stack(verts_list, axis=0).astype(np.float32)     # [N_tri, 3, 3]
    cells = np.array(cells_list, dtype=np.int32)                # [N_tri, 2]
    meta = np.array(meta_list, dtype=np.uint32)                 # [N_tri, 2]
    num_tris = verts.shape[0]
    n_inner = int(np.sum(((meta[:, 1] >> 8) & 1) == 0))
    print(f"[bsp] Compiled {num_tris:,} triangles ({n_inner:,} internal oblique decision walls, {num_tris - n_inner:,} outer walls) in {time.perf_counter() - t_bsp:.2f}s")

    # CPU Möller-Trumbore self-verification BEFORE touching GPU!
    matches, total = cpu_ray_verify(
        verts, cells, meta, tree_offsets, np.array(tree_feats, dtype=np.int32),
        X_test, ref_leaf_ids,
    )
    print(f"[cpu-ray-verify] {matches}/{total} rays ({100.0 * matches / max(1, total):.2f}%) hit EXACT float64 leaf cell!")

    # Serialize .rtm binary
    rtm_path = out_dir / f"{args.dataset}.rtm"
    tree_nodes_bytes = serialize_nodes(trees, num_nodes)

    with open(rtm_path, "wb") as f:
        # 64-byte header (16 x u32)
        f.write(struct.pack(
            "<16I",
            0x314D5452,   # "RTM1"
            args.trees,
            D,
            C,
            num_tris,
            num_leaves,
            num_nodes,
            N_test,
            grid_cols,
            args.depth,
            0, 0, 0, 0, 0, 0,
        ))
        f.write(verts.tobytes())            # [N_tri, 3, 3] f32
        f.write(cells.tobytes())            # [N_tri, 2] i32
        f.write(meta.tobytes())             # [N_tri, 2] u32
        f.write(leaf_logits.tobytes())      # [N_leaf, C] f32

        # TreeMeta: [T] x 32 bytes (feat0, feat1, feat2, root_node, ox, oy, oz, pad)
        for m, root in enumerate(trees):
            fa, fb, fc = tree_feats[m]
            rnode = root.node_id if not root.is_leaf else (~root.leaf_id & 0xFFFFFFFF)
            ox, oy, oz = tree_offsets[m]
            f.write(struct.pack("<4I4f", fa, fb, fc, rnode, float(ox), float(oy), float(oz), 1.0))

        f.write(scale_table.astype(np.float32).tobytes())      # [D, 2] f32
        f.write(tree_nodes_bytes)                              # [N_node] x 32 bytes
        f.write(base_logits.astype(np.float32).tobytes())      # [C] f32
        f.write(X_test.astype(np.float32).tobytes())           # [N_test, D] f32
        f.write(y_test.astype(np.uint32).tobytes())            # [N_test] u32
        f.write(ref_preds.astype(np.uint32).tobytes())         # [N_test] u32
        f.write(ref_leaf_ids.astype(np.uint32).tobytes())      # [N_test, T] u32

    # Export inspectable 3D .glb crystal mesh!
    glb_path = out_dir / f"{args.dataset}_model.glb"
    export_glb(glb_path, verts, cells, meta, leaf_logits, include_outer=False)

    # Also export a single-crystal hero .glb (tree 0, centered at origin!)
    t0_mask = meta[:, 0] == 0
    t0_verts = verts[t0_mask] - tree_offsets[0][None, None, :]
    hero_glb_path = out_dir / f"{args.dataset}_crystal0.glb"
    export_glb(hero_glb_path, t0_verts, cells[t0_mask], meta[t0_mask], leaf_logits, include_outer=False)

    print(f"[saved] {rtm_path} ({rtm_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"[saved] {glb_path} ({glb_path.stat().st_size / (1024*1024):.2f} MB)  <-- open in Blender / 3D Viewer!")
    print(f"[saved] {hero_glb_path} ({hero_glb_path.stat().st_size / 1024:.1f} KB)")
    print(f"[total] {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
