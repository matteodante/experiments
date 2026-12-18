#!/usr/bin/env python3
"""Prepare compact binary datasets (MNIST, Fashion-MNIST, Covertype) for native C Zen5-FPGA trainer."""

from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path
import numpy as np


def save_bin(path: Path, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray):
    X_tr = np.ascontiguousarray(X_tr, dtype=np.uint8)
    y_tr = np.ascontiguousarray(y_tr, dtype=np.uint8)
    X_te = np.ascontiguousarray(X_te, dtype=np.uint8)
    y_te = np.ascontiguousarray(y_te, dtype=np.uint8)
    n_tr, d = X_tr.shape
    n_te = X_te.shape[0]
    c = int(max(y_tr.max(), y_te.max()) + 1)
    with open(path, "wb") as f:
        f.write(struct.pack("<6I", 0x31445A46, n_tr, n_te, d, c, 0))
        f.write(X_tr.tobytes())
        f.write(y_tr.tobytes())
        f.write(X_te.tobytes())
        f.write(y_te.tobytes())
    print(f"[saved] {path} | train={n_tr} test={n_te} D={d} C={c} ({path.stat().st_size / (1024*1024):.2f} MB)")


def load_idx_gz(url: str, cache: Path, skip_bytes: int) -> np.ndarray:
    if not cache.exists():
        print(f"[dl] {url}")
        urllib.request.urlretrieve(url, cache)
    with gzip.open(cache, "rb") as f:
        f.read(skip_bytes)
        return np.frombuffer(f.read(), dtype=np.uint8)


def main():
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. MNIST (reuse cached data/mnist_keras.npz if present, else download 11 MB)
    mnist_npz = out_dir / "mnist_keras.npz"
    if not mnist_npz.exists():
        print("[dl] MNIST 11 MB...")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
            mnist_npz,
        )
    m = np.load(mnist_npz)
    save_bin(
        out_dir / "mnist.bin",
        m["x_train"].reshape(-1, 784),
        m["y_train"],
        m["x_test"].reshape(-1, 784),
        m["y_test"],
    )

    # 2. Fashion-MNIST (direct from official Zalando GitHub raw — 29 MB total, ~2s)
    base = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
    f_xtr = load_idx_gz(f"{base}/train-images-idx3-ubyte.gz", out_dir / "f_tr_x.gz", 16).reshape(-1, 784)
    f_ytr = load_idx_gz(f"{base}/train-labels-idx1-ubyte.gz", out_dir / "f_tr_y.gz", 8)
    f_xte = load_idx_gz(f"{base}/t10k-images-idx3-ubyte.gz", out_dir / "f_te_x.gz", 16).reshape(-1, 784)
    f_yte = load_idx_gz(f"{base}/t10k-labels-idx1-ubyte.gz", out_dir / "f_te_y.gz", 8)
    save_bin(out_dir / "fashion.bin", f_xtr, f_ytr, f_xte, f_yte)

    # 3. Real Tabular: UCI Covertype (54D, 7 classes, quantile-mapped to uint8 0..255)
    from sklearn.datasets import fetch_covtype
    from sklearn.model_selection import train_test_split
    print("[dl] Covertype tabular (54D, 7 classes)...")
    ds = fetch_covtype(data_home=str(out_dir))
    X = ds.data.astype(np.float32)
    y = (ds.target - 1).astype(np.uint8)
    Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=80000, test_size=20000, random_state=42, stratify=y)
    # Quantize continuous columns via train-set min/max into uint8 [0..255]
    mn = Xtr.min(axis=0)
    mx = Xtr.max(axis=0)
    span = np.where(mx - mn > 1e-8, mx - mn, 1.0)
    Xtr_u8 = np.clip(np.round((Xtr - mn) / span * 255.0), 0, 255).astype(np.uint8)
    Xte_u8 = np.clip(np.round((Xte - mn) / span * 255.0), 0, 255).astype(np.uint8)
    save_bin(out_dir / "covertype.bin", Xtr_u8, ytr, Xte_u8, yte)


if __name__ == "__main__":
    main()
