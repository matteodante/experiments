import json
import os
import time
import numpy as np
from sklearn.datasets import fetch_openml, fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from catboost import CatBoostClassifier
import xgboost as xgb
import lightgbm as lgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
ART = os.path.join(ROOT, "artifacts")
os.makedirs(DATA, exist_ok=True)
os.makedirs(ART, exist_ok=True)


def recall_at_fpr(y_true, scores, target_fpr=0.001):
    neg_scores = scores[y_true == 0]
    pos_scores = scores[y_true == 1]
    thr = np.quantile(neg_scores, 1.0 - target_fpr)
    actual_fpr = float(np.mean(neg_scores > thr))
    rec = float(np.mean(pos_scores > thr))
    return rec, actual_fpr


def bench_framework(name, fn_b1, fn_batch, n_batch, n_b1_reps=400):
    # Warmup
    for _ in range(10):
        fn_b1()
    t0 = time.perf_counter()
    for _ in range(n_b1_reps):
        fn_b1()
    b1_us = (time.perf_counter() - t0) / n_b1_reps * 1e6

    # Warmup batch
    fn_batch()
    reps = 5
    t0 = time.perf_counter()
    for _ in range(reps):
        fn_batch()
    dt = (time.perf_counter() - t0) / reps
    mps = (n_batch / dt) / 1e6
    print(f"  [{name:28s}] Batch=1: {b1_us:8.2f} us | Batch({n_batch}): {mps:7.3f} M rows/s")
    return b1_us, mps


def export_xgb_compact(booster, path):
    """Export official XGBoost trees into a compact flat binary for Pure-C clang -O3 evaluation & dudect."""
    dump = booster.get_dump(dump_format="json")
    trees = [json.loads(s) for s in dump]
    # Flatten each tree into array of nodes: (feat_idx, split_thr, left_child, right_child, leaf_val)
    out = {"n_trees": len(trees), "trees": []}
    for tr in trees:
        nodes = []
        def walk(n):
            idx = len(nodes)
            nodes.append(None)
            if "leaf" in n:
                nodes[idx] = [-1, float(n["leaf"]), -1, -1]
            else:
                f_str = n["split"]
                f_id = int(f_str[1:]) if f_str.startswith("f") else int(f_str)
                thr = float(n["split_condition"])
                yes_id = n["yes"]
                ch = {c["nodeid"]: c for c in n["children"]}
                no_id = n["no"]
                l_idx = walk(ch[yes_id])
                r_idx = walk(ch[no_id])
                nodes[idx] = [f_id, thr, l_idx, r_idx]
            return idx
        walk(tr)
        out["trees"].append(nodes)
    with open(path, "w") as f:
        json.dump(out, f)


def run_dataset(ds_name, X, y, depths=(4, 6, 7, 8), n_trees=256):
    print(f"\n============================================================")
    print(f" DATASET: {ds_name} | shape={X.shape} | pos={int(y.sum())} ({100*y.mean():.3f}%)")
    print(f"============================================================")
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.uint8)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_tr = np.ascontiguousarray(X_tr, dtype=np.float32)
    X_te = np.ascontiguousarray(X_te, dtype=np.float32)
    # Trim test set to multiple of 64 for clean SIMD batching
    n_te = (len(X_te) // 64) * 64
    X_te = X_te[:n_te]
    y_te = y_te[:n_te]

    # Save test features & labels for C
    X_te.tofile(os.path.join(DATA, f"{ds_name}_X_te.bin"))
    y_te.tofile(os.path.join(DATA, f"{ds_name}_y_te.bin"))
    meta = {"name": ds_name, "n_train": int(len(X_tr)), "n_test": int(n_te), "n_features": int(X.shape[1]), "pos_test": int(y_te.sum())}

    results = {"meta": meta, "python_baselines": {}}
    x1 = X_te[:1].copy()

    # 1. Official CatBoost models across depths
    for D in depths:
        print(f"\n--- Training Official CatBoost (T={n_trees}, Depth={D}) ---")
        cb = CatBoostClassifier(
            iterations=n_trees,
            depth=D,
            learning_rate=0.08,
            loss_function="Logloss",
            border_count=128,
            random_seed=42,
            thread_count=16,
            verbose=0,
        )
        cb.fit(X_tr, y_tr)
        cb_json = os.path.join(DATA, f"{ds_name}_catboost_d{D}.json")
        cb.save_model(cb_json, format="json")

        raw = cb.predict(X_te, prediction_type="RawFormulaVal", thread_count=16).astype(np.float64)
        raw.tofile(os.path.join(DATA, f"{ds_name}_cb_d{D}_ref.bin"))
        auc = float(roc_auc_score(y_te, raw))
        ap = float(average_precision_score(y_te, raw))
        acc = float(accuracy_score(y_te, raw > 0.0))
        rec01, fpr01 = recall_at_fpr(y_te, raw, 0.001)
        rec1, fpr1 = recall_at_fpr(y_te, raw, 0.01)
        print(f"  CatBoost D={D}: ROC-AUC={auc:.5f} | PR-AUC={ap:.5f} | Acc={acc*100:.2f}% | Rec@0.1%FPR={rec01*100:.2f}% | Rec@1%FPR={rec1*100:.2f}%")

        # Benchmark official CatBoost C++ via Python bindings (1T and 16T)
        b1_1t, mps_1t = bench_framework(
            f"CatBoost D={D} (1T)",
            lambda: cb.predict(x1, prediction_type="RawFormulaVal", thread_count=1),
            lambda: cb.predict(X_te, prediction_type="RawFormulaVal", thread_count=1),
            n_te,
        )
        _, mps_16t = bench_framework(
            f"CatBoost D={D} (16T)",
            lambda: cb.predict(x1, prediction_type="RawFormulaVal", thread_count=1),
            lambda: cb.predict(X_te, prediction_type="RawFormulaVal", thread_count=16),
            n_te,
            n_b1_reps=100,
        )
        results["python_baselines"][f"catboost_d{D}"] = {
            "depth": D, "n_trees": n_trees, "roc_auc": auc, "pr_auc": ap, "acc": acc,
            "rec_at_01pct_fpr": rec01, "rec_at_1pct_fpr": rec1,
            "b1_us_1t": b1_1t, "mps_1t": mps_1t, "mps_16t": mps_16t,
        }

    # 2. Official XGBoost (depth=6, T=256)
    print(f"\n--- Training Official XGBoost (T={n_trees}, max_depth=6) ---")
    xg = xgb.XGBClassifier(
        n_estimators=n_trees, max_depth=6, learning_rate=0.08,
        tree_method="hist", n_jobs=16, random_state=42, eval_metric="logloss"
    )
    xg.fit(X_tr, y_tr)
    raw_x = xg.predict(X_te, output_margin=True)
    auc_x = float(roc_auc_score(y_te, raw_x))
    ap_x = float(average_precision_score(y_te, raw_x))
    rec01_x, _ = recall_at_fpr(y_te, raw_x, 0.001)
    print(f"  XGBoost D=6:  ROC-AUC={auc_x:.5f} | PR-AUC={ap_x:.5f} | Rec@0.1%FPR={rec01_x*100:.2f}%")
    export_xgb_compact(xg.get_booster(), os.path.join(DATA, f"{ds_name}_xgb_d6.json"))
    xg_1t = xg.get_booster()
    xg_1t.set_param({"nthread": 1})
    b1_x, mps_x_1t = bench_framework(
        "XGBoost D=6 (1T)",
        lambda: xg_1t.inplace_predict(x1),
        lambda: xg_1t.inplace_predict(X_te),
        n_te,
    )
    xg_1t.set_param({"nthread": 16})
    _, mps_x_16t = bench_framework(
        "XGBoost D=6 (16T)",
        lambda: xg_1t.inplace_predict(x1),
        lambda: xg_1t.inplace_predict(X_te),
        n_te,
        n_b1_reps=100,
    )
    results["python_baselines"]["xgboost_d6"] = {
        "depth": 6, "n_trees": n_trees, "roc_auc": auc_x, "pr_auc": ap_x,
        "rec_at_01pct_fpr": rec01_x, "b1_us_1t": b1_x, "mps_1t": mps_x_1t, "mps_16t": mps_x_16t,
    }

    # 3. Official LightGBM (num_leaves=64, T=256)
    print(f"\n--- Training Official LightGBM (T={n_trees}, num_leaves=64) ---")
    lg = lgb.LGBMClassifier(
        n_estimators=n_trees, num_leaves=64, learning_rate=0.08,
        n_jobs=16, random_state=42, verbose=-1
    )
    lg.fit(X_tr, y_tr)
    raw_l = lg.predict(X_te, raw_score=True)
    auc_l = float(roc_auc_score(y_te, raw_l))
    ap_l = float(average_precision_score(y_te, raw_l))
    rec01_l, _ = recall_at_fpr(y_te, raw_l, 0.001)
    print(f"  LightGBM L64: ROC-AUC={auc_l:.5f} | PR-AUC={ap_l:.5f} | Rec@0.1%FPR={rec01_l*100:.2f}%")
    lg_booster = lg.booster_
    b1_l, mps_l_1t = bench_framework(
        "LightGBM L64 (1T)",
        lambda: lg_booster.predict(x1, raw_score=True, num_threads=1),
        lambda: lg_booster.predict(X_te, raw_score=True, num_threads=1),
        n_te,
    )
    _, mps_l_16t = bench_framework(
        "LightGBM L64 (16T)",
        lambda: lg_booster.predict(x1, raw_score=True, num_threads=1),
        lambda: lg_booster.predict(X_te, raw_score=True, num_threads=16),
        n_te,
        n_b1_reps=100,
    )
    results["python_baselines"]["lightgbm_l64"] = {
        "num_leaves": 64, "n_trees": n_trees, "roc_auc": auc_l, "pr_auc": ap_l,
        "rec_at_01pct_fpr": rec01_l, "b1_us_1t": b1_l, "mps_1t": mps_l_1t, "mps_16t": mps_l_16t,
    }

    with open(os.path.join(ART, f"{ds_name}_py_baselines.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    # 1. European Credit Card Fraud (ULB, 284,807 real transactions, 29 features)
    d_cc = fetch_openml(data_id=1597, as_frame=False, parser="auto")
    X_cc = np.asarray(d_cc.data, dtype=np.float32)
    y_cc = (np.asarray(d_cc.target, dtype=int) == 1).astype(np.uint8)
    run_dataset("creditcard", X_cc, y_cc, depths=(4, 6, 7, 8), n_trees=256)

    # 2. UCI Forest Covertype (581,012 rows, 54 features, Class 2 Lodgepole Pine vs rest)
    d_ct = fetch_covtype()
    X_ct = np.asarray(d_ct.data, dtype=np.float32)
    y_ct = (d_ct.target == 2).astype(np.uint8)
    run_dataset("covtype", X_ct, y_ct, depths=(6, 7), n_trees=256)

    print("\nALL MODELS TRAINED AND EXPORTED!")
