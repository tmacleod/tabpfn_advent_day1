"""TabPFN-3.5 run locally on the GPU (open weights) at a given set of training sizes.

Usage: python scripts/run_tabpfn_local.py <dataset> <n1> [n2 ...] [--estimators K] [--seed S]
"""
import argparse
import time

import numpy as np
import torch
from tabpfn import TabPFNClassifier, TabPFNRegressor

from common import SPECS, done, load_test, load_train, save_result, score


def run(name: str, n: int, n_est: int, seed: int) -> None:
    model_name = f"tabpfn-3.5-local-e{n_est}"
    if done(name, model_name, n, seed):
        print("skip", name, n, seed)
        return
    spec = SPECS[name]
    if seed == 0:
        Xtr, ytr = load_train(name, n)
    else:  # repeat seeds draw a different random n-row subset of the pool
        Xpool, ypool = load_train(name, min(n * 10, 3_000_000))
        idx = np.random.default_rng(seed).choice(len(Xpool), n, replace=False)
        Xtr, ytr = Xpool.iloc[idx], ypool[idx]
    Xte, yte, dates = load_test(name)
    cat_idx = [i for i, c in enumerate(Xtr.columns) if c in spec.categorical]
    cls = TabPFNClassifier if spec.task == "clf" else TabPFNRegressor
    model = cls(n_estimators=n_est, device="cuda", ignore_pretraining_limits=True,
                categorical_features_indices=cat_idx or None, random_state=seed)
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    model.fit(Xtr.to_numpy(np.float32), ytr)
    fit_s = time.time() - t
    Xte_np = Xte.to_numpy(np.float32)
    preds = []
    for i in range(0, len(Xte_np), 10_000):  # chunk test rows to bound memory
        chunk = Xte_np[i:i + 10_000]
        preds.append(model.predict_proba(chunk)[:, 1] if spec.task == "clf" else model.predict(chunk))
    torch.cuda.synchronize()
    total_s = time.time() - t
    pred = np.concatenate(preds)
    m = score(name, yte, pred, dates)
    rec = dict(dataset=name, model=model_name, n_train=n, seed=seed, fit_s=round(fit_s, 1),
               fit_predict_s=round(total_s, 1), hardware=torch.cuda.get_device_name(0),
               peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), **m)
    save_result(rec, pred)
    print(rec, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("sizes", nargs="+", type=int)
    ap.add_argument("--estimators", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for n in a.sizes:
        run(a.dataset, n, a.estimators, a.seed)
