"""LightGBM baseline learning curves.

Protocol, identical at every training size n:
  1. Hold out a validation block from the n-row sample: the latest 10% by time for NYC and
     Numerai (Numerai also purges the 13 weekly dates before that block, because targets
     overlap), a random 10% for HIGGS.
  2. For num_leaves in {63, 255, 1023}: fit with early stopping on that block, monitoring
     AUC (HIGGS) or L2 (NYC; Numerai, where L2 stands in for per-date corr).
  3. Refit the best setting on all n rows with the chosen number of trees, then predict.
The reported time covers steps 2 and 3 (search + refit + predict).

Usage: python scripts/run_lgbm.py <dataset> [n1 n2 ...] [--strategy=random]
"""
import sys
import time

import lightgbm as lgb
import numpy as np

from common import SPECS, base, done, load_test, load_train, save_result, score, train_pool_size

SIZES = [10_000, 30_000, 100_000, 300_000, 1_100_000, 3_000_000, 10_000_000]
LEAVES = (63, 255, 1023)
NUMERAI_PURGE_DATES = 13


def validation_split(name: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (fit, val) over the n training rows."""
    name = base(name)  # NYC variants (nyc_air, ...) split like NYC
    if name == "higgs":
        va = np.random.default_rng(0).random(len(t)) < 0.1
        return ~va, va
    if name == "nyc":
        va = t >= np.quantile(t, 0.9)
        return ~va, va
    dates = np.sort(np.unique(t))  # numerai
    cut = dates[int(len(dates) * 0.9)]
    purge_start = dates[max(0, int(len(dates) * 0.9) - NUMERAI_PURGE_DATES)]
    return t < purge_start, t >= cut


def run(name: str, n: int, strategy: str = "random") -> None:
    tag = "lightgbm" + ("" if strategy == "random" else f"@{strategy}")
    if done(name, tag, n):
        print("skip", name, n)
        return
    spec = SPECS[name]
    Xtr, ytr, t = load_train(name, n, strategy, with_time=True)
    Xte, yte, dates = load_test(name)
    for c in [c for c in spec.categorical if c in Xtr.columns]:
        Xtr, Xte = Xtr.astype({c: "category"}), Xte.astype({c: "category"})
    fit_m, va_m = validation_split(name, t)
    cls = lgb.LGBMClassifier if spec.task == "clf" else lgb.LGBMRegressor
    metric = "auc" if spec.task == "clf" else "l2"
    base = dict(learning_rate=0.05, min_child_samples=50, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, verbose=-1, n_jobs=32)
    t0 = time.perf_counter()
    best = None  # (val score, leaves, trees); higher is better after sign flip
    for leaves in LEAVES:
        if leaves > max(63, fit_m.sum() // 20):  # skip absurd capacity on tiny samples
            continue
        m = cls(n_estimators=5000, num_leaves=leaves, **base)
        m.fit(Xtr[fit_m], ytr[fit_m], eval_set=[(Xtr[va_m], ytr[va_m])], eval_metric=metric,
              callbacks=[lgb.early_stopping(100, verbose=False)])
        v = m.best_score_["valid_0"][metric] * (1 if metric == "auc" else -1)
        if best is None or v > best[0]:
            best = (v, leaves, max(1, m.best_iteration_))
    final = cls(n_estimators=best[2], num_leaves=best[1], **base)
    final.fit(Xtr, ytr)  # refit on all n rows
    pred = final.predict_proba(Xte)[:, 1] if spec.task == "clf" else final.predict(Xte)
    total_s = time.perf_counter() - t0
    m = score(name, yte, pred, dates)
    rec = dict(dataset=name, model=tag, n_train=n, seed=0, selection=strategy,
               fit_predict_s=round(total_s, 1), hardware="CPU, 32 threads",
               num_leaves=best[1], n_trees=best[2], **m)
    save_result(rec, pred)
    print(rec, flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--strategy=")]
    strategy = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--strategy=")), "random")
    name = args[0]
    sizes = [int(x) for x in args[1:]] or [s for s in SIZES if s < train_pool_size(name)] + [
        train_pool_size(name)]
    for n in sorted(set(sizes)):
        run(name, n, strategy)
