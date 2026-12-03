"""LightGBM learning curves (baseline + cheap screen of how much each dataset gains from rows).

Usage: python scripts/run_lgbm.py <dataset> [n1 n2 ...]   (default sizes up to the full pool)
"""
import sys
import time

import lightgbm as lgb
import numpy as np

from common import SPECS, done, load_test, load_train, save_result, score, train_pool_size

SIZES = [10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000]


def run(name: str, n: int) -> None:
    if done(name, "lightgbm", n):
        print("skip", name, n)
        return
    spec = SPECS[name]
    Xtr, ytr = load_train(name, n)
    Xte, yte, dates = load_test(name)
    cats = [c for c in spec.categorical if c in Xtr.columns]
    for c in cats:
        Xtr, Xte = Xtr.astype({c: "category"}), Xte.astype({c: "category"})
    # Scale capacity with data so the baseline is not handicapped at large n.
    leaves = int(np.clip(n / 2000, 31, 1023))
    params = dict(n_estimators=4000, learning_rate=0.05, num_leaves=leaves, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=32)
    model = (lgb.LGBMClassifier if spec.task == "clf" else lgb.LGBMRegressor)(**params)
    # Early stopping on a held-out 10% of the *training* sample (never the test set).
    rng = np.random.default_rng(0)
    va = rng.random(len(Xtr)) < 0.1
    t = time.time()
    model.fit(Xtr[~va], ytr[~va], eval_set=[(Xtr[va], ytr[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
    fit_s = time.time() - t
    pred = model.predict_proba(Xte)[:, 1] if spec.task == "clf" else model.predict(Xte)
    m = score(name, yte, pred, dates)
    rec = dict(dataset=name, model="lightgbm", n_train=n, seed=0, fit_predict_s=round(fit_s, 1),
               hardware="CPU 32 threads", best_iter=int(model.best_iteration_ or 0), **m)
    save_result(rec, pred)
    print(rec, flush=True)


if __name__ == "__main__":
    name = sys.argv[1]
    sizes = [int(x) for x in sys.argv[2:]] or [s for s in SIZES if s <= train_pool_size(name)] + [
        train_pool_size(name)]
    for n in sorted(set(sizes)):
        run(name, n)
