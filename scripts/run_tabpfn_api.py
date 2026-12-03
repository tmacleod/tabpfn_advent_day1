"""TabPFN via the Prior Labs API (TabPFN-4 is API-only), with a hard credit guard.

Every call is quoted first; it only runs if credits used + quote stays below
(account limit - reserve). Results and test predictions are written to disk right
away so plots can be regenerated without spending credits again.

Usage:
  TABPFN_TOKEN=... python scripts/run_tabpfn_api.py <dataset> <n1> [n2 ...]
      [--model v4|v3.5] [--estimators K] [--seed S] [--reserve CREDITS] [--quote]
"""
import argparse
import re
import time

import numpy as np
import tabpfn_client as tc
from tabpfn_client import TabPFNClassifier, TabPFNRegressor, config
from tabpfn_client.cost import estimate_cost

from common import SPECS, done, load_test, load_train, save_result, score


def credits() -> tuple[int, int]:
    """(used, limit) parsed from the account usage message."""
    msg = config.get_api_usage()
    used, limit = re.search(r"used (\d+) of the allowed limit of (\d+)", msg).groups()
    return int(used), int(limit)


def run(name: str, n: int, model: str, n_est: int, seed: int, reserve: int, quote_only: bool,
        strategy: str = "random"):
    tag = f"tabpfn-{model.lstrip('v')}-api-e{n_est}" + ("" if strategy == "random" else f"@{strategy}")
    if done(name, tag, n, seed):
        print("skip", name, tag, n)
        return
    spec = SPECS[name]
    Xtr, ytr = load_train(name, n, strategy, seed)  # seed > 0: an independent random sample
    Xte, yte, dates = load_test(name)
    q = estimate_cost(Xtr, Xte, model_version=model, n_estimators=n_est).estimated_cost
    used, limit = credits()
    print(f"{name} {tag} n={n}: quote={q:,} used={used:,}/{limit:,} reserve={reserve:,}", flush=True)
    if quote_only:
        return
    if used + q > limit - reserve:
        print("  SKIPPED: would eat into the reserve", flush=True)
        return
    cat_idx = [i for i, c in enumerate(Xtr.columns) if c in spec.categorical]
    cls = TabPFNClassifier if spec.task == "clf" else TabPFNRegressor
    est = cls(model_path=f"{model}_default", n_estimators=n_est, random_state=seed,
              categorical_features_indices=cat_idx or None)
    t0 = time.perf_counter()
    est.fit(Xtr.to_numpy(np.float32), ytr)  # uploads the training table
    t1 = time.perf_counter()
    Xte_np = Xte.to_numpy(np.float32)
    pred = est.predict_proba(Xte_np)[:, 1] if spec.task == "clf" else est.predict(Xte_np)
    t2 = time.perf_counter()
    used_after, _ = credits()
    m = score(name, yte, np.asarray(pred, dtype=np.float64), dates)
    meta = est._last_meta or {}
    rec = dict(dataset=name, model=tag, n_train=n, n_test=len(Xte_np), seed=seed, selection=strategy,
               upload_fit_s=round(t1 - t0, 1), predict_s=round(t2 - t1, 1),
               fit_predict_s=round(t2 - t0, 1), hardware="Prior Labs hosted API",
               server_timings=est._last_timings, server_model=meta.get("tabpfn_config", {}).get("model_path"),
               billed_version=meta.get("billing_model_version"),
               credits_quoted=q, credits_charged=used_after - used, **m)
    save_result(rec, np.asarray(pred))
    print(" ", rec, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("sizes", nargs="+", type=int)
    ap.add_argument("--model", default="v4")
    ap.add_argument("--estimators", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reserve", type=int, default=1_500_000)
    ap.add_argument("--quote", action="store_true", help="only print quotes, spend nothing")
    ap.add_argument("--strategy", default="random", help="row selection, see common.load_train")
    a = ap.parse_args()
    tc.init()
    for n in a.sizes:
        run(a.dataset, n, a.model, a.estimators, a.seed, a.reserve, a.quote, a.strategy)
