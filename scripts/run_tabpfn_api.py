"""TabPFN via the Prior Labs API (TabPFN-4 is API-only), with a hard credit guard.

Every call is quoted first; it only runs if credits used + quote stays below
(account limit - reserve). Results and test predictions are written to disk right
away so plots can be regenerated without spending credits again.

Usage:
  TABPFN_TOKEN=... python scripts/run_tabpfn_api.py <dataset> <n1> [n2 ...]
      [--model v4|v3.5] [--estimators K] [--seed S] [--reserve CREDITS] [--quote]
      [--strategy random|recent|pair_balanced|boundary] [--eval nyc,nyc_apr]
"""
import argparse
import re
import time

import numpy as np
import pandas as pd
import tabpfn_client as tc
from tabpfn_client import TabPFNClassifier, TabPFNRegressor, config
from tabpfn_client.cost import estimate_cost

from common import SPECS, TRAIN_POOL, done, load_test, load_train, save_result, score

MODEL_SEED = 0  # TabPFN's random_state, fixed for every run; --seed varies only the sample


def credits() -> tuple[int, int]:
    """(used, limit) parsed from the account usage message."""
    msg = config.get_api_usage()
    used, limit = re.search(r"used (\d+) of the allowed limit of (\d+)", msg).groups()
    return int(used), int(limit)


def run(name: str, n: int, model: str, n_est: int, seed: int, reserve: int, quote_only: bool,
        strategy: str = "random", evals: list[str] | None = None):
    """Fit on an n-row sample of ``name``'s train pool and score every eval set in ``evals``
    (default: just ``name``) from that one fit. Test rows of all eval sets go in a single
    predict call, which costs far less than one fit per test set. Eval sets must share
    ``name``'s train pool (e.g. "nyc" and "nyc_apr"). ``seed`` picks the training sample;
    the model's own random_state is always 0.
    """
    tag = f"tabpfn-{model.lstrip('v')}-api-e{n_est}" + ("" if strategy == "random" else f"@{strategy}")
    evals = evals or [name]
    bad = [e for e in evals if TRAIN_POOL.get(e, e) != name]
    if bad:
        raise ValueError(f"eval sets {bad} do not use {name}'s train pool")
    todo = [e for e in evals if not done(e, tag, n, seed)]
    if not todo and not quote_only:  # a quote is always printed, even for a run already recorded
        print("skip", name, tag, n, seed)
        return
    evals = todo or evals
    spec = SPECS[name]
    Xtr, ytr = load_train(name, n, strategy, seed)
    tests = {e: load_test(e) for e in evals}
    Xte = pd.concat([t[0] for t in tests.values()], ignore_index=True)
    q = estimate_cost(Xtr, Xte, model_version=model, n_estimators=n_est).estimated_cost
    used, limit = credits()
    print(f"{name} {tag} n={n} seed={seed} evals={evals}: quote={q:,} used={used:,}/{limit:,} "
          f"reserve={reserve:,}", flush=True)
    if quote_only:
        return
    if used + q > limit - reserve:
        print("  SKIPPED: would eat into the reserve", flush=True)
        return
    cat_idx = [i for i, c in enumerate(Xtr.columns) if c in spec.categorical]
    cls = TabPFNClassifier if spec.task == "clf" else TabPFNRegressor
    est = cls(model_path=f"{model}_default", n_estimators=n_est, random_state=MODEL_SEED,
              categorical_features_indices=cat_idx or None)
    t0 = time.perf_counter()
    est.fit(Xtr.to_numpy(np.float32), ytr)  # uploads the training table
    t1 = time.perf_counter()
    Xte_np = Xte.to_numpy(np.float32)
    pred = est.predict_proba(Xte_np)[:, 1] if spec.task == "clf" else est.predict(Xte_np)
    t2 = time.perf_counter()
    used_after, _ = credits()
    pred = np.asarray(pred, dtype=np.float64)
    meta = est._last_meta or {}
    start = 0
    for i, (e, (Xe, ye, dates)) in enumerate(tests.items()):
        pe = pred[start:start + len(Xe)]
        start += len(Xe)
        rec = dict(dataset=e, model=tag, n_train=n, n_test=len(Xe), seed=seed, model_seed=MODEL_SEED,
                   selection=strategy, train_pool=name, joint_eval=evals, n_test_total=len(Xte_np),
                   upload_fit_s=round(t1 - t0, 1), predict_s=round(t2 - t1, 1),
                   fit_predict_s=round(t2 - t0, 1), hardware="Prior Labs hosted API",
                   server_timings=est._last_timings,
                   server_model=meta.get("tabpfn_config", {}).get("model_path"),
                   billed_version=meta.get("billing_model_version"),
                   # the whole joint call is billed on the first eval set's record only
                   credits_quoted=q if i == 0 else 0, credits_charged=(used_after - used) if i == 0 else 0,
                   **score(e, ye, pe, dates))
        save_result(rec, pe)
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
    ap.add_argument("--eval", default=None,
                    help="comma-separated eval sets scored from one fit, e.g. nyc,nyc_apr (default: dataset)")
    a = ap.parse_args()
    tc.init()
    for n in a.sizes:
        run(a.dataset, n, a.model, a.estimators, a.seed, a.reserve, a.quote, a.strategy,
            a.eval.split(",") if a.eval else None)
