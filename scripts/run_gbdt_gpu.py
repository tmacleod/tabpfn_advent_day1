"""CatBoost and XGBoost baselines on the local GPU, with a light, fixed tuning budget.

Protocol, identical at every training size n (and the same validation block as run_lgbm.py):
  1. Hold out a validation block from the n-row sample: the latest 10% by time for NYC and
     Numerai (Numerai also purges the 13 weekly dates before it), a random 10% for HIGGS.
  2. For max_depth in {6, 8, 10}: fit with learning rate 0.1 and early stopping (100 rounds,
     at most 5000 trees) on that block, monitoring AUC (HIGGS) or RMSE (NYC, Numerai).
     The number of trees is the early-stopping point; nothing else is tuned.
  3. Refit the best (depth, trees) on all n rows, then predict every eval set.
Recorded times: tune_s (step 2), refit_predict_s (step 3) and their sum fit_predict_s.

Categorical columns (NYC zones, weekday, vendor) use each library's native handling.

--seed S picks the training sample (as in the TabPFN runners); the model seed stays 0.

--preset numerai skips the search and translates the LightGBM settings of Numerai's example model
(numerai/example-scripts, numerai/example_model.ipynb: learning rate 0.01, 2000 trees, depth 5,
colsample_bytree 0.1) to CatBoost, fixed in advance and never tuned on our test set. CatBoost's
nearest equivalent to colsample_bytree is rsm=0.1 (10% of features at each split selection),
which its GPU build supports only for pairwise losses, so this preset runs on the CPU; it is
saved as "catboost-preset-cpu".

--search slow --depths D repeats the search protocol at a smaller learning rate (0.03, up to 30,000
trees, 300 rounds of patience) for the given depth(s); saved as "catboost-slow-gpu". Settings fixed
before running, used once on the full NYC and HIGGS pools, depth = the light search's validation pick.

Usage: python scripts/run_gbdt_gpu.py <catboost|xgboost> <dataset> [n1 n2 ...]
           [--strategy random|pair_balanced] [--eval nyc,nyc_apr] [--device cuda|cpu]
           [--seed S] [--preset numerai] [--search slow --depths 8]
"""
import argparse
import time

import numpy as np
import pandas as pd

from common import SPECS, TRAIN_POOL, base, done, load_test, load_train, save_result, score, train_pool_size
from run_lgbm import SIZES, validation_split

DEPTHS = (6, 8, 10)
LR, MAX_TREES, PATIENCE = 0.1, 5000, 100
GPU_RAM_PART = 0.5  # CatBoost reserves 95% of GPU memory by default; this GPU also drives the display
SEARCHES = {"slow": dict(lr=0.03, max_trees=30_000, patience=300)}
PRESETS = {"numerai": dict(learning_rate=0.01, iterations=2000, depth=5, rsm=0.1)}
THREADS = 16  # CPU threads; half the cores, so one busy core cannot stall every OpenMP barrier


def _catboost(task: str, depth: int, trees: int, cat_cols: list[str], device: str, eval_set=None,
              lr: float = LR, patience: int = PATIENCE, **extra):
    from catboost import CatBoostClassifier, CatBoostRegressor

    cls = CatBoostClassifier if task == "clf" else CatBoostRegressor
    kw = dict(iterations=trees, depth=depth, learning_rate=lr, **extra, task_type="GPU" if device == "cuda" else "CPU",
              eval_metric="AUC" if task == "clf" else "RMSE", cat_features=cat_cols or None,
              random_seed=0, verbose=False, thread_count=THREADS, allow_writing_files=False)
    if device == "cuda":
        kw["gpu_ram_part"] = GPU_RAM_PART
    if eval_set is not None:
        kw.update(od_type="Iter", od_wait=patience, use_best_model=True)
    return cls(**kw)


def _xgboost(task: str, depth: int, trees: int, device: str, eval_set=None):
    import xgboost as xgb

    cls = xgb.XGBClassifier if task == "clf" else xgb.XGBRegressor
    kw = dict(n_estimators=trees, max_depth=depth, learning_rate=LR, tree_method="hist", device=device,
              enable_categorical=True, max_cat_to_onehot=1, subsample=0.8, colsample_bytree=0.8,
              eval_metric="auc" if task == "clf" else "rmse", random_state=0, n_jobs=THREADS)
    if eval_set is not None:
        kw.update(early_stopping_rounds=PATIENCE)
    return cls(**kw)


def prepare(lib: str, X: pd.DataFrame, cat_cols: list[str], cats: dict) -> pd.DataFrame:
    """CatBoost wants integer categories; XGBoost wants pandas categoricals with fixed levels."""
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].astype(np.int32) if lib == "catboost" else pd.Categorical(X[c], categories=cats[c])
    return X


def run(lib: str, name: str, n: int, device: str, strategy: str = "random", evals: list[str] | None = None,
        seed: int = 0, preset: str | None = None, search: str | None = None, depths=DEPTHS):
    tag = f"{lib}-gpu" + ("" if strategy == "random" else f"@{strategy}")
    if device != "cuda":
        tag += "-cpu"
    if preset:
        if lib != "catboost" or device != "cpu":
            raise ValueError("presets are CatBoost on the CPU (rsm needs the CPU)")
        tag = f"{lib}-preset-cpu" + ("" if strategy == "random" else f"@{strategy}")
    sp = SEARCHES.get(search, dict(lr=LR, max_trees=MAX_TREES, patience=PATIENCE))
    if search:
        if lib != "catboost" or preset:
            raise ValueError("--search is for the CatBoost depth search")
        tag = f"{lib}-{search}-gpu" + ("" if strategy == "random" else f"@{strategy}")
    evals = evals or [name]
    bad = [e for e in evals if TRAIN_POOL.get(e, e) != name]
    if bad:
        raise ValueError(f"eval sets {bad} do not use {name}'s train pool")
    evals = [e for e in evals if not done(e, tag, n, seed)]
    if not evals:
        print("skip", lib, name, n, strategy, seed)
        return
    spec = SPECS[name]
    Xtr, ytr, t = load_train(name, n, strategy, seed, with_time=True)
    tests = {e: load_test(e) for e in evals}
    cat_cols = [c for c in spec.categorical if c in Xtr.columns]
    cats = {c: np.unique(np.concatenate([Xtr[c].to_numpy()] + [v[0][c].to_numpy() for v in tests.values()]))
            for c in cat_cols}  # category levels from features only, never labels
    Xtr = prepare(lib, Xtr, cat_cols, cats)
    fit_m, va_m = validation_split(base(name), t)
    make = (lambda d, k, es=None: _catboost(spec.task, d, k, cat_cols, device, es, lr=sp["lr"],
                                            patience=sp["patience"])) if lib == "catboost" \
        else (lambda d, k, es=None: _xgboost(spec.task, d, k, device, es))

    t0 = time.perf_counter()
    best = None  # (val score, depth, trees); higher is better after the sign flip
    if preset:
        p = PRESETS[preset]
        best = (None, p["depth"], p["iterations"])
        make = lambda d, k, es=None: _catboost(spec.task, d, k, cat_cols, device, None,  # noqa: E731
                                               lr=p["learning_rate"], rsm=p["rsm"])
    for depth in ([] if preset else depths):
        es = [(Xtr[va_m], ytr[va_m])]
        m = make(depth, sp["max_trees"], es)
        if lib == "catboost":
            m.fit(Xtr[fit_m], ytr[fit_m], eval_set=es[0])
            v, trees = m.get_best_score()["validation"][m.get_params()["eval_metric"]], m.get_best_iteration() + 1
        else:
            m.fit(Xtr[fit_m], ytr[fit_m], eval_set=es, verbose=False)
            v, trees = m.best_score, m.best_iteration + 1
        v = v if spec.task == "clf" else -v
        print(f"  {lib} {name} n={n} depth={depth}: val={v:.5f} trees={trees}", flush=True)
        if best is None or v > best[0]:
            best = (v, depth, trees)
    t1 = time.perf_counter()
    final = make(best[1], best[2])
    final.fit(Xtr, ytr, **({} if lib == "catboost" else {"verbose": False}))
    preds = {}
    for e, (Xe, ye, dates) in tests.items():
        Xe = prepare(lib, Xe, cat_cols, cats)
        preds[e] = final.predict_proba(Xe)[:, 1] if spec.task == "clf" else final.predict(Xe)
    t2 = time.perf_counter()
    hw = f"CPU, {THREADS} threads"
    if device == "cuda":
        import torch
        hw = torch.cuda.get_device_name(0)
    for i, (e, (Xe, ye, dates)) in enumerate(tests.items()):
        rec = dict(dataset=e, model=tag, n_train=n, seed=seed, selection=strategy, train_pool=name,
                   joint_eval=evals, tune_s=round(t1 - t0, 1), refit_predict_s=round(t2 - t1, 1),
                   fit_predict_s=round(t2 - t0, 1), hardware=hw, max_depth=best[1], n_trees=best[2],
                   learning_rate=PRESETS[preset]["learning_rate"] if preset else sp["lr"],
                   **({"search": search, "max_trees": sp["max_trees"], "patience": sp["patience"]} if search else {}),
                   **({"preset": preset, "rsm": PRESETS[preset]["rsm"]} if preset else {}), **score(e, ye, np.asarray(preds[e], dtype=np.float64), dates))
        save_result(rec, np.asarray(preds[e]))
        print(rec, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lib", choices=["catboost", "xgboost"])
    ap.add_argument("dataset")
    ap.add_argument("sizes", nargs="*", type=int)
    ap.add_argument("--strategy", default="random")
    ap.add_argument("--eval", default=None)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preset", default=None, choices=sorted(PRESETS))
    ap.add_argument("--search", default=None, choices=sorted(SEARCHES))
    ap.add_argument("--depths", default=None, help="comma-separated depths for the search, e.g. 8")
    a = ap.parse_args()
    pool = train_pool_size(a.dataset)
    sizes = a.sizes or [s for s in SIZES if s < pool] + [pool]
    for n in sorted(set(sizes)):
        run(a.lib, a.dataset, n, a.device, a.strategy, a.eval.split(",") if a.eval else None, a.seed, a.preset,
            a.search, tuple(int(d) for d in a.depths.split(",")) if a.depths else DEPTHS)
