"""Shared data access, fixed test sets and metrics for every experiment."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "proc"
# RESULTS_DIR=<empty folder> reruns experiments from scratch: runners skip runs already in its runs.jsonl
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
TEST_ROWS = 50_000  # one fixed test set per dataset, shared by every model and size


@dataclass(frozen=True)
class Spec:
    task: str  # "clf" or "reg"
    metric: str  # headline metric name
    higher_is_better: bool
    categorical: tuple[str, ...] = ()


_NYC = Spec("reg", "rmse", False, ("pu_zone", "do_zone", "dow", "vendor"))
SPECS = {
    "higgs": Spec("clf", "auc", True),
    "nyc": _NYC,
    "numerai": Spec("reg", "corr", True),
    # NYC variants. All train on Jan+Feb 2024 trips; they differ in the test month and cohort.
    "nyc_apr": _NYC,       # same train pool as "nyc", test = April (the untouched confirmation month)
    "nyc_air": _NYC,       # airport cohort: pickups at JFK or LaGuardia only, test = March
    "nyc_air_apr": _NYC,   # airport cohort, test = April
}
TRAIN_POOL = {"nyc_apr": "nyc", "nyc_air_apr": "nyc_air"}  # eval set -> dataset whose train pool it uses
AIRPORT_ZONES = (132, 138)  # TLC zone ids: JFK Airport, LaGuardia Airport

_cache: dict[str, pd.DataFrame] = {}


def base(name: str) -> str:
    """Dataset family: "nyc_air_apr" -> "nyc"."""
    return name.split("_")[0]


def _frame(name: str) -> pd.DataFrame:
    if name not in _cache:
        if name in ("higgs", "nyc", "numerai"):
            df = pd.read_parquet(PROC / f"{name}.parquet")
        elif name == "nyc_apr":  # March test rows swapped for April's; train pool and perm unchanged
            nyc = _frame("nyc")
            df = pd.concat([nyc[nyc["split"] == "train"], pd.read_parquet(PROC / "nyc_apr.parquet")],
                           ignore_index=True)
        elif name in ("nyc_air", "nyc_air_apr"):
            src = _frame("nyc" if name == "nyc_air" else "nyc_apr")
            df = src[src["pu_zone"].isin(AIRPORT_ZONES)].reset_index(drop=True)
            tr = (df["split"] == "train").to_numpy()
            # re-rank perm within the cohort so nested random samples stay contiguous (0..N-1)
            df.loc[tr, "perm"] = df.loc[tr, "perm"].rank(method="first").astype(np.int64) - 1
        else:
            raise KeyError(name)
        _cache[name] = df
    return _cache[name]


def feature_cols(name: str) -> list[str]:
    return [c for c in _frame(name).columns if c not in ("y", "split", "perm", "date", "ts")]


def train_pool_size(name: str) -> int:
    return int((_frame(name)["split"] == "train").sum())


STRATEGIES = ("random", "recent", "pair_balanced", "boundary")


def load_train(name: str, n: int, strategy: str = "random", seed: int = 0,
               with_time: bool = False):
    """An n-row training sample from the train pool -> (X, y) or (X, y, time_key).

    random:        seed 0: the n rows with the lowest ``perm`` (nested across n);
                   seed s>0: the first n rows of an independent permutation (also nested).
    recent:        the n most recent rows (NYC pickup time / Numerai date).
    pair_balanced: NYC only (seed s>0 = an independent weighted draw). Weighted sampling without replacement with row weight
                   count(pickup zone, dropoff zone) ** -0.5, so each route gets roughly
                   sqrt(its share) of the context and rare routes are covered.
    boundary:      HIGGS only, an active-learning style choice that uses no labels
                   beyond the n in context: the first n/2 rows are the random sample; a
                   LightGBM fit on just those rows ranks the rest of the pool by
                   |p - 0.5| (features only) and the n/2 least certain rows are added.
    """
    df = _frame(name)
    pool = df[df["split"] == "train"]
    if n > len(pool):
        raise ValueError(f"{name}: asked for {n} rows, pool has {len(pool)}")
    if seed and strategy not in ("random", "pair_balanced"):
        raise ValueError("seeds > 0 are only defined for random and pair_balanced selection")
    if n == len(pool):
        tr = pool
    elif strategy == "random":
        order = pool["perm"].to_numpy() if seed == 0 else \
            np.random.default_rng(seed).permutation(len(pool))
        tr = pool[order < n]
    elif strategy == "recent":
        tcol = {"nyc": "ts", "numerai": "date"}[base(name)]
        tr = pool.sort_values([tcol, "perm"], ascending=[False, True]).iloc[:n]
    elif strategy == "pair_balanced":
        assert base(name) == "nyc"
        pair = pool["pu_zone"].astype(np.int32) * 1000 + pool["do_zone"].astype(np.int32)
        w = pair.map(pair.value_counts()).to_numpy(np.float64) ** -0.5
        u = np.random.default_rng(1 if seed == 0 else [1, seed]).random(len(pool))
        key = np.log(u) / w  # Efraimidis-Spirakis: top-n keys = weighted sample w/o replacement
        tr = pool.iloc[np.sort(np.argpartition(-key, n)[:n])]
    elif strategy == "boundary":
        assert name == "higgs"
        half = n // 2
        perm = pool["perm"].to_numpy()
        unc = _higgs_uncertainty(pool, half)  # NaN for the random half
        rest = np.where(perm >= half)[0]
        hard = rest[np.argsort(unc[rest])[: n - half]]
        tr = pool.iloc[np.sort(np.concatenate([np.where(perm < half)[0], hard]))]
    else:
        raise KeyError(strategy)
    assert len(tr) == n, (name, strategy, n, len(tr))
    X, y = tr[feature_cols(name)], tr["y"].to_numpy()
    if with_time:
        return X, y, tr[{"nyc": "ts", "numerai": "date", "higgs": "perm"}[base(name)]].to_numpy()
    return X, y


def _higgs_uncertainty(pool: pd.DataFrame, half: int) -> np.ndarray:
    """|p - 0.5| for every pool row from a LightGBM fit on the ``half`` random rows. Cached."""
    path = PROC / f"higgs_boundary_unc_{half}.npy"
    if path.exists():
        return np.load(path)
    import lightgbm as lgb

    cols = feature_cols("higgs")
    fit = pool[pool["perm"] < half]
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=127, verbose=-1, n_jobs=32)
    m.fit(fit[cols], fit["y"])
    unc = np.abs(m.predict_proba(pool[cols])[:, 1] - 0.5).astype(np.float32)
    unc[pool["perm"].to_numpy() < half] = np.nan
    np.save(path, unc)
    return unc


def load_test(name: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    """Fixed test set. Numerai: 500 stocks per test date (stratified by date)."""
    df = _frame(name)
    te = df[df["split"] == "test"]
    rng = np.random.default_rng(123)
    if name == "numerai":
        per_date = TEST_ROWS // te["date"].nunique()
        te = te.groupby("date", group_keys=False)[list(te.columns)].apply(
            lambda g: g.sample(min(len(g), per_date), random_state=int(rng.integers(1 << 30)))
        )
        dates = te["date"].to_numpy()
    else:
        te = te.iloc[np.sort(rng.choice(len(te), TEST_ROWS, replace=False))]
        dates = None
    return te[feature_cols(name)], te["y"].to_numpy(), dates


def score(name: str, y: np.ndarray, pred: np.ndarray, dates: np.ndarray | None = None) -> dict:
    """pred: P(class 1) for classification, point prediction for regression."""
    if base(name) == "higgs":
        return {"auc": float(roc_auc_score(y, pred)), "acc": float(accuracy_score(y, pred > 0.5))}
    if base(name) == "nyc":
        err = pred - y
        return {"rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err))),
                "r2": float(1 - np.mean(err**2) / np.var(y))}
    if name == "numerai":
        keep = numerai_eval_mask(dates)
        per = per_date_corr(y[keep], pred[keep], dates[keep])
        return {"corr": float(per.mean()), "corr_sharpe": float(per.mean() / per.std()),
                "n_dates": int(len(per))}
    raise KeyError(name)


# Numerai v6 `target` is a ~60-business-day return: its autocorrelation is still +0.26 at
# an 8-week lag and only reaches 0 at 12 weeks. prepare_data.py drops 8 weekly dates
# between train and test; scoring additionally skips the first 5 test dates, for an
# effective 13-week embargo (95 scored dates). Doing it here, not in prepare_data, keeps
# the train pool -- and so every training sample already run -- unchanged.
NUMERAI_EXTRA_EMBARGO_DATES = 5


def numerai_eval_mask(dates: np.ndarray) -> np.ndarray:
    first_scored = np.sort(np.unique(dates))[NUMERAI_EXTRA_EMBARGO_DATES]
    return dates >= first_scored


def per_date_corr(y: np.ndarray, pred: np.ndarray, dates: np.ndarray) -> pd.Series:
    """Spearman corr per date; a constant prediction on a date scores 0, never NaN."""
    if not np.all(np.isfinite(pred)):
        raise ValueError("non-finite predictions")
    df = pd.DataFrame({"y": y, "p": pred, "d": dates})
    return df.groupby("d")[["p", "y"]].apply(
        lambda g: 0.0 if g["p"].nunique() < 2 else spearmanr(g["p"], g["y"]).statistic)


def save_result(record: dict, preds: np.ndarray | None = None) -> Path:
    """Append one run to results/runs.jsonl and keep its test predictions."""
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "preds").mkdir(exist_ok=True)
    record = {**record, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if preds is not None:
        key = f"{record['dataset']}_{record['model']}_{record['n_train']}_s{record.get('seed', 0)}"
        np.save(RESULTS / "preds" / f"{key}.npy", preds.astype(np.float32))
        record["preds_file"] = f"preds/{key}.npy"
    with open(RESULTS / "runs.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    return RESULTS / "runs.jsonl"


def done(dataset: str, model: str, n: int, seed: int = 0) -> bool:
    p = RESULTS / "runs.jsonl"
    if not p.exists():
        return False
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if (r["dataset"], r["model"], r["n_train"], r.get("seed", 0)) == (dataset, model, n, seed):
            return True
    return False
