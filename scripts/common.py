"""Shared data access, fixed test sets and metrics for every experiment."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "proc"
RESULTS = ROOT / "results"
TEST_ROWS = 50_000  # one fixed test set per dataset, shared by every model and size


@dataclass(frozen=True)
class Spec:
    task: str  # "clf" or "reg"
    metric: str  # headline metric name
    higher_is_better: bool
    categorical: tuple[str, ...] = ()


SPECS = {
    "higgs": Spec("clf", "auc", True),
    "nyc": Spec("reg", "rmse", False, ("pu_zone", "do_zone", "dow", "vendor")),
    "numerai": Spec("reg", "corr", True),
}

_cache: dict[str, pd.DataFrame] = {}


def _frame(name: str) -> pd.DataFrame:
    if name not in _cache:
        _cache[name] = pd.read_parquet(PROC / f"{name}.parquet")
    return _cache[name]


def feature_cols(name: str) -> list[str]:
    return [c for c in _frame(name).columns if c not in ("y", "split", "perm", "date", "ts")]


def train_pool_size(name: str) -> int:
    return int((_frame(name)["split"] == "train").sum())


def load_train(name: str, n: int) -> tuple[pd.DataFrame, np.ndarray]:
    """The nested n-row training sample: the n train rows with the lowest ``perm``."""
    df = _frame(name)
    tr = df[(df["split"] == "train") & (df["perm"] < n)]
    if len(tr) < n:
        raise ValueError(f"{name}: asked for {n} rows, pool has {len(tr)}")
    return tr[feature_cols(name)], tr["y"].to_numpy()


def load_test(name: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    """Fixed test set. Numerai: 500 stocks per test date (stratified by date)."""
    df = _frame(name)
    te = df[df["split"] == "test"]
    rng = np.random.default_rng(123)
    if name == "numerai":
        per_date = TEST_ROWS // te["date"].nunique()
        te = te.groupby("date", group_keys=False).apply(
            lambda g: g.sample(min(len(g), per_date), random_state=int(rng.integers(1 << 30)))
        )
        dates = te["date"].to_numpy()
    else:
        te = te.iloc[np.sort(rng.choice(len(te), TEST_ROWS, replace=False))]
        dates = None
    return te[feature_cols(name)], te["y"].to_numpy(), dates


def score(name: str, y: np.ndarray, pred: np.ndarray, dates: np.ndarray | None = None) -> dict:
    """pred: P(class 1) for classification, point prediction for regression."""
    if name == "higgs":
        return {"auc": float(roc_auc_score(y, pred)), "acc": float(accuracy_score(y, pred > 0.5))}
    if name == "nyc":
        err = pred - y
        return {"rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err))),
                "r2": float(1 - np.mean(err**2) / np.var(y))}
    if name == "numerai":
        per = per_date_corr(y, pred, dates)
        return {"corr": float(per.mean()), "corr_sharpe": float(per.mean() / per.std()),
                "n_dates": int(len(per))}
    raise KeyError(name)


def per_date_corr(y: np.ndarray, pred: np.ndarray, dates: np.ndarray) -> pd.Series:
    df = pd.DataFrame({"y": y, "p": pred, "d": dates})
    return df.groupby("d").apply(lambda g: spearmanr(g["p"], g["y"]).statistic)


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
