"""Paired intervals for the README claims outside the NYC route analysis. No model calls.

- HIGGS: AUC(b) - AUC(a) on the 50k test rows, bootstrap over rows (1000 resamples).
- Numerai: mean per-week correlation difference, bootstrap over the 95 scored weeks (5000
  resamples). The 60-day targets overlap from week to week, so these intervals are optimistic.
- Airport cohort (NYC): MAE difference in minutes, bootstrap over pickup days, as nyc_story.py;
  each run's own scores go to results/airport_minutes.csv.

Every comparison draws from its own generator seeded 0, so results do not depend on order.

Usage: python scripts/significance.py   -> results/other_comparisons.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import common
from nyc_story import day_bootstrap

PREDS = common.RESULTS / "preds"


def _p(name: str) -> np.ndarray | None:
    f = PREDS / f"{name}.npy"
    return np.load(f) if f.exists() else None


def higgs(rows: list) -> None:
    _, y, _ = common.load_test("higgs")
    base = _p("higgs_tabpfn-4-api-e1_1100000_s0")
    if base is None:
        return
    for b, label in (("higgs_catboost-gpu_1100000_s0", "CatBoost light search, 1.1M"),
                     ("higgs_catboost-slow-gpu_1100000_s0", "CatBoost slower search, 1.1M"),
                     ("higgs_catboost-gpu_10500000_s0", "CatBoost light search, all 10.5M"),
                     ("higgs_catboost-slow-gpu_10500000_s0", "CatBoost slower search, all 10.5M")):
        pb = _p(b)
        if pb is None:
            continue
        rng, n, d = np.random.default_rng(0), len(y), []
        for _ in range(1000):
            i = rng.integers(0, n, n)
            d.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], base[i]))
        rows.append(dict(dataset="higgs", a="TabPFN-4 1.1M", b=label, measure="AUC(b) - AUC(a)",
                         diff=roc_auc_score(y, pb) - roc_auc_score(y, base),
                         ci_lo=np.quantile(d, 0.025), ci_hi=np.quantile(d, 0.975)))


def numerai(rows: list) -> None:
    _, y, dates = common.load_test("numerai")
    assert dates is not None
    keep = common.numerai_eval_mask(dates)

    def per(name):
        p = _p(name)
        return None if p is None else common.per_date_corr(y[keep], p[keep], dates[keep])

    pairs = [("numerai_tabpfn-4-api-e1_1100000_s0", "TabPFN-4 1.1M", f"numerai_catboost-preset-cpu_{n}_s0",
              f"CatBoost Numerai settings, {lab}") for n, lab in ((1_100_000, "1.1M"), (3_000_000, "3M"),
                                                                  (3_626_561, "all 3.6M"))]
    pairs.append(("numerai_catboost-preset-cpu_1100000_s0", "CatBoost Numerai settings, 1.1M",
                  "numerai_catboost-preset-cpu_3626561_s0", "CatBoost Numerai settings, all 3.6M"))
    for a, la, b, lb in pairs:
        pa, pb = per(a), per(b)
        if pa is None or pb is None:
            continue
        d = (pb - pa).to_numpy()
        rng = np.random.default_rng(0)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        rows.append(dict(dataset="numerai", a=la, b=lb, measure="corr(b) - corr(a), per week",
                         diff=d.mean(), ci_lo=np.quantile(bs, 0.025), ci_hi=np.quantile(bs, 0.975)))


def airport(rows: list) -> None:
    """Paired intervals into ``rows``; each run's own scores go to results/airport_minutes.csv."""
    scores = []
    for ds, month in (("nyc_air", "March"), ("nyc_air_apr", "April")):
        X, y, _ = common.load_test(ds)
        day, m = X["day"].to_numpy(), np.ones(len(y), bool)
        runs = {"TabPFN-4 30k": _p(f"{ds}_tabpfn-4-api-e1_30000_s0"),
                "TabPFN-4 all 424k": _p(f"{ds}_tabpfn-4-api-e1_424174_s0"),
                "CatBoost all 424k": _p(f"{ds}_catboost-gpu_424174_s0")}
        for label, p in runs.items():
            if p is not None:
                scores.append(dict(month=month, run=label,
                                   mae_min=float(np.mean(np.abs(np.exp(p) - np.exp(y))) / 60),
                                   rmse_log=float(np.sqrt(np.mean((p - y) ** 2)))))
        for a, b in (("TabPFN-4 all 424k", "TabPFN-4 30k"), ("TabPFN-4 30k", "CatBoost all 424k"),
                     ("TabPFN-4 all 424k", "CatBoost all 424k")):
            ra, rb = runs[a], runs[b]
            if ra is None or rb is None:
                continue
            d, lo, hi = day_bootstrap(rb, ra, y, day, m)
            rows.append(dict(dataset=f"airport {month}", a=a, b=b, measure="MAE(b) - MAE(a), minutes",
                             diff=d, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(scores).to_csv(common.RESULTS / "airport_minutes.csv", index=False)


def main() -> None:
    rows: list = []
    higgs(rows)
    numerai(rows)
    airport(rows)
    out = pd.DataFrame(rows)
    out.to_csv(common.RESULTS / "other_comparisons.csv", index=False)
    with pd.option_context("display.width", 200):
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
