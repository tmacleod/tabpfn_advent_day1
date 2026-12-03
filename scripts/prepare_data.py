"""Download-free preprocessing: raw files in data/<name>/ -> data/proc/<name>.parquet.

Every processed file has feature columns, a target column ``y``, a ``split`` column
("train" pool or "test"), and for train rows a ``perm`` column: a random rank used to
draw *nested* training samples (the first n rows by ``perm`` are the n-row sample, so
100k is a subset of 300k is a subset of 1M ...). Numerai also keeps ``date`` for
per-date scoring.

Usage: python scripts/prepare_data.py [higgs] [nyc] [nyc_april] [numerai]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data"
OUT = RAW / "proc"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0


def add_perm(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df["perm"] = -1
    tr = (df["split"] == "train").to_numpy()
    df.loc[tr, "perm"] = rng.permutation(int(tr.sum()))
    return df


def higgs() -> None:
    """UCI HIGGS: 11M rows, 28 features. Standard split: last 500k rows = test."""
    cols = ["y"] + [f"f{i}" for i in range(28)]
    tbl = pacsv.read_csv(
        RAW / "higgs" / "HIGGS.csv.gz",
        read_options=pacsv.ReadOptions(column_names=cols),
    )
    df = tbl.to_pandas()
    df["y"] = df["y"].astype(np.int8)
    for c in cols[1:]:
        df[c] = df[c].astype(np.float32)
    df["split"] = "train"
    df.loc[df.index >= len(df) - 500_000, "split"] = "test"
    add_perm(df).to_parquet(OUT / "higgs.parquet", index=False)
    print("higgs", df.shape, df.split.value_counts().to_dict())


def _nyc_trips(months: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Booking-time features for the given 2024 months -> (frame without split/perm, month).

    Target: log(trip duration in seconds). Features are only what is known when the
    ride is booked: pickup/dropoff zone, pickup time, vendor, passengers.
    """
    frames = []
    for m in months:
        d = pd.read_parquet(RAW / "nyc" / f"yellow_tripdata_2024-{m}.parquet")
        d["month"] = int(m)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    t0, t1 = d["tpep_pickup_datetime"], d["tpep_dropoff_datetime"]
    dur = (t1 - t0).dt.total_seconds()
    keep = (
        (dur >= 60) & (dur <= 3 * 3600)
        & (t0.dt.year == 2024) & (t0.dt.month == d["month"])
        & d["PULocationID"].between(1, 263) & d["DOLocationID"].between(1, 263)
    )
    d, dur, t0 = d[keep], dur[keep], t0[keep]
    out = pd.DataFrame({
        "pu_zone": d["PULocationID"].astype(np.int16),
        "do_zone": d["DOLocationID"].astype(np.int16),
        "hour": (t0.dt.hour + t0.dt.minute / 60).astype(np.float32),
        "dow": t0.dt.dayofweek.astype(np.int8),
        "day": t0.dt.day.astype(np.int8),
        "vendor": d["VendorID"].fillna(0).astype(np.int8),
        "passengers": d["passenger_count"].fillna(-1).astype(np.int8),
        "y": np.log(dur).astype(np.float32),
        "ts": t0.astype("datetime64[s]").astype("int64"),  # pickup time (not a feature): for recency selection
    })
    return out, d["month"].to_numpy()


def nyc(out_path: Path | None = None) -> None:
    """NYC yellow taxi 2024: booking-time ETA. Train pool = Jan+Feb, test = March.

    The two zone IDs (265 each, ~70k possible pairs) make this a lookup-heavy problem
    that should keep improving as more trips are seen.
    """
    out, month = _nyc_trips(["01", "02", "03"])
    out["split"] = np.where(month == 3, "test", "train")
    out = out.reset_index(drop=True)
    final = out_path or OUT / "nyc.parquet"
    add_perm(out).to_parquet(final.with_suffix(".tmp.parquet"), index=False)
    final.with_suffix(".tmp.parquet").replace(final)
    print("nyc", out.shape, out.split.value_counts().to_dict())


def nyc_april() -> None:
    """April 2024 trips: a second, untouched test month for NYC (all rows split="test").

    Kept in its own file so nyc.parquet -- its train pool, ``perm`` and March test rows,
    and so every run already made -- is unchanged. The strategy screen used March only;
    April is the confirmation set.
    """
    out, _ = _nyc_trips(["04"])
    out["split"] = "test"
    out["perm"] = -1
    out.reset_index(drop=True).to_parquet(OUT / "nyc_apr.parquet", index=False)
    print("nyc_apr", out.shape)


def numerai(n_test_dates: int = 100, embargo_dates: int = 8) -> None:
    """Numerai v6 train.parquet, 'small' feature set, main 'target'.

    Last ``n_test_dates`` weekly dates are the test set; the ``embargo_dates`` weeks
    before them are dropped so overlapping 20-day targets cannot leak.
    """
    feats = json.load(open(RAW / "numerai" / "features.json"))["feature_sets"]["small"]
    d = pd.read_parquet(RAW / "numerai" / "train.parquet", columns=["date", "target"] + feats)
    d = d.dropna(subset=["target"]).rename(columns={"target": "y"})
    dates = np.sort(d["date"].unique())
    test_dates = set(dates[-n_test_dates:])
    gap = set(dates[-n_test_dates - embargo_dates:-n_test_dates])
    d = d[~d["date"].isin(gap)].copy()
    d["split"] = np.where(d["date"].isin(test_dates), "test", "train")
    for c in feats:
        if c == "feature_country":  # the one string feature: integer-code it
            d[c] = d[c].astype("category").cat.codes.astype(np.float32)
        else:
            d[c] = d[c].astype(np.float32)
    d = d.reset_index(drop=True)
    add_perm(d).to_parquet(OUT / "numerai.parquet", index=False)
    print("numerai", d.shape, d.split.value_counts().to_dict(),
          "test dates", min(test_dates), "->", max(test_dates))


if __name__ == "__main__":
    todo = sys.argv[1:] or ["nyc", "nyc_april", "numerai", "higgs"]
    for name in todo:
        globals()[name]()
