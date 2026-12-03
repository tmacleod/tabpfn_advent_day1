"""NYC: where do the extra rows help? Error by route popularity vs context size.

Buckets March test trips by how many Jan-Feb trips share their (pickup zone, dropoff
zone) route, then scores saved TabPFN-4 predictions per bucket. No model calls.

Usage: python scripts/analyze_routes.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common  # noqa: E402
from make_report import TEXT, TEXT2, rows_fmt, style  # noqa: E402

SIZES = [10_000, 30_000, 100_000, 300_000, 1_100_000]
BINS = [0, 60, 600, 6000, np.inf]
LABELS = ["rare route (<60 trips)", "uncommon (60-600)", "common (600-6k)", "busiest (6k+)"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # reference palette slots 1-4, fixed order


def route_key(X: pd.DataFrame) -> np.ndarray:
    return X["pu_zone"].astype(int).to_numpy() * 1000 + X["do_zone"].astype(int).to_numpy()


def main() -> None:
    df = common._frame("nyc")
    pool = df[df["split"] == "train"]
    Xte, yte, _ = common.load_test("nyc")
    counts = pd.Series(route_key(pool)).value_counts()
    n_route = pd.Series(route_key(Xte)).map(counts).fillna(0).to_numpy()
    bucket = pd.cut(n_route, BINS, right=False, labels=LABELS)

    rows = []
    for n in SIZES:
        f = common.RESULTS / "preds" / f"nyc_tabpfn-4-api-e1_{n}_s0.npy"
        if not f.exists():
            continue
        p = np.load(f)
        ctx = set(route_key(common.load_train("nyc", n)[0]))
        for lab in LABELS:
            m = np.asarray(bucket == lab)
            rows.append(dict(n_train=n, bucket=lab, share=m.mean(),
                             rmse=float(np.sqrt(np.mean((p[m] - yte[m]) ** 2))),
                             route_in_context=float(np.mean([k in ctx for k in route_key(Xte)[m]]))))
    res = pd.DataFrame(rows)
    res.to_csv(common.RESULTS / "nyc_routes.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for lab, color in zip(LABELS, COLORS):
        s = res[res.bucket == lab]
        ax.plot(s.n_train, s.rmse, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=lab, zorder=3)
        last, first = s.iloc[-1], s[s.n_train == 100_000].iloc[0]
        gain = 1 - last.rmse / first.rmse
        ax.annotate(f"{lab}\n{last.rmse:.3f}  ({gain:.0%} better than at 100k)",
                    (last.n_train, last.rmse), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    style(ax)
    ax.set_xlim(right=SIZES[-1] * 12)
    ax.set_title("NYC taxi ETA: the extra rows buy the long tail of rare routes\n"
                 "TabPFN-4 RMSE (log trip duration) on March 2024 trips, by route popularity",
                 fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("training rows in context (Jan-Feb 2024 trips)", fontsize=9, color=TEXT2)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(common.RESULTS / "nyc_routes.png", dpi=150, facecolor="white")
    piv = res.pivot(index="bucket", columns="n_train", values="rmse").loc[LABELS]
    piv.columns = [rows_fmt(c) for c in piv.columns]
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
