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
BLUE, ORANGE, MUTED = "#257de0", "#f47230", "#b5b5b5"  # TabPFN-4 random, route-balanced (as in every NYC figure), other buckets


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
    runs = [(n, "random", f"nyc_tabpfn-4-api-e1_{n}_s0.npy") for n in SIZES]
    runs.append((300_000, "route-balanced", "nyc_tabpfn-4-api-e1@pair_balanced_300000_s0.npy"))
    for n, context, fname in runs:
        f = common.RESULTS / "preds" / fname
        if not f.exists():
            continue
        p = np.load(f)
        strategy = "pair_balanced" if context == "route-balanced" else "random"
        ctx = set(route_key(common.load_train("nyc", n, strategy)[0]))
        for lab in LABELS:
            m = np.asarray(bucket == lab)
            rows.append(dict(n_train=n, bucket=lab, share=m.mean(),
                             rmse=float(np.sqrt(np.mean((p[m] - yte[m]) ** 2))),
                             route_in_context=float(np.mean([k in ctx for k in route_key(Xte)[m]])),
                             context=context))
    res = pd.DataFrame(rows)
    res.to_csv(common.RESULTS / "nyc_routes.csv", index=False)
    plot(res)
    rnd = res[res.context == "random"]
    piv = rnd.pivot(index="bucket", columns="n_train", values="rmse").loc[LABELS]
    piv.columns = [rows_fmt(c) for c in piv.columns]
    print(piv.round(4).to_string())
    print(res[res.context == "route-balanced"].round(4).to_string(index=False))


def plot(res: pd.DataFrame) -> None:
    """Left: error by route popularity as random contexts grow (rare routes highlighted).
    Right: the mechanism, the share of rare-route test trips whose route is in the context at all."""
    rnd, rb = res[res.context == "random"], res[res.context == "route-balanced"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    for lab in LABELS[::-1]:
        s = rnd[rnd.bucket == lab]
        rare = lab == LABELS[0]
        ax.plot(s.n_train, s.rmse, color=BLUE if rare else MUTED, linewidth=2.4 if rare else 1.4,
                marker="o", markersize=7 if rare else 4.5, markeredgecolor="white", markeredgewidth=1.3,
                zorder=3 if rare else 2)
        last = s.iloc[-1]
        ref = s[s.n_train == 100_000].iloc[0] if (s.n_train == 100_000).any() else s.iloc[0]  # partial reruns
        ax.annotate(f"{lab.split(' (')[0]} ({lab.split('(')[1].rstrip(')').replace(' trips', '')}, "
                    f"{last.share:.0%} of trips)\n{last.rmse:.3f}, {1 - last.rmse / ref.rmse:.1%} lower than at "
                    f"{rows_fmt(ref.n_train)}",
                    (last.n_train, last.rmse), xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=8, color=TEXT if rare else TEXT2, fontweight="bold" if rare else "normal")
    if not rb.empty:
        r = rb[rb.bucket == LABELS[0]].iloc[0]
        ax.scatter(r.n_train, r.rmse, s=95, color=ORANGE, edgecolor="white", linewidth=2, zorder=4)
        ax.annotate(f"rare routes, 300k route-balanced: {r.rmse:.3f}", (r.n_train, r.rmse), xytext=(0, -13),
                    textcoords="offset points", ha="center", va="top", fontsize=8, color=TEXT)
    style(ax)
    ax.set_xlim(7e3, 1.0e7)
    ax.set_xticks([1e4, 1e5, 1e6])
    ax.set_title("Error by route popularity (RMSE of log duration, lower is better)", fontsize=9.5,
                 color=TEXT, loc="left")
    ax.set_xlabel("training rows in context (random sample)", fontsize=9, color=TEXT2)

    s = rnd[rnd.bucket == LABELS[0]]
    ax2.plot(s.n_train, s.route_in_context, color=BLUE, linewidth=2.4, marker="o", markersize=7,
             markeredgecolor="white", markeredgewidth=1.3, zorder=3)
    for _, q in s.iterrows():
        ax2.annotate(f"{q.route_in_context:.0%}", (q.n_train, q.route_in_context), xytext=(-4, 8),
                     textcoords="offset points", ha="right", fontsize=8.5, color=TEXT)
    if not rb.empty:
        r = rb[rb.bucket == LABELS[0]].iloc[0]
        ax2.scatter(r.n_train, r.route_in_context, s=95, color=ORANGE, edgecolor="white", linewidth=2, zorder=4)
        ax2.annotate(f"{r.route_in_context:.0%} with 300k\nroute-balanced rows", (r.n_train, r.route_in_context),
                     xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=8.5,
                     color=TEXT, fontweight="bold")
    style(ax2)
    ax2.set_xlim(7e3, 2e6)
    ax2.set_xticks([1e4, 1e5, 1e6])
    ax2.set_ylim(0, 1.05)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.set_title("Rare-route test trips whose route is in the context at all", fontsize=9.5, color=TEXT, loc="left")
    ax2.set_xlabel("training rows in context", fontsize=9, color=TEXT2)
    fig.suptitle("Why more rows help rare routes: more of those routes make it into the context",
                 fontsize=12, color=TEXT, x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.905, "TabPFN-4, March 2024 test trips, bucketed by how many Jan-Feb trips share the "
             "trip's pickup-dropoff route.\nBusy routes are covered by any "
             "context; rare ones only by a big or a route-balanced one.", fontsize=8.5, color=TEXT2, ha="left", va="top", linespacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(common.RESULTS / "nyc_routes.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
