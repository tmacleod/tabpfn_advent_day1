"""NYC taxi ETA in minutes: which context gives the best ETA per credit? No model calls.

Reads saved TabPFN-4 test predictions (log seconds) and reports mean absolute error in
minutes on all trips and on rare-route trips (routes with < 60 Jan-Feb trips), for the
March test month (used to screen strategies) and April (the untouched confirmation month).

- "4x300k avg" averages the log-duration predictions of the 4 independent 300k random
  samples (seeds 0-3): several cheap contexts instead of one big one.
- Intervals are paired 95% bootstrap intervals over pickup days (trips on the same day
  share traffic and weather, so days, not trips, are the independent units).
- Credits per run are the price of that context with the standard 50k-row test set.

Usage: python scripts/nyc_story.py   -> results/nyc_minutes.csv, results/nyc_credits.png
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import common  # noqa: E402
from analyze_routes import route_key  # noqa: E402
from make_report import GRID, TEXT, TEXT2, rows_fmt  # noqa: E402

RARE = 60  # a route is rare if fewer than this many Jan-Feb trips share it
PREDS = common.RESULTS / "preds"
SEEDS = (0, 1, 2, 3)
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"


def nominal_credits() -> dict[int, int]:
    """n_train -> credits for a random-sample context with the 50k March test set."""
    out = {}
    for line in (common.RESULTS / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["dataset"] == "nyc" and r["model"] == "tabpfn-4-api-e1" and r.get("seed", 0) == 0:
            out[r["n_train"]] = r["credits_charged"]
    return out


def candidates(month: str) -> dict[str, tuple[np.ndarray, int]]:
    """label -> (log-duration predictions, nominal credits) for every saved run."""
    ds = "nyc" if month == "March" else "nyc_apr"
    cr = nominal_credits()
    out = {}
    for n in (10_000, 30_000, 100_000, 300_000, 1_100_000):
        f = PREDS / f"{ds}_tabpfn-4-api-e1_{n}_s0.npy"
        if f.exists():
            out[f"{rows_fmt(n)} random"] = (np.load(f), cr.get(n, 0))
    for strat in ("pair_balanced", "recent"):
        f = PREDS / f"{ds}_tabpfn-4-api-e1@{strat}_300000_s0.npy"
        if f.exists():
            out[f"300k {strat.replace('pair_', 'route-')}"] = (np.load(f), cr[300_000])
    for strat, tag in (("random", ""), ("route-balanced", "@pair_balanced")):
        fs = [PREDS / f"{ds}_tabpfn-4-api-e1{tag}_300000_s{s}.npy" for s in SEEDS]
        if all(f.exists() for f in fs):
            ps = [np.load(f) for f in fs]
            for s, p in zip(SEEDS, ps):
                out[f"300k {strat} s{s}"] = (p, cr[300_000])
            out[f"4x300k {strat} avg"] = (np.mean(ps, axis=0), 4 * cr[300_000])
    return out


def mae_min(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(np.exp(p) - np.exp(y))) / 60)


def day_bootstrap(a: np.ndarray, b: np.ndarray, y: np.ndarray, day: np.ndarray, mask: np.ndarray,
                  reps: int = 2000) -> tuple[float, float, float]:
    """MAE(a) - MAE(b) in minutes on ``mask`` rows, with a 95% interval resampling days."""
    ea = np.abs(np.exp(a) - np.exp(y)) / 60
    eb = np.abs(np.exp(b) - np.exp(y)) / 60
    days = np.unique(day[mask])
    per = pd.DataFrame({"d": day[mask], "a": ea[mask], "b": eb[mask]}).groupby("d").agg(["sum", "count"])
    sa, sb, cnt = per[("a", "sum")].to_numpy(), per[("b", "sum")].to_numpy(), per[("a", "count")].to_numpy()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(days), (reps, len(days)))
    diff = (sa[idx].sum(1) - sb[idx].sum(1)) / cnt[idx].sum(1)
    point = (sa.sum() - sb.sum()) / cnt.sum()
    return float(point), float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))


def main() -> None:
    pool = common._frame("nyc")
    pool = pool[pool["split"] == "train"]
    counts = pd.Series(route_key(pool)).value_counts()
    rows, comparisons = [], []
    for month in ("March", "April"):
        ds = "nyc" if month == "March" else "nyc_apr"
        Xte, yte, _ = common.load_test(ds)
        rare = pd.Series(route_key(Xte)).map(counts).fillna(0).to_numpy() < RARE
        day = Xte["day"].to_numpy()
        cands = candidates(month)
        for label, (p, cr) in cands.items():
            rows.append(dict(month=month, run=label, credits=cr, mae_all_min=mae_min(p, yte),
                             mae_rare_min=mae_min(p[rare], yte[rare]), n_rare=int(rare.sum()),
                             rmse_log=float(np.sqrt(np.mean((p - yte) ** 2)))))
        for a, b in (("300k route-balanced", "300k random"), ("300k route-balanced", "1.1M random"),
                     ("4x300k random avg", "1.1M random"), ("4x300k route-balanced avg", "1.1M random")):
            if a in cands and b in cands:
                for scope, m in (("all", np.ones_like(rare)), ("rare", rare)):
                    d, lo, hi = day_bootstrap(cands[a][0], cands[b][0], yte, day, m)
                    comparisons.append(dict(month=month, a=a, b=b, scope=scope,
                                            diff_min=d, ci_lo=lo, ci_hi=hi))
    res = pd.DataFrame(rows)
    res.to_csv(common.RESULTS / "nyc_minutes.csv", index=False)
    cmp = pd.DataFrame(comparisons)
    cmp.to_csv(common.RESULTS / "nyc_comparisons.csv", index=False)
    with pd.option_context("display.width", 200):
        print(res.round(3).to_string(index=False))
        print("\nMAE(a) - MAE(b), minutes, paired 95% interval over pickup days (negative = a is better)")
        print(cmp.round(3).to_string(index=False))
    plot(res)


def plot(res: pd.DataFrame) -> None:
    months = [m for m in ("March", "April") if m in set(res.month)]
    fig, axes = plt.subplots(len(months), 2, figsize=(11, 4.2 * len(months)), squeeze=False)
    for r, month in enumerate(months):
        sub = res[res.month == month]
        for c, (col, title) in enumerate((("mae_all_min", "all trips"),
                                          ("mae_rare_min", f"rare routes (<{RARE} Jan-Feb trips)"))):
            ax = axes[r][c]
            curve = sub[sub.run.str.endswith(" random") & ~sub.run.str.startswith("4x")]
            curve = curve.assign(n=curve.run.str.split().str[0]).sort_values("credits")
            ax.plot(curve.credits, curve[col], color=BLUE, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=3, label="random sample, 10k to 1.1M rows")
            for _, p in curve.iterrows():
                ax.annotate(p.n, (p.credits, p[col]), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=7, color=TEXT2)
            for pattern, color, lab in (("300k route-balanced", ORANGE, "300k route-balanced"),
                                        ("4x300k", GREEN, "average of 4 x 300k samples")):
                pts = sub[sub.run.str.startswith(pattern) & ~sub.run.str.contains(" s[0-9]$", regex=True)]
                seeds = sub[sub.run.str.startswith(pattern) & sub.run.str.contains(" s[0-9]$", regex=True)]
                if not seeds.empty:  # seed spread as a faint strip behind the point
                    ax.scatter(seeds.credits, seeds[col], color=color, alpha=0.35, s=18, zorder=2)
                for _, p in pts.iterrows():
                    ax.scatter(p.credits, p[col], color=color, s=60, edgecolor="white", linewidth=1.2,
                               zorder=4, label=p.run if pattern == "4x300k" else lab)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1e3:g}k"))
            ax.grid(True, color=GRID)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=TEXT2, labelsize=8)
            ax.set_title(f"{month} 2024 test trips: {title}", fontsize=10, color=TEXT, loc="left")
            ax.set_xlabel("TabPFN-4 API credits for the context", fontsize=8, color=TEXT2)
            ax.set_ylabel("mean ETA error (minutes)", fontsize=8, color=TEXT2)
        axes[r][0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle("NYC taxi ETA: error vs credits spent on the context (lower-left is better)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(common.RESULTS / "nyc_credits.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
