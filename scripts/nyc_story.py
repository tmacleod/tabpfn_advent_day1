"""NYC taxi ETA in minutes: which context gives the best ETA per credit? No model calls.

Reads saved TabPFN-4 test predictions (log seconds) and reports mean absolute error in
minutes on all trips and on rare-route trips (routes with < 60 Jan-Feb trips), for the
March test month (used to screen strategies) and April (the untouched confirmation month).

- "4x300k avg" averages the log-duration predictions of the 4 independent 300k random
  samples (seeds 0-3): several cheap contexts instead of one big one.
- Intervals are paired 95% bootstrap intervals over pickup days (trips on the same day
  share traffic and weather, so days, not trips, are the independent units).
- Credits per run are the price of that context with the standard 50k-row test set.
- CatBoost (local GPU, no credits) is scored the same way as a baseline: "CatBoost 300k",
  "CatBoost 1.1M", "CatBoost all 5.8M" (the whole Jan-Feb pool), "CatBoost 300k route-balanced".

Usage: python scripts/nyc_story.py   -> results/nyc_minutes.csv, nyc_comparisons.csv,
                                      nyc_rider.csv, nyc_rider_comparisons.csv,
                                      nyc_credits.png, nyc_hero.png, nyc_rider.png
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
LATE = (2, 5, 10)  # "rider's view": share of ETAs off by more than this many minutes (all shown, none picked)
RARE_N: dict[str, int] = {}  # month -> number of rare-route test trips, filled by main()
RIDER_RUNS = ("300k random", "1.1M random", "300k route-balanced", "CatBoost all 5.8M")
PREDS = common.RESULTS / "preds"
SEEDS = (0, 1, 2, 3)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"  # palette slots 1-4, fixed order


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
    full = common.train_pool_size("nyc")
    for n, tag, label in ((300_000, "", "CatBoost 300k"), (1_100_000, "", "CatBoost 1.1M"),
                          (full, "", "CatBoost all 5.8M"),
                          (300_000, "@pair_balanced", "CatBoost 300k route-balanced"),
                          (full, "slow", "CatBoost slow all 5.8M")):  # lr 0.03 search, see run_gbdt_gpu.py
        f = PREDS / (f"{ds}_catboost-slow-gpu_{n}_s0.npy" if tag == "slow" else f"{ds}_catboost-gpu{tag}_{n}_s0.npy")
        if f.exists():
            out[label] = (np.load(f), float("nan"))  # local GPU: no API credits
    for tag, strat in (("", "random"), ("@pair_balanced", "route-balanced")):  # seed repeats at 300k
        for s in SEEDS:
            f = PREDS / f"{ds}_catboost-gpu{tag}_300000_s{s}.npy"
            if f.exists():
                out[f"CatBoost 300k {strat} s{s}"] = (np.load(f), float("nan"))
    return out


def mae_min(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(np.exp(p) - np.exp(y))) / 60)


def day_bootstrap(a: np.ndarray, b: np.ndarray, y: np.ndarray, day: np.ndarray, mask: np.ndarray,
                  reps: int = 2000) -> tuple[float, float, float]:
    """MAE(a) - MAE(b) in minutes on ``mask`` rows, with a 95% interval resampling days."""
    return paired_day_bootstrap(np.abs(np.exp(a) - np.exp(y)) / 60, np.abs(np.exp(b) - np.exp(y)) / 60,
                                day, mask, reps)


def paired_day_bootstrap(ea: np.ndarray, eb: np.ndarray, day: np.ndarray, mask: np.ndarray,
                         reps: int = 2000) -> tuple[float, float, float]:
    """mean(ea) - mean(eb) over ``mask`` rows (any per-trip loss), 95% interval resampling days."""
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
    rows, comparisons, rider, rider_cmp = [], [], [], []
    for month in ("March", "April"):
        ds = "nyc" if month == "March" else "nyc_apr"
        Xte, yte, _ = common.load_test(ds)
        rare = pd.Series(route_key(Xte)).map(counts).fillna(0).to_numpy() < RARE
        RARE_N[month] = int(rare.sum())
        day = Xte["day"].to_numpy()
        cands = candidates(month)
        for label, (p, cr) in cands.items():
            rows.append(dict(month=month, run=label, credits=cr, mae_all_min=mae_min(p, yte),
                             mae_rare_min=mae_min(p[rare], yte[rare]), n_rare=int(rare.sum()),
                             rmse_log=float(np.sqrt(np.mean((p - yte) ** 2)))))
        for run in RIDER_RUNS:
            if run in cands:
                e = np.abs(np.exp(cands[run][0]) - np.exp(yte)) / 60
                for scope, m in (("all", np.ones_like(rare)), ("rare", rare)):
                    rider.append(dict(month=month, run=run, scope=scope,
                                      **{f"off_gt_{t}min": float((e[m] > t).mean()) for t in LATE}))
        if {"300k route-balanced", "1.1M random"} <= set(cands):
            ea, eb = (np.abs(np.exp(cands[r][0]) - np.exp(yte)) / 60 for r in ("300k route-balanced", "1.1M random"))
            for t in LATE:
                for scope, m in (("all", np.ones_like(rare)), ("rare", rare)):
                    d, lo, hi = paired_day_bootstrap((ea > t).astype(float), (eb > t).astype(float), day, m)
                    rider_cmp.append(dict(month=month, a="300k route-balanced", b="1.1M random",
                                          threshold_min=t, scope=scope, diff_share=d, ci_lo=lo, ci_hi=hi))
        for a, b in (("300k route-balanced", "300k random"), ("300k route-balanced", "1.1M random"),
                     ("4x300k random avg", "1.1M random"), ("4x300k route-balanced avg", "1.1M random"),
                     # TabPFN-4 against the CatBoost baseline, and route-balancing applied to CatBoost
                     ("300k random", "CatBoost 300k"), ("1.1M random", "CatBoost 1.1M"),
                     ("1.1M random", "CatBoost all 5.8M"), ("300k route-balanced", "CatBoost all 5.8M"),
                     ("1.1M random", "CatBoost slow all 5.8M"), ("300k route-balanced", "CatBoost slow all 5.8M"),
                     ("CatBoost 300k route-balanced", "CatBoost 300k")):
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
    rid = pd.DataFrame(rider)
    rid.to_csv(common.RESULTS / "nyc_rider.csv", index=False)
    rcmp = pd.DataFrame(rider_cmp)
    rcmp.to_csv(common.RESULTS / "nyc_rider_comparisons.csv", index=False)
    with pd.option_context("display.width", 200):
        print("\nShare of ETAs off by more than t minutes")
        print(rid.round(3).to_string(index=False))
        print(rcmp.round(3).to_string(index=False))
    plot(res)
    plot_hero(res)
    plot_rider(rid)


def plot_rider(rid: pd.DataFrame, month: str = "April") -> None:
    """Rider's view: how often the ETA is off by more than 2, 5 and 10 minutes on rare routes."""
    sub = rid[(rid.month == month) & (rid.scope == "rare")].set_index("run")
    allt = rid[(rid.month == month) & (rid.scope == "all")].set_index("run")
    rows = [(r, c, lab) for r, c, lab in (
        ("300k random", BLUE, "TabPFN-4, 300k random trips"),
        ("1.1M random", BLUE, "TabPFN-4, 1.1M random trips"),
        ("300k route-balanced", ORANGE, "TabPFN-4, 300k route-balanced trips"),
        ("CatBoost all 5.8M", AQUA, "CatBoost, all 5.8M trips")) if r in sub.index]
    if len(rows) < 3:
        return
    fig, axes = plt.subplots(1, len(LATE), figsize=(12, 3.3), sharey=True)
    for ax, t in zip(axes, LATE):
        col = f"off_gt_{t}min"
        for y, (run, color, _) in enumerate(rows):
            v = sub.loc[run, col]
            ax.scatter(v, y, s=90, color=color, edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{v:.0%}", (v, y), xytext=(0, 11), textcoords="offset points",
                        ha="center", fontsize=9, color=TEXT)
        ax.set_title(f"off by more than {t} min", fontsize=10, color=TEXT, loc="left")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
        ax.grid(True, axis="x", color=GRID)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8, length=0)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([lab for _, _, lab in rows], fontsize=9, color=TEXT)
    axes[0].set_ylim(len(rows) - 0.5, -0.7)
    fig.suptitle(f"Rider's view, {month} 2024 rare-route trips: how often is the ETA badly off?",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    five = allt["off_gt_5min"]
    fig.text(0.01, 0.885, f"share of the {RARE_N[month]:,} test trips on rare routes whose ETA misses by more than "
             "the threshold (lower is better). Across all trips the four contexts stay within "
             f"{five.min():.0%}-{five.max():.0%} off by more than 5 min.", fontsize=8, color=TEXT2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(common.RESULTS / "nyc_rider.png", dpi=150, facecolor="white")
    plt.close(fig)


def plot_hero(res: pd.DataFrame, month: str = "April") -> None:
    """The headline as a dot plot: three contexts, two error measures, seed ranges as whiskers."""
    sub = res[res.month == month].set_index("run")
    if not {"300k random", "1.1M random", "300k route-balanced"} <= set(sub.index):
        return
    rows = [("300k random", BLUE, "300k random trips"), ("1.1M random", BLUE, "1.1M random trips"),
            ("300k route-balanced", ORANGE, "300k route-balanced trips")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, (col, title) in zip(axes, (("mae_rare_min", f"rare routes ({int(sub.n_rare.iloc[0]):,} trips)"),
                                       ("mae_all_min", "all 50,000 test trips"))):
        for y, (run, color, _) in enumerate(rows):
            v = sub.loc[run, col]
            seeds = sub[sub.index.str.match(rf"{run} s[0-9]$")][col] if "300k" in run else pd.Series(dtype=float)
            if len(seeds) > 1:  # range over 4 independent samples
                ax.plot([seeds.min(), seeds.max()], [y, y], color=color, linewidth=2, alpha=0.45,
                        solid_capstyle="round", zorder=2)
            ax.scatter(v, y, s=90, color=color, edgecolor="white", linewidth=2, zorder=3)
            ax.annotate(f"{v:.2f} min", (v, y), xytext=(0, 11), textcoords="offset points",
                        ha="center", fontsize=9, color=TEXT)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.grid(True, axis="x", color=GRID)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8, length=0)
        ax.set_xlabel("mean ETA error, minutes (lower is better)", fontsize=8, color=TEXT2)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    cr = sub["credits"]
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{lab}\n{cr[run] / 1e3:,.0f}k credits" for run, _, lab in rows],
                            fontsize=9, color=TEXT)
    axes[0].set_ylim(len(rows) - 0.5, -0.6)
    fig.suptitle(f"NYC taxi ETA, {month} 2024: 300k well-chosen trips beat 1.1M random ones, "
                 "at 1/9 of the credits", fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.text(0.01, 0.885, "TabPFN-4 trained on Jan-Feb trips; faint whiskers span 4 independent 300k samples",
             fontsize=8, color=TEXT2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(common.RESULTS / "nyc_hero.png", dpi=150, facecolor="white")
    plt.close(fig)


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
            for run, color, lab in (("300k route-balanced", ORANGE, "300k route-balanced (4 seeds faint)"),
                                    ("4x300k random avg", AQUA, "average of 4 random 300k contexts"),
                                    ("4x300k route-balanced avg", YELLOW, "average of 4 route-balanced 300k contexts")):
                pts = sub[sub.run == run]
                if run == "300k route-balanced":  # seed spread as faint dots behind the point
                    seeds = sub[sub.run.str.match(r"300k route-balanced s[0-9]$")]
                    ax.scatter(seeds.credits, seeds[col], color=color, alpha=0.35, s=18, zorder=2)
                for _, p in pts.iterrows():
                    ax.scatter(p.credits, p[col], color=color, s=64, edgecolor="white", linewidth=2,
                               zorder=4, label=lab)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1e3:g}k"))
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax.set_xlim(9e3, 8e5)  # same credit range in every panel
            ax.grid(True, color=GRID)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(colors=TEXT2, labelsize=8)
            ax.set_title(f"{month} 2024 test trips: {title}", fontsize=10, color=TEXT, loc="left")
            ax.set_xlabel("TabPFN-4 API credits for the context", fontsize=8, color=TEXT2)
            ax.set_ylabel("mean ETA error (minutes)", fontsize=8, color=TEXT2)
    # one shared legend under the title, outside the panels (inside, it covered the April all-trips curve)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.01, 0.965),
               ncol=len(labels), handletextpad=0.4, columnspacing=1.6)
    fig.suptitle("NYC taxi ETA: error vs credits spent on the context (lower-left is better)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(common.RESULTS / "nyc_credits.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
