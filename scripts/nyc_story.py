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
    plot_hero(res, rid)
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
    fig, axes = plt.subplots(1, len(LATE), figsize=(12.5, 3.4), sharey=True)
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
        mid = (sub[col].loc[[r for r, _, _ in rows]].min() + sub[col].loc[[r for r, _, _ in rows]].max()) / 2
        ax.set_xlim(mid - 0.065, mid + 0.065)  # every panel spans 13 percentage points: gaps compare across panels
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.02))
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([lab for _, _, lab in rows], fontsize=9, color=TEXT)
    axes[0].set_ylim(len(rows) - 0.5, -0.7)
    ten = sub["off_gt_10min"]
    fig.suptitle(f"Rider's view: on rare routes, {ten['300k route-balanced']:.0%} of {month} ETAs miss by 10+ min "
                 f"with route-balanced trips, {ten['1.1M random']:.0%} with 1.1M random ones",
                 fontsize=11, color=TEXT, x=0.01, ha="left", fontweight="bold")
    five = allt["off_gt_5min"]
    fig.text(0.01, 0.835, f"Share of the {RARE_N[month]:,} {month} 2024 test trips on rare routes whose ETA misses by "
             "more than each threshold (lower is better; every panel spans 13 points).\nAll three thresholds shown, "
             f"none picked. Across all trips the four stay within {five.min():.0%}-{five.max():.0%} off by more than 5 min.",
             fontsize=8, color=TEXT2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(common.RESULTS / "nyc_rider.png", dpi=170, facecolor="white")
    plt.close(fig)


def plot_hero(res: pd.DataFrame, rid: pd.DataFrame | None = None) -> None:
    """The headline: three TabPFN-4 contexts and full-data CatBoost, rare routes and all trips at the
    same minutes-per-inch, April filled (confirmation month) and March hollow (month used to choose)."""
    need = {"300k random", "1.1M random", "300k route-balanced", "CatBoost all 5.8M"}
    if not all(need <= set(res[res.month == m].run) for m in ("March", "April")):
        return
    rows = [("CatBoost all 5.8M", AQUA, "CatBoost, all 5.8M trips", "local GPU, no credits"),
            ("300k random", BLUE, "TabPFN-4, 300k random trips", None),
            ("1.1M random", BLUE, "TabPFN-4, 1.1M random trips", None),
            ("300k route-balanced", ORANGE, "TabPFN-4, 300k route-balanced", None)]
    cols = (("mae_rare_min", "rare routes"), ("mae_all_min", "all trips"))
    vals = {c: [] for c, _ in cols}
    for month in ("March", "April"):
        sub = res[res.month == month]
        for c, _ in cols:
            vals[c] += list(sub[sub.run.str.match(r"(300k random|1\.1M random|300k route-balanced|CatBoost all 5\.8M)( s[0-9])?$")][c])
    span = {c: (min(v) - 0.18, max(v) + 0.18) for c, v in vals.items()}
    width = [span[c][1] - span[c][0] for c, _ in cols]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, gridspec_kw=dict(width_ratios=width, wspace=0.04))
    for ax, (col, title) in zip(axes, cols):
        for month, dy, filled in (("April", -0.13, True), ("March", 0.17, False)):
            sub = res[res.month == month].set_index("run")
            for y, (run, color, _, _) in enumerate(rows):
                seeds = sub[sub.index.str.match(rf"{run} s[0-9]$")][col]
                if len(seeds) > 1:  # range over 4 independent 300k draws
                    ax.plot([seeds.min(), seeds.max()], [y + dy] * 2, color=color, linewidth=5 if filled else 3,
                            alpha=0.28, solid_capstyle="round", zorder=2)
                v = sub.loc[run, col]
                ax.scatter(v, y + dy, s=110 if filled else 60, color=color if filled else "white",
                           edgecolor="white" if filled else color, linewidth=2 if filled else 1.8, zorder=3)
                if filled:
                    ax.annotate(f"{v:.2f}", (v, y + dy), xytext=(0, 9), textcoords="offset points",
                                ha="center", va="bottom", fontsize=10 if col == "mae_rare_min" else 8.5,
                                color=TEXT, fontweight="bold" if run == "300k route-balanced" else "normal")
        ax.set_xlim(*span[col])
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left", fontweight="bold")
        ax.grid(True, axis="x", color=GRID)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8.5, length=0)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False)
    axes[0].set_xlabel("mean ETA error, minutes (lower is better)", fontsize=9, color=TEXT2, loc="left")
    axes[1].set_xlabel("same scale", fontsize=8, color=TEXT2)
    # the headline gap, April: 1.1M random -> 300k route-balanced on rare routes
    apr = res[res.month == "April"].set_index("run")
    a, b = apr.loc["1.1M random", "mae_rare_min"], apr.loc["300k route-balanced", "mae_rare_min"]
    ax, ya = axes[0], 3 - 0.13
    ax.plot([a, a], [2 - 0.13, ya], color=TEXT2, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
    ax.annotate("", (b + 0.05, ya), (a, ya), arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=2,
                                                             shrinkA=0, shrinkB=0, mutation_scale=14))
    share = apr.loc["300k route-balanced", "credits"] / apr.loc["1.1M random", "credits"]
    ax.text((a + b) / 2 + 0.05, ya + 0.1, f"\u2212{a - b:.2f} min, for {share:.0%} of the credits",
            ha="center", va="top", fontsize=9.5, color=TEXT)
    cr = apr["credits"]
    labels = [f"{lab}\n{note or f'{cr[run]:,.0f} credits'}" for run, _, lab, note in rows]
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(labels, fontsize=9.5, color=TEXT)
    axes[0].set_ylim(len(rows) - 0.45, -0.6)
    rare_share = apr.loc["1.1M random", "n_rare"] / 50_000
    lines = [f"TabPFN-4 with Jan-Feb 2024 trips as context. Rare route: fewer than {RARE} Jan-Feb trips "
             f"({rare_share:.0%} of test trips). Over all trips the three contexts are within about 0.1 min."]
    if rid is not None:
        r = rid[(rid.month == "April") & (rid.scope == "rare")].set_index("run")["off_gt_10min"]
        lines.append(f"For a rider on a rare route, the ETA misses by more than 10 min on {r['300k route-balanced']:.0%} "
                     f"of April trips with the route-balanced context, against {r['1.1M random']:.0%} with 1.1M random trips.")
    lines.append("Filled: April (confirmation month). Hollow: March (month used to choose the method). "
                 "Bars: range of 4 independent 300k draws; 1.1M is a single draw.")
    fig.suptitle("NYC taxi ETA: 300k route-balanced trips beat 1.1M random ones on rare routes",
                 fontsize=13, color=TEXT, x=0.01, ha="left", fontweight="bold", y=0.975)
    fig.text(0.01, 0.905, "\n".join(lines), fontsize=8.5, color=TEXT2, ha="left", va="top", linespacing=1.55)
    fig.subplots_adjust(left=0.23, right=0.99, top=0.74, bottom=0.12)
    fig.savefig(common.RESULTS / "nyc_hero.png", dpi=170, facecolor="white")
    plt.close(fig)


def plot(res: pd.DataFrame) -> None:
    """Rare-route ETA error against the credits spent on the context, March and April side by side."""
    months = [m for m in ("March", "April") if m in set(res.month)]
    fig, axes = plt.subplots(1, len(months), figsize=(11, 4.4), squeeze=False, sharey=True)
    col = "mae_rare_min"
    price_labels = []
    for ax, month in zip(axes[0], months):
        sub = res[res.month == month].set_index("run")
        curve = sub[sub.index.str.endswith(" random") & ~sub.index.str.startswith("4x")]
        curve = curve.assign(n=[r.split()[0] for r in curve.index]).sort_values("credits")
        ax.plot(curve.credits, curve[col], color=BLUE, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.3, zorder=3, label="TabPFN-4, random sample")
        for _, p in curve.iterrows():  # 10k, 30k and 100k all cost about the 12k minimum: labels to the left
            left = p.credits < 20_000
            ax.annotate(f"{p.n} rows", (p.credits, p[col]), xytext=(-9, 0) if left else (0, 9),
                        textcoords="offset points", ha="right" if left else "center",
                        va="center" if left else "bottom", fontsize=8, color=TEXT2, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none", alpha=0.85))
        for s in SEEDS:  # the 4 independent route-balanced draws, faint
            if f"300k route-balanced s{s}" in sub.index:
                ax.scatter(sub.loc[f"300k route-balanced s{s}", "credits"], sub.loc[f"300k route-balanced s{s}", col],
                           color=ORANGE, alpha=0.35, s=22, zorder=2)
        ax.scatter(sub.loc["300k route-balanced", "credits"], sub.loc["300k route-balanced", col], color=ORANGE,
                   s=90, edgecolor="white", linewidth=2, zorder=4, label="TabPFN-4, 300k route-balanced (4 draws faint)")
        for run, color, lab in (("4x300k random avg", BLUE, "average of 4 random 300k contexts"),
                                ("4x300k route-balanced avg", ORANGE, "average of 4 route-balanced 300k contexts")):
            if run in sub.index:
                ax.scatter(sub.loc[run, "credits"], sub.loc[run, col], s=70, color="white", edgecolor=color,
                           linewidth=2, zorder=4, label=lab)
        if "CatBoost all 5.8M" in sub.index:
            ax.axhline(sub.loc["CatBoost all 5.8M", col], color=AQUA, linewidth=1.5, linestyle=(0, (4, 3)),
                       zorder=1, label="CatBoost on all 5.8M trips (local GPU, no credits)")
        # the two moves from a random 300k context: buy 3.7x the rows, or choose the same number differently
        a3, a11, rb = (sub.loc[r] for r in ("300k random", "1.1M random", "300k route-balanced"))
        for p in (a3, a11):
            ax.annotate("", (rb.credits, rb[col]), (p.credits, p[col]),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, linewidth=1.4, shrinkA=6, shrinkB=7,
                                        mutation_scale=12))
        ax.text(rb.credits * 0.9, (a3[col] + rb[col]) / 2, f"same price\n\u2212{a3[col] - rb[col]:.2f} min",
                ha="right", va="center", fontsize=8.5, color=TEXT)
        ax.set_xscale("log")
        ax.set_xlim(5e3, 9e5)
        ax.set_ylim(7.4, 13.4)
        price_labels.append((ax, rb, a11))  # placed after the layout settles, so the angle matches the arrow
        ax.set_xticks([12_000, 61_683, 246_732, 539_546])
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1e3:,.0f}k"))
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.grid(True, color=GRID)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8.5)
        ax.set_title(f"{month} 2024: {int(sub.n_rare.iloc[0]):,} rare-route test trips"
                     + (" (confirmation month)" if month == "April" else " (used to choose)"),
                     fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("TabPFN-4 API credits for the context (log scale)", fontsize=8.5, color=TEXT2)
    axes[0][0].set_ylabel("mean ETA error on rare routes, minutes", fontsize=8.5, color=TEXT2)
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.01, 0.935),
               ncol=3, handletextpad=0.4, columnspacing=1.6)
    fig.suptitle("Which rows to pay for: rare-route ETA error against the credits spent on the context",
                 fontsize=12, color=TEXT, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    for ax, rb, a11 in price_labels:
        (x0, y0), (x1, y1) = (ax.transData.transform(q) for q in ((rb.credits, rb[col]), (a11.credits, a11[col])))
        ax.annotate(f"{rb.credits / a11.credits:.0%} of the price: \u2212{a11[col] - rb[col]:.2f} min",
                    ((a11.credits * rb.credits) ** 0.5, (a11[col] + rb[col]) / 2), xytext=(0, -6),
                    textcoords="offset points", ha="center", va="top", fontsize=8.5, color=TEXT,
                    rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)), rotation_mode="anchor")
    fig.savefig(common.RESULTS / "nyc_credits.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
