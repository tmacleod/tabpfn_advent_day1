"""Rebuild every table and figure in results/ from runs.jsonl and saved predictions.

Spends no credits and calls no model: scaling curves + summary.md here, then the NYC
route-popularity analysis (analyze_routes.py), minutes/credits story (nyc_story.py) and the
remaining paired intervals (significance.py -> other_comparisons.csv).

Usage: python scripts/make_report.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from common import RESULTS, SPECS  # noqa: E402

# Fixed colour per model (never by rank). Validated all-pairs; labels give relief.
MODELS = {  # key prefix -> (display name, colour)
    "tabpfn-4-api": ("TabPFN-4 (API)", "#257de0"),
    "tabpfn-3.5": ("TabPFN-3.5", "#f47230"),
    # CatBoost's time includes its depth search + early stopping, then refit + predict
    "catboost-gpu": ("CatBoost (GPU, light search)", "#00b894"),
    # same model, slower search (lr 0.03, up to 30k trees), full pools + HIGGS 1.1M: same hue, hollow + dashed
    "catboost-slow-gpu": ("CatBoost (GPU, slower search)", "#00b894"),
    # Numerai only: Numerai's example-model settings translated to CatBoost (lr 0.01, 2000 trees, depth 5, rsm 0.1); no search
    "catboost-preset-cpu": ("CatBoost, Numerai example settings", "#f2a600"),
}
TITLES = {
    "higgs": "HIGGS: particle physics, classification\nROC AUC (higher is better)",
    "nyc": "NYC taxi: booking-time ETA, regression\nRMSE of log duration (lower is better)",
    "numerai": "Numerai: stock returns, regression\nmean per-date rank corr (higher is better)",
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def family(model: str) -> str | None:
    for k in MODELS:
        if model.startswith(k):
            return k
    return None


def load() -> pd.DataFrame:
    rows = [json.loads(line) for line in (RESULTS / "runs.jsonl").read_text().splitlines()]
    df = pd.DataFrame(rows)
    df["family"] = df["model"].map(family)
    return df[df["family"].notna()]


def rows_fmt(x, _=None) -> str:
    return f"{x / 1e6:g}M" if x >= 1e6 else f"{x / 1e3:g}k"


def style(ax) -> None:
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(rows_fmt))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
    ax.grid(True, which="major", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)


def label_ends(ax, ends, gap_pt: float = 11) -> None:
    """Value labels at line ends (the legend names the models), nudged apart vertically if they collide."""
    ax.get_ylim()  # settle autoscaling before converting to display units
    px = ax.figure.dpi / 72
    pts = sorted((ax.transData.transform((x, y))[1] / px, x, y, t) for x, y, t in ends)
    placed = []
    for ydisp, x, y, t in pts:
        target = max(ydisp, placed[-1] + gap_pt) if placed else ydisp
        placed.append(target)
        moved = target - ydisp > 2  # a nudged label gets a thin leader line back to its point
        ax.annotate(t, (x, y), xytext=(10 if moved else 7, target - ydisp), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT,
                    arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=0.6, shrinkA=1, shrinkB=4)
                    if moved else None)


def curve_plot(df: pd.DataFrame, value: str, fname: str, ylabel_fn) -> None:
    datasets = [d for d in ["higgs", "nyc", "numerai"] if d in set(df.dataset)]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.2), squeeze=False)
    for ax, name in zip(axes[0], datasets):
        sub = df[df.dataset == name]
        col = value if value != "metric" else SPECS[name].metric
        ends = []  # (x, y, text) of each line's last point, labelled after all lines are drawn
        for fam, (label, color) in MODELS.items():
            # scaling curves use plain random samples only; selection strategies (model "...@x") are compared elsewhere
            s = sub[(sub.family == fam) & (sub.seed == 0) & ~sub.model.str.contains("@")].sort_values("n_train")
            s = s.dropna(subset=[col])
            if s.empty:
                continue
            hollow = fam == "catboost-slow-gpu"
            ax.plot(s.n_train, s[col], color=color, linewidth=2, solid_capstyle="round",
                    linestyle="--" if hollow else "-", marker="o", markersize=7,
                    markerfacecolor="white" if hollow else color,
                    markeredgecolor=color if hollow else "white", markeredgewidth=1.5 if not hollow else 2,
                    label=label, zorder=3)
            last = s.iloc[-1]
            v = last[col]
            ends.append((last.n_train, v, f"{v:.4f}" if abs(v) < 0.1 else f"{v:.4g}"))
        style(ax)
        if value == "fit_predict_s":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
        ax.margins(x=0.25)
        label_ends(ax, ends)
        ax.set_title(TITLES[name] if value == "metric" else ylabel_fn(name),
                     fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("training rows in context", fontsize=9, color=TEXT2)
    first = set(axes[0][0].get_legend_handles_labels()[1])
    for i, ax in enumerate(axes[0]):  # a legend wherever a panel has a series the first one lacks
        if i == 0 or set(ax.get_legend_handles_labels()[1]) - first:
            ax.legend(frameon=False, fontsize=8, loc="upper left" if i else "best")
    fig.tight_layout()
    fig.savefig(RESULTS / fname, dpi=150, facecolor="white")
    plt.close(fig)


def table(df: pd.DataFrame) -> str:
    out = []
    for name in ["higgs", "nyc", "numerai"]:
        sub = df[(df.dataset == name) & (df.seed == 0)]
        if sub.empty:
            continue
        m = SPECS[name].metric
        piv = sub.pivot_table(index="n_train", columns="model", values=m, aggfunc="first")
        tim = sub.pivot_table(index="n_train", columns="model", values="fit_predict_s", aggfunc="first")
        out.append(f"\n### {name} ({m}, {'higher' if SPECS[name].higher_is_better else 'lower'} is better)\n")
        cols = list(piv.columns)
        out.append("| train rows | " + " | ".join(cols) + " |")
        out.append("|---:|" + "---:|" * len(cols))
        for n, r in piv.iterrows():
            cells = [f"{r[c]:.4f} ({tim.loc[n, c]:.0f}s)" if pd.notna(r[c]) else "" for c in cols]
            out.append(f"| {rows_fmt(n)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    df = load()
    curve_plot(df, "metric", "scaling_accuracy.png", None)
    curve_plot(df, "fit_predict_s", "scaling_runtime.png",
               lambda n: f"{n}: wall-clock seconds, fit + predict 50k test rows\n"
                         "(CatBoost light search: includes depth search and early stopping)")
    md = table(df)
    (RESULTS / "summary.md").write_text("# Results (value, wall-clock seconds)\n" + md + "\n")
    print(md)
    # the NYC deep-dives and the remaining paired intervals, also from saved predictions only
    import analyze_routes
    import nyc_story
    import significance
    analyze_routes.main()
    nyc_story.main()
    significance.main()
