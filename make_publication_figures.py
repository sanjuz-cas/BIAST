"""Build vector, Springer-ready figures from the archived Phase 3 result CSVs.

Example:
  python make_publication_figures.py --results phase3_clean_results.csv \
      --depth depth_selection_by_dataset.csv --output paper/figures

The script uses only aggregate experiment rows; it does not load benchmark
features or labels. Figures are exported as PDF (preferred for LaTeX) and
600-dpi PNG previews.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from scipy.stats import t


BLUE = "#315A7D"
TEAL = "#258A83"
GOLD = "#D69A32"
INK = "#202A33"
MUTED = "#5B6873"
PALE_BLUE = "#EAF1F6"
PALE_TEAL = "#E9F4F2"
PALE_GOLD = "#FBF4E7"


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.labelsize": 8.2,
        "axes.titlesize": 9.3,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#AAB3BB",
        "axes.linewidth": 0.65,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def save(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def box(ax, xy, wh, text, face, edge, fontsize=8, weight="normal"):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.035",
        linewidth=0.9, facecolor=face, edgecolor=edge,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=INK, fontsize=fontsize, weight=weight, linespacing=1.23)
    return patch


def arrow(ax, a, b, label=None, color=MUTED, rad=0.0, label_offset=(0, 0)):
    patch = FancyArrowPatch(
        a, b, arrowstyle="-|>", mutation_scale=9, linewidth=0.9,
        color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2,
    )
    ax.add_patch(patch)
    if label:
        mx, my = (a[0] + b[0]) / 2 + label_offset[0], (a[1] + b[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=6.8,
                color=color, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})


def architecture_figure(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.15, 1.85))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, (0.01, 0.62), (0.165, 0.22),
        "Train-fold\npreprocessing\n\nimpute + scale", PALE_BLUE, BLUE, 6.4)
    box(ax, (0.205, 0.62), (0.17, 0.22),
        "Spectral ASC\n\ncovariance / Gram eig.\nretain 95% energy", PALE_BLUE, BLUE, 6.2)
    box(ax, (0.405, 0.62), (0.145, 0.22),
        "Square QR\nrotation\n\nseeded orthogonal Q", PALE_BLUE, BLUE, 6.2)
    box(ax, (0.58, 0.62), (0.265, 0.22),
        "Tied analytic reconstruction\n\nHℓ = ReLU(Zℓ−1 Wℓ)\nDℓ = ridge(Hℓ → Zℓ−1); Zℓ = HℓDℓ",
        PALE_TEAL, TEAL, 6.1)
    box(ax, (0.875, 0.62), (0.115, 0.22),
        "Ridge\nreadout\n\nfixed λ /\ntrain LOO", PALE_GOLD, GOLD, 6.0)
    arrow(ax, (0.175, 0.73), (0.205, 0.73))
    arrow(ax, (0.375, 0.73), (0.405, 0.73))
    arrow(ax, (0.55, 0.73), (0.58, 0.73))
    arrow(ax, (0.845, 0.73), (0.875, 0.73))

    ax.text(0.5, 0.96, "BIAST Phase 3 pipeline", ha="center", va="center",
            fontsize=8.6, color=INK, weight="bold")
    ax.plot([0.025, 0.975], [0.49, 0.49], color="#D7DEE3", lw=0.65)
    ax.text(0.03, 0.40, "Layer output", ha="left", va="center", fontsize=6.4,
            weight="bold", color=TEAL)
    ax.text(0.03, 0.27, "Full feature mode concatenates [H₁, Z₁, …, Hℓ, Zℓ].",
            ha="left", va="center", fontsize=6.7, color=INK)
    ax.text(0.03, 0.16,
            "The first encoder is Gaussian; later encoders use the preceding decoder transpose.",
            ha="left", va="center", fontsize=6.7, color=INK)
    ax.text(0.03, 0.055,
            "Stopping: after at least 2 layers, relative raw-SSE gain < 0.01; maximum depth 20. The implementation does not train an independent reverse network.",
            ha="left", va="center", fontsize=6.7, color=MUTED)
    save(fig, output / "biast_phase3_pipeline")


def comparison_figure(results_path: Path, depth_path: Path, output: Path) -> None:
    data = pd.read_csv(results_path)
    data = data[data["status"].fillna("ok").astype(str).str.lower().isin(["ok", "complete", "success", "nan"])]
    methods = ["BIAST_full|loo", "RVFL|loo", "edRVFL_arch|loo"]
    data = data[data["method"].isin(methods)]
    wide = data.pivot_table(index=["dataset", "seed"], columns="method", values="accuracy", aggfunc="mean")
    wide = wide.dropna(subset=methods).reset_index()
    if wide.empty:
        raise ValueError("Expected complete paired results for BIAST_full|loo, RVFL|loo, and edRVFL_arch|loo")

    order = ["Advertisement", "Gina", "HAR_official", "Isolet", "Mfeat_factors", "Segment", "Spambase", "Sylva"]
    labels = {"HAR_official": "HAR (official)", "Mfeat_factors": "Mfeat factors"}
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 4.15), sharey=True, gridspec_kw={"wspace": 0.08})
    comparisons = [("RVFL|loo", "RVFL"), ("edRVFL_arch|loo", "Deep RVFL architecture")]
    y_positions = np.arange(len(order))[::-1]

    for ax, (method, title) in zip(axes, comparisons):
        diffs = wide.assign(diff_pp=(wide["BIAST_full|loo"] - wide[method]) * 100)
        per_dataset = diffs.groupby("dataset", sort=False).diff_pp.mean()
        vals = np.array([per_dataset.get(ds, np.nan) for ds in order])
        ok = np.isfinite(vals)
        ax.axvline(0, color="#7F8991", lw=0.85, zorder=0)
        ax.scatter(vals[ok], y_positions[ok], s=25, marker="o", color=BLUE,
                   edgecolor="white", linewidth=0.55, zorder=3)

        d = per_dataset.dropna().to_numpy()
        mean = float(np.mean(d))
        if len(d) > 1:
            half = float(t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / np.sqrt(len(d)))
        else:
            half = 0.0
        summary_y = -1.0
        ax.errorbar(mean, summary_y, xerr=half, fmt="D", ms=4.5, color=TEAL,
                    ecolor=TEAL, elinewidth=1.2, capsize=2.5, zorder=4)
        ax.text(mean, summary_y - 0.42, f"mean {mean:+.2f} pp; 95% CI [{mean-half:+.2f}, {mean+half:+.2f}]",
                ha="center", va="top", color=TEAL, fontsize=6.7)
        ax.set_title(f"BIAST − {title}", color=INK, pad=7)
        ax.set_xlabel("Accuracy difference (percentage points)")
        ax.grid(axis="x", color="#DCE1E5", lw=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(-1.85, len(order) - 0.35)
        ax.set_xticks([-5, -3, -1, 0, 1, 3, 5])
        ax.set_xlim(-5.5, 5.5)

    axes[0].set_yticks(list(y_positions) + [-1.0])
    axes[0].set_yticklabels([labels.get(x, x) for x in order] + ["Across datasets"])
    axes[0].tick_params(axis="y", length=0, pad=5)
    fig.suptitle("Matched ten-seed comparisons on eight tabular datasets", y=0.99,
                 fontsize=9.2, color=INK, weight="bold")
    fig.text(0.5, 0.012,
             "Runs pair methods on the same seed split; HAR uses one fixed split. Diamonds show equal-dataset means and t intervals (8 units).",
             ha="center", va="bottom", fontsize=6.8, color=MUTED)
    fig.subplots_adjust(bottom=0.16, top=0.88)
    save(fig, output / "paired_accuracy_differences")

    depth = pd.read_csv(depth_path)
    depth_col = "loo_selection_regret_pp_mean"
    depth_sd_col = "loo_selection_regret_pp_sd"
    if depth_col not in depth or depth_sd_col not in depth:
        raise ValueError(f"Expected {depth_col} and {depth_sd_col} in {depth_path}")
    dorder = [x for x in ["Advertisement", "HAR_official", "Isolet", "Sylva"] if x in set(depth.dataset)]
    fig, ax = plt.subplots(figsize=(4.6, 2.55))
    y = np.arange(len(dorder))[::-1]
    for pos, ds in zip(y, dorder):
        row = depth.loc[depth.dataset == ds].iloc[0]
        mean = float(row[depth_col])
        sd = float(row[depth_sd_col])
        ax.errorbar(mean, pos, xerr=sd, fmt="o", color=BLUE, ecolor=BLUE,
                    capsize=2.4, ms=4.2, lw=1.0, zorder=2)
        ax.text(mean + sd + 0.08, pos, f"{mean:.2f}", va="center", ha="left", fontsize=7, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([labels.get(ds, ds) for ds in dorder])
    ax.set_xlabel("Test-accuracy regret (percentage points)")
    ax.set_title("Training-LOO depth versus post-hoc test oracle", color=INK, pad=8)
    ax.axvline(0, color="#7F8991", lw=0.8)
    ax.grid(axis="x", color="#DCE1E5", lw=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(left=0)
    ax.text(0.99, -0.22, "Mean ± SD; 5 seeds per dataset. Oracle is diagnostic only.",
            ha="right", va="top", transform=ax.transAxes, color=MUTED, fontsize=6.6)
    save(fig, output / "depth_selection_regret")


def component_figure(path: Path, output: Path) -> None:
    """Plot precomputed component contrasts and their 95% intervals."""
    data = pd.read_csv(path)
    required = {"feature_mode", "comparison", "mean_difference", "ci95_low", "ci95_high"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing component columns: {sorted(missing)}")
    data = data.copy()
    data["label"] = data["feature_mode"].map({"full": "Full", "forward_only": "Forward-only"}).fillna(data["feature_mode"])
    data["comparison"] = data["comparison"].str.replace(" with ", "\nwith ", regex=False)
    data = data.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(data))
    means = data["mean_difference"].to_numpy() * 100
    lo = data["ci95_low"].to_numpy() * 100
    hi = data["ci95_high"].to_numpy() * 100
    colors = [TEAL if mode == "full" else BLUE for mode in data["feature_mode"]]
    fig, ax = plt.subplots(figsize=(7.15, max(3.0, 0.32 * len(data) + 0.75)))
    ax.axvline(0, color="#7F8991", lw=0.8, zorder=0)
    for yi, mean, low, high, color in zip(y, means, lo, hi, colors):
        ax.errorbar(mean, yi, xerr=[[mean - low], [high - mean]], fmt="o", color=color,
                    ecolor=color, capsize=2.2, ms=4.0, lw=1.0, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.label}: {r.comparison}" for r in data.itertuples()], fontsize=6.8)
    ax.set_xlabel("Mean accuracy difference (percentage points)")
    ax.set_title("Component contrasts with 95% intervals", color=INK, pad=8)
    ax.grid(axis="x", color="#DCE1E5", lw=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(0.99, -0.08, "Four dataset-level paired units per contrast.", ha="right", va="top",
            transform=ax.transAxes, color=MUTED, fontsize=6.6)
    save(fig, output / "component_factorial")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True,
                        help="Phase 3 cleaned result CSV")
    parser.add_argument("--depth", type=Path, required=True,
                        help="Per-seed depth selection result CSV")
    parser.add_argument("--components", type=Path,
                        help="Optional component-factorial summary CSV")
    parser.add_argument("--output", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    set_style()
    architecture_figure(args.output)
    comparison_figure(args.results, args.depth, args.output)
    if args.components:
        component_figure(args.components, args.output)
    print(f"Wrote publication figures to {args.output.resolve()}")


if __name__ == "__main__":
    main()

