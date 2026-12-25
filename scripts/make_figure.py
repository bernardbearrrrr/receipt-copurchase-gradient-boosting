"""Draw the two figures of the manuscript.

Figure 1 is a diagram of the temporal validation. Figure 2 reads the stored
monthly scores in results/revision/. No model is trained.
Both figures are drawn at their final size (6.0 inches wide, 600 dpi), so every
label stays at 8 pt or larger in the manuscript.
"""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parents[1] / "results"
SCORES = OUT / "revision"
MONTHS = [f"2023-{m:02d}" for m in range(1, 13)]
START = date(2022, 1, 1)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
})


def day(year: int, month: int) -> int:
    """Return the number of days from day 1 to the first day of a month."""
    return (date(year + month // 13, (month - 1) % 12 + 1, 1) - START).days


def temporal_validation() -> None:
    """Draw Figure 1: what each locked test month is allowed to see."""
    full, same, test = "#cfe0f1", "#2f6fab", "#e07b1a"
    fig, ax = plt.subplots(figsize=(6.0, 2.05))
    for row, (month, name) in enumerate([(4, "April"), (5, "May"), (11, "November")]):
        y = 2 - row
        ax.barh(y, day(2023, month), left=0, height=0.52, color=full, edgecolor="#5b7fa3", linewidth=0.6)
        ax.barh(y, day(2022, month + 1) - day(2022, month), left=day(2022, month), height=0.52, color=same)
        ax.barh(y, day(2023, month + 1) - day(2023, month), left=day(2023, month), height=0.52, color=test)
    ax.set_yticks([2, 1, 0], ["Test month:\nApril 2023", "Test month:\nMay 2023", "Test month:\nNovember 2023"])
    ax.set_ylim(-0.5, 2.5)
    ax.set_xlim(0, 730)
    ticks = [(2022, 1), (2022, 4), (2022, 7), (2022, 10), (2023, 1), (2023, 4), (2023, 7), (2023, 10)]
    names = ["Jan", "Apr", "Jul", "Oct"]
    ax.set_xticks([day(*t) for t in ticks], [f"{names[(m - 1) // 3]}\n{y}" for y, m in ticks])
    ax.tick_params(length=2.5, width=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.legend(
        handles=[
            Patch(facecolor=full, edgecolor="#5b7fa3", linewidth=0.6, label="Full history"),
            Patch(facecolor=same, label="Same-month history"),
            Patch(facecolor=test, label="Locked test month, scored once"),
        ],
        loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01), columnspacing=1.6, handlelength=1.6,
    )
    fig.text(0.5, 0.015, "Mining, the 200 rules, the model fit, and the threshold use only the history.", ha="center", va="bottom", fontsize=8)
    fig.subplots_adjust(left=0.16, right=0.995, top=0.885, bottom=0.27)
    fig.savefig(OUT / "fig1_temporal_validation.png", dpi=600, facecolor="white")
    plt.close(fig)


def monthly_scores() -> None:
    """Draw Figure 2: monthly AUC, PR-AUC, and F1+ of the four scores."""
    rows = []
    for month in MONTHS:
        with (SCORES / f"skor_{month}.csv").open(newline="") as handle:
            rows += [r for r in csv.DictReader(handle) if r["percobaan"] == "utama"]
    lines = [
        ("XGBoost", "XGBoost", "#2e7d32", "o", "-"),
        ("LightGBM", "LightGBM", "#1565c0", "s", "-."),
        ("CatBoost", "CatBoost", "#b3261e", "D", "-"),
        ("confidence", "Confidence only", "#555555", "^", "--"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.0, 2.25))
    for ax, (column, title) in zip(axes, [("auc", "AUC"), ("pr_auc", "PR-AUC"), ("f1_positif", "F1+")]):
        ax.axvspan(3.5, 11.5, color="#ececec", zorder=0)
        for key, label, color, marker, style in lines:
            values = [float(r[column]) for r in rows if r["model"] == key]
            assert len(values) == 12
            ax.plot(range(1, 13), values, color=color, marker=marker, linestyle=style, linewidth=1.0, markersize=2.9, label=label)
        ax.set_title(title, pad=4)
        ax.set_xticks([1, 3, 5, 7, 9, 11])
        ax.set_xlim(0.4, 12.6)
        ax.set_xlabel("Month of 2023", labelpad=2)
        ax.tick_params(length=2.5, width=0.6, pad=2)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.03 if column == "pr_auc" else 0.02))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        ax.grid(axis="y", color="#d5d5d5", linewidth=0.4)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.015), columnspacing=1.6, handlelength=2.6)
    fig.subplots_adjust(left=0.062, right=0.995, top=0.90, bottom=0.265, wspace=0.27)
    fig.savefig(OUT / "fig2_monthly_scores.png", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    temporal_validation()
    monthly_scores()
