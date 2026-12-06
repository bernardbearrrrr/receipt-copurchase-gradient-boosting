"""Draw Figure 1 from the saved clean-feature monthly scores.

The paired product is excluded from the five receipt features.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "uji_bulanan_fitur_bersih.csv"
OUT = ROOT / "results" / "fig1_monthly_metrics.png"


def main() -> None:
    """Draw Figure 1 from the clean monthly scores and write the PNG."""
    with CSV.open(newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["percobaan"] == "bersih" and row["model"] in {"XGBoost", "LightGBM", "CatBoost"}
        ]

    def series(model: str, column: str) -> list[float]:
        """Collect one model's monthly values for a score column.

        Args:
            model: XGBoost, LightGBM, or CatBoost.
            column: Score column in the monthly CSV.

        Returns:
            The twelve monthly values in calendar order.
        """
        return [float(row[column]) for row in rows if row["model"] == model]

    assert abs(series("CatBoost", "akurasi")[0] - 0.7011141328186683) < 1e-12
    assert abs(series("CatBoost", "akurasi")[10] - 0.7305560522081173) < 1e-12
    assert abs(series("CatBoost", "f1_positif")[11] - 0.469413872536473) < 1e-12

    labels = [row["bulan"][-2:] for row in rows if row["model"] == "CatBoost"]
    x = list(range(len(labels)))
    styles = (
        ("XGBoost", "#2e7d32", "o", "-"),
        ("LightGBM", "#1565c0", "s", "-."),
        ("CatBoost", "#6a1b9a", "D", "-"),
    )
    panels = (
        ("akurasi", "Accuracy", 0.66, 0.85),
        ("f1_positif", "Positive-class F1", 0.40, 0.52),
        ("auc", "AUC", 0.68, 0.78),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 4.55))
    for ax, (column, title, low, high) in zip(axes, panels):
        ax.axvspan(3 - 0.45, 10 + 0.45, color="#d8eee4", alpha=0.85, zorder=0)
        for name, color, marker, linestyle in styles:
            ax.plot(
                x,
                series(name, column),
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.6,
                markersize=4.5,
                label=name,
                zorder=2,
            )
        if column == "akurasi":
            ax.plot(
                x,
                series("CatBoost", "akurasi_mayoritas"),
                color="#757575",
                linestyle=":",
                linewidth=1.6,
                label="Majority",
                zorder=1,
            )
        ax.set_title(title)
        ax.set_xticks(x, labels)
        ax.set_xlabel("Month (working 2023 calendar)")
        ax.set_ylim(low, high)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160)
    plt.close(fig)
    print("Wrote results/fig1_monthly_metrics.png")


if __name__ == "__main__":
    main()
