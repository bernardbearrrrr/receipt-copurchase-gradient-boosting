"""Print the rank correlations and monthly win counts stored in results/.

No model is trained. Scores are read from the saved CSV files.
"""

from __future__ import annotations

import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "results" / "uji_bulanan_fitur_bersih.csv"
STABLE = [f"2023-{month:02d}" for month in range(4, 12)]


def half_up(value: float, places: str = "0.01") -> Decimal:
    """Round a score half-up for display.

    Args:
        value: Raw score.
        places: Decimal pattern, such as "0.01".

    Returns:
        The rounded value.
    """
    return Decimal(format(float(value), ".10f")).quantize(Decimal(places), rounding=ROUND_HALF_UP)


def main() -> None:
    """Print the Spearman correlations and the monthly win counts. No model is trained."""
    with CLEAN.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    clean = [row for row in rows if row["percobaan"] == "bersih"]
    months = [f"2023-{month:02d}" for month in range(1, 13)]
    cat = {row["bulan"]: row for row in clean if row["model"] == "CatBoost"}
    order = list(range(1, 13))
    auc = [float(cat[month]["auc"]) for month in months]
    f1 = [float(cat[month]["f1_positif"]) for month in months]
    auc_rho = float(spearmanr(order, auc).statistic)
    f1_rho = float(spearmanr(order, f1).statistic)
    print(f"Spearman, month order vs CatBoost AUC, 12 months: {half_up(auc_rho)}")
    print(f"Spearman, month order vs CatBoost positive-class F1, 12 months: {half_up(f1_rho)}")
    if half_up(auc_rho) != Decimal("0.67") or half_up(f1_rho) != Decimal("-0.19"):
        raise SystemExit("Spearman display does not match 0.67 and -0.19")

    conf = {
        row["bulan"]: float(row["auc"])
        for row in rows
        if row["percobaan"] == "confidence" and row["model"] == "rule_confidence"
    }
    auc_wins = sum(float(cat[month]["auc"]) > conf[month] for month in STABLE)
    print(f"April-November months with clean CatBoost AUC above confidence AUC: {auc_wins} of 8")

    by_month: dict[str, dict[str, float]] = {}
    for row in clean:
        by_month.setdefault(row["bulan"], {})[row["model"]] = float(row["f1_positif"])
    both = []
    for month in months:
        scores = by_month[month]
        both.append(scores["CatBoost"] > scores["XGBoost"] and scores["CatBoost"] > scores["LightGBM"])
    print(f"April-November months with clean CatBoost F1 above both XGBoost and LightGBM: {sum(both[3:11])} of 8")
    print(f"All twelve months with clean CatBoost F1 above both XGBoost and LightGBM: {sum(both)} of 12")


if __name__ == "__main__":
    main()
