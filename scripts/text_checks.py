"""Recompute the manuscript numbers that are stated in the text but not in a table.

These are the June rule counts (Section 2.2), the June receipt example (Section
2.2), and the correlation and purchase-size numbers (Section 3.3). Rules are
mined again on earlier receipts. No model is trained.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_journey_ensemble_experiment import item_counts, load_baskets  # noqa: E402
from run_journey_experiment import MAX_RULES, mine  # noqa: E402
from run_journey_fitur_bersih import CONF_I, CXS_I, GROUP_I, PRICE_I, SIZE_I, STABLE, VALUE_I, attach_lines, clean_rows  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "revision" / "text_checks.json"
EXAMPLE_MONTH = "2023-06"
EXAMPLE_SIZE, EXAMPLE_VALUE = 6, 20.95
EXAMPLE_CONFIDENCE = (0.105, 0.303)
FIELDS = {
    "basket_size": SIZE_I,
    "basket_value": VALUE_I,
    "mean_unit_price": PRICE_I,
    "group_count": GROUP_I,
    "confidence_x_size": CXS_I,
}


def june_example(test: list[dict], rules: list[dict], counts, n_history: int, names: dict) -> list[dict]:
    """Return the two example rows of Section 2.2 before and after the paired product is removed."""
    chosen = [b for b in test if b["size"] == EXAMPLE_SIZE and abs(b["total_value"] - EXAMPLE_VALUE) < 0.005]
    found = []
    for basket in chosen:
        clean, full, y = clean_rows([basket], rules, counts, n_history, set(), None, names)
        rows = [np.flatnonzero(np.abs(clean[:, CONF_I] - c) < 0.0005) for c in EXAMPLE_CONFIDENCE]
        if all(len(r) == 1 for r in rows):
            found.append([
                {
                    "rule_confidence": round(float(clean[k, CONF_I]), 3),
                    "label": int(y[k]),
                    "full_receipt": {name: round(float(full[k, i]), 3) for name, i in FIELDS.items()},
                    "paired_product_excluded": {name: round(float(clean[k, i]), 3) for name, i in FIELDS.items()},
                }
                for k in (r[0] for r in rows)
            ])
    if len(found) != 1:
        raise RuntimeError(f"{len(found)} receipts match the example, expected 1")
    return found[0]


def main() -> None:
    """Recompute the numbers, print them, and write results/revision/text_checks.json."""
    baskets, names = load_baskets()
    attach_lines(baskets, names)
    result: dict = {}
    correlations, features, labels = [], [], []
    for month in STABLE:
        history = [b for b in baskets if b["bulan"] < month]
        test = [b for b in baskets if b["bulan"] == month]
        rules, counts = mine(history), item_counts(history)
        x, _, y = clean_rows(test, rules, counts, len(history), set(), None, names)
        part = pd.DataFrame(x[:, [SIZE_I, VALUE_I, GROUP_I]], columns=["size", "value", "group_count"])
        correlations.append(part.corr("spearman"))
        features.append(part["size"])
        labels.append(pd.Series(y))
        if month == EXAMPLE_MONTH:
            top = rules[:MAX_RULES]
            result["june_rules"] = {
                "rules": len(top),
                "different_triggers": len({r["antecedent"] for r in top}),
                "same_commodity_group": sum(names[r["antecedent"]]["kelompok"] == names[r["consequent"]]["kelompok"] for r in top),
            }
            result["june_receipt_example"] = june_example(test, rules, counts, len(history), names)
    mean = sum(correlations) / len(correlations)
    result["spearman_april_november_mean"] = {
        f"{a}_vs_{b}": round(float(mean.loc[a, b]), 3)
        for a, b in (("size", "value"), ("size", "group_count"), ("value", "group_count"))
    }
    size, label = pd.concat(features, ignore_index=True), pd.concat(labels, ignore_index=True)
    fifth = pd.qcut(size, 5, labels=False, duplicates="drop")
    result["co_purchase_rate_by_size_fifth"] = [round(float(v), 3) for v in label.groupby(fifth).mean()]
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
