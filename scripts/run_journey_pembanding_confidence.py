"""Retune the confidence-only threshold on a grid from 0.10 to 0.65.

Rows, the 85/15 split, and the seed match run_journey_pembanding.py.
hasil_pembanding.json and the other result files are not written.
"""

from __future__ import annotations

import json
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from run_journey_ensemble_experiment import (  # noqa: E402
    FEATURES,
    build_rows,
    item_counts,
    load_baskets,
    mine,
    score_at,
    split_train,
)
from run_journey_experiment import MAX_TRAIN_ROWS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OLD_JSON = OUT / "hasil_pembanding.json"
LOCKED_JSON = OUT / "hasil_uji_3model.json"
NEW_JSON = OUT / "hasil_pembanding_confidence.json"
NEW_CSV = OUT / "uji_bulanan_pembanding_confidence.csv"
PROTECTED = {
    "hasil_uji.json",
    "hasil_uji_3model.json",
    "uji_bulanan_3model.csv",
    "uji_bulanan.csv",
    "hasil_uji_ensemble.json",
    "uji_bulanan_ensemble.csv",
    "uji_bulanan_notebook.csv",
    "hasil_pembanding.json",
    "uji_bulanan_pembanding.csv",
}
THRESHOLDS = tuple(round(0.10 + step * 0.01, 2) for step in range(56))
CONF_INDEX = FEATURES.index("rule_confidence")


def half_up(value: float, places: int = 3) -> str:
    """Round a score half-up and return it as a fixed-decimal string.

    Args:
        value: Raw score.
        places: Digits after the decimal point.

    Returns:
        The displayed value.
    """
    quant = Decimal("1").scaleb(-places)
    return format(Decimal(format(float(value), "f")).quantize(quant, rounding=ROUND_HALF_UP), "f")


def tune_threshold(y: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Choose the confidence threshold that maximizes positive-class F1.

    Args:
        y: Validation labels.
        proba: Historical confidence used as the score.

    Returns:
        The chosen threshold and its validation F1. A tie goes to the threshold
        closer to 0.50. The grid runs from 0.10 to 0.65.
    """
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 0.5, 0.0
    best_t = 0.5
    best_f1 = -1.0
    for threshold in THRESHOLDS:
        score = f1_score(y, (proba >= threshold).astype(np.int8), pos_label=1, zero_division=0)
        closer = abs(threshold - 0.5) < abs(best_t - 0.5)
        if score > best_f1 + 1e-12 or (abs(score - best_f1) <= 1e-12 and closer):
            best_f1 = float(score)
            best_t = float(threshold)
    return best_t, best_f1


def refuse(path: Path) -> None:
    """Stop if a path would overwrite a locked result file.

    Args:
        path: File about to be written.
    """
    if path.name in PROTECTED:
        raise RuntimeError(f"Berkas terkunci tidak boleh ditulis: {path}")


def main() -> None:
    """Score historical confidence on the wider threshold grid and write the result."""
    if THRESHOLDS[0] != 0.10 or THRESHOLDS[-1] != 0.65 or len(THRESHOLDS) != 56:
        raise RuntimeError(f"Grid salah: {THRESHOLDS[0]} {THRESHOLDS[-1]} {len(THRESHOLDS)}")
    previous = json.loads(OLD_JSON.read_text(encoding="utf-8"))
    locked = json.loads(LOCKED_JSON.read_text(encoding="utf-8"))
    previous_month = {row["bulan"]: row for row in previous["bulanan"]}
    locked_month = {row["bulan"]: row for row in locked["bulanan"]}
    started = time.perf_counter()
    baskets = load_baskets()[0]
    months = [f"2023-{month:02d}" for month in range(1, 13)]
    monthly = []
    for month in months:
        history = [basket for basket in baskets if basket["bulan"] < month]
        test = [basket for basket in baskets if basket["bulan"] == month]
        print(f"--> {month}: riwayat {len(history):,}, uji {len(test):,}", flush=True)
        rules = mine(history)
        counts = item_counts(history)
        x_train, y_train = build_rows(history, rules, counts, len(history), set(), MAX_TRAIN_ROWS)
        x_test, y_test = build_rows(test, rules, counts, len(history), set(), None)
        saved_rows = next(item["baris_uji"] for item in locked_month[month]["model"] if item["model"] == "CatBoost")
        if len(y_test) != saved_rows:
            raise RuntimeError(f"Baris uji {month}: {len(y_test)} bukan {saved_rows}")
        _x_fit, x_val, _y_fit, y_val = split_train(x_train, y_train)
        threshold, f1_val = tune_threshold(y_val, x_val[:, CONF_INDEX])
        scored = score_at(y_test, x_test[:, CONF_INDEX], threshold)
        old_auc = previous_month[month]["confidence"]["auc"]
        if abs(scored["auc"] - old_auc) > 1e-6:
            raise RuntimeError(f"AUC {month} berubah: {scored['auc']} bukan {old_auc}")
        scored["f1_validasi"] = f1_val
        scored["ambang_di_lantai"] = abs(threshold - 0.10) < 1e-9
        monthly.append({"bulan": month, **scored})
        print(
            f"    ambang {threshold:.2f} lantai {scored['ambang_di_lantai']} "
            f"f1+ {scored['f1_positif']:.3f} auc {scored['auc']:.3f}",
            flush=True,
        )
    window = [row for row in monthly if "2023-04" <= row["bulan"] <= "2023-11"]
    means = {
        key: float(np.mean([row[key] for row in window]))
        for key in ("ambang", "akurasi", "precision_positif", "recall_positif", "f1_positif", "auc")
    }
    if half_up(means["auc"]) != "0.688":
        raise RuntimeError(f"AUC April-November tampil {half_up(means['auc'])}, bukan 0.688")
    payload = {
        "lengkap": True,
        "grid": "0.10 sampai 0.65, langkah 0.01, F1 kelas positif, seri dekat 0.50",
        "catatan": "Baris dan AUC sama dengan rule_confidence di hasil_pembanding.json. Hanya ambang yang diubah.",
        "ambang_mentok_0_10": [row["bulan"] for row in monthly if row["ambang_di_lantai"]],
        "rata_rata_april_november": {
            "mentah": means,
            "tampilan": {key: half_up(value) for key, value in means.items()},
        },
        "bulanan": monthly,
        "detik": round(time.perf_counter() - started, 1),
    }
    refuse(NEW_JSON)
    refuse(NEW_CSV)
    NEW_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(monthly).to_csv(NEW_CSV, index=False)
    print("April-November", payload["rata_rata_april_november"]["tampilan"], flush=True)
    print("Lantai 0.10:", ", ".join(payload["ambang_mentok_0_10"]) or "tidak ada", flush=True)
    print(f"Selesai dalam {payload['detik']} detik -> {NEW_JSON}", flush=True)


if __name__ == "__main__":
    main()
