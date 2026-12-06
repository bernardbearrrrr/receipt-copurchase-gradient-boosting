"""Run the comparison scores on the same protocol as the three-model fit.

Test months are 2023 on the working calendar. The fit uses the 200
highest-lift rules, seed 42, and a threshold grid from 0.30 to 0.65 on the
15 percent validation rows. hasil_uji.json and hasil_uji_3model.json are
not written.
"""

from __future__ import annotations

import json
import platform
import time
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd

from run_journey_ensemble_experiment import (  # noqa: E402
    FEATURES,
    build_rows,
    item_counts,
    load_baskets,
    make_cat,
    make_lgbm,
    make_xgb,
    mine,
    month_note,
    pick_slots,
    positive_weight,
    score_at,
    score_slots,
    split_train,
    tune_threshold,
)
from run_journey_experiment import MAX_TRAIN_ROWS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
LOCKED_JSON = OUT / "hasil_uji_3model.json"
NEW_JSON = OUT / "hasil_pembanding.json"
NEW_CSV = OUT / "uji_bulanan_pembanding.csv"
PROTECTED = {
    "hasil_uji.json",
    "hasil_uji_3model.json",
    "uji_bulanan_3model.csv",
    "uji_bulanan.csv",
    "hasil_uji_ensemble.json",
    "uji_bulanan_ensemble.csv",
    "uji_bulanan_notebook.csv",
}
DROP_NAMES = {
    "current_basket_size",
    "basket_total_value",
    "basket_avg_price",
    "unique_group_count",
    "conf_x_basket_size",
}
if FEATURES != [
    "current_basket_size",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "rule_confidence",
    "rule_lift",
    "antecedent_rate",
    "interest_lift",
    "basket_total_value",
    "basket_avg_price",
    "unique_group_count",
    "consequent_rate",
    "is_seasonal_rule",
    "conf_x_basket_size",
]:
    raise RuntimeError("Urutan fitur tidak sama dengan build_rows")
KEEP_INDEX = [index for index, name in enumerate(FEATURES) if name not in DROP_NAMES]
if len(KEEP_INDEX) != 9:
    raise RuntimeError("Percobaan tanpa nota selesai harus menyisakan 9 fitur")
CONF_INDEX = FEATURES.index("rule_confidence")
LIFT_INDEX = FEATURES.index("rule_lift")
MODELS = ("XGBoost", "LightGBM", "CatBoost")


def half_up(value: float, places: int = 3) -> str:
    """Round a score half-up and return it as a fixed-decimal string.

    Args:
        value: Raw score.
        places: Digits after the decimal point.

    Returns:
        The displayed value.
    """
    quant = Decimal("1").scaleb(-places)
    rendered = format(float(value), "f")
    return format(Decimal(rendered).quantize(quant, rounding=ROUND_HALF_UP), "f")


def mean_of(rows: list[dict], key: str) -> float | None:
    """Average one numeric field, skipping missing values.

    Args:
        rows: Score rows.
        key: Field name.

    Returns:
        The unweighted mean, or None when no value is present.
    """
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return None
    return float(np.mean(values))


def display_metrics(row: dict) -> dict:
    """Round the reported score fields half-up to three decimals.

    Args:
        row: One raw score record.

    Returns:
        The displayed fields.
    """
    shown = {}
    for key in ("ambang", "akurasi", "precision_positif", "recall_positif", "f1_positif", "auc"):
        if row.get(key) is not None:
            shown[key] = half_up(row[key])
    return shown


def refuse_protected(path: Path) -> None:
    """Stop if a path would overwrite a locked result file.

    Args:
        path: File about to be written.
    """
    if path.name in PROTECTED or path.resolve() == LOCKED_JSON.resolve():
        raise RuntimeError(f"Berkas terkunci tidak boleh ditulis: {path}")


def library_versions() -> dict:
    """Read the library versions used for this run.

    Returns:
        Python and library version strings.
    """
    import catboost
    import lightgbm
    import sklearn
    import xgboost

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "lightgbm": lightgbm.__version__,
        "catboost": catboost.__version__,
    }


def normalize_lift(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Scale lift to the unit interval with the training-row range.

    Args:
        source: Lift on the capped training rows. The test month is not included.
        target: Lift values to scale.

    Returns:
        Scaled values, and the minimum and maximum used.
    """
    low = float(np.min(source))
    high = float(np.max(source))
    if high <= low:
        return np.zeros(len(target), dtype=np.float64), low, high
    scaled = (target.astype(np.float64) - low) / (high - low)
    return scaled, low, high


def fit_reduced(x_fit: np.ndarray, y_fit: np.ndarray) -> dict:
    """Fit the three models after dropping the five receipt features.

    Args:
        x_fit: Rows used to fit the trees.
        y_fit: Labels for those rows.

    Returns:
        The three fitted models.
    """
    weight = positive_weight(y_fit)
    fitted = {
        "XGBoost": make_xgb(weight),
        "LightGBM": make_lgbm(weight),
        "CatBoost": make_cat(),
    }
    kept_fit = x_fit[:, KEEP_INDEX]
    for model in fitted.values():
        model.fit(kept_fit, y_fit)
    return fitted


def score_model(model, x_val: np.ndarray, y_val: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Tune one model on its validation rows and score the test rows.

    Args:
        model: A fitted classifier.
        x_val: Validation features.
        y_val: Validation labels.
        x_test: Test features.
        y_test: Test labels.

    Returns:
        Test scores at the chosen threshold, including validation F1.
    """
    threshold, f1_val = tune_threshold(y_val, model.predict_proba(x_val)[:, 1])
    scored = score_at(y_test, model.predict_proba(x_test)[:, 1], threshold)
    scored["f1_validasi"] = f1_val
    return scored


def alpha_harapan(slots: list[dict], baskets: list[dict]) -> dict:
    """Compute the chance rate of the display list on the test receipts.

    Args:
        slots: Display list for one test month.
        baskets: Test-month receipts.

    Returns:
        The chance rate and the counts behind it.
    """
    receipts = len(baskets)
    present: Counter[int] = Counter()
    trigger: Counter[tuple[int, int]] = Counter()
    for basket in baskets:
        items = basket["items"]
        present.update(items)
        for slot in slots:
            if slot["antecedent"] in items:
                trigger[(slot["antecedent"], slot["consequent"])] += 1
    numerator = 0.0
    denominator = 0
    for slot in slots:
        triggers = trigger[(slot["antecedent"], slot["consequent"])]
        partner_rate = present[slot["consequent"]] / receipts if receipts else 0.0
        numerator += triggers * partner_rate
        denominator += triggers
    return {
        "alpha_harapan": numerator / denominator if denominator else 0.0,
        "penyebut": int(denominator),
        "pembilang": float(numerator),
        "jumlah_slot": len(slots),
        "nota_uji": receipts,
    }


def flat_row(month: str, experiment: str, model: str, metrics: dict, note: str, alpha: dict | None = None) -> dict:
    """Build one CSV row for a comparison score.

    Args:
        month: Working-calendar month.
        experiment: Comparison name.
        model: Model or rule score name.
        metrics: Score fields.
        note: Month note.
        alpha: Display-agreement fields, when this row is the chance-rate check.

    Returns:
        One flat record.
    """
    return {
        "bulan": month,
        "percobaan": experiment,
        "model": model,
        "ambang": metrics.get("ambang", ""),
        "akurasi": metrics.get("akurasi", ""),
        "precision_positif": metrics.get("precision_positif", ""),
        "recall_positif": metrics.get("recall_positif", ""),
        "f1_positif": metrics.get("f1_positif", ""),
        "auc": metrics.get("auc", ""),
        "alpha": "" if alpha is None else alpha.get("kecocokan", ""),
        "alpha_harapan": "" if alpha is None else alpha.get("alpha_harapan", ""),
        "baris_uji": metrics.get("baris_uji", "" if alpha is None else alpha.get("nota_uji", "")),
        "catatan": note,
    }


def write_outputs(payload: dict, flat: list[dict]) -> None:
    """Write the comparison JSON and CSV unless the path is locked.

    Args:
        payload: Result document.
        flat: Monthly CSV rows.
    """
    refuse_protected(NEW_JSON)
    refuse_protected(NEW_CSV)
    NEW_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(flat).to_csv(NEW_CSV, index=False)


def main() -> None:
    """Run confidence, lift, the mining leak, and the nine-feature refit."""
    if not LOCKED_JSON.exists():
        raise RuntimeError("hasil_uji_3model.json tidak ditemukan")
    locked = json.loads(LOCKED_JSON.read_text(encoding="utf-8"))
    locked_mean = locked["rata_rata_april_november"]["CatBoost"]
    if half_up(locked_mean["f1_positif"]) != "0.447":
        raise RuntimeError("Pembulatan F1 terkunci tidak 0.447")
    if half_up(locked_mean["auc"]) != "0.737":
        raise RuntimeError("Pembulatan AUC terkunci tidak 0.737")
    if half_up(locked_mean["akurasi"]) != "0.741":
        raise RuntimeError("Pembulatan akurasi terkunci tidak 0.741")
    locked_rows = {row["bulan"]: row for row in locked["bulanan"]}
    started = time.perf_counter()
    baskets, names = load_baskets()
    by_month: dict[str, list[dict]] = defaultdict(list)
    for basket in baskets:
        by_month[basket["bulan"]].append(basket)
    months = [f"2023-{month:02d}" for month in range(1, 13)]
    monthly = []
    flat: list[dict] = []
    versions = library_versions()
    print("versi", versions, flush=True)

    for month in months:
        history = [basket for basket in baskets if basket["bulan"] < month]
        seasonal = [basket for basket in history if basket["bulan"].endswith(month[-3:])]
        test = by_month[month]
        print(f"--> {month}: riwayat {len(history):,}, uji {len(test):,}", flush=True)
        full_rules = mine(history)
        seasonal_rules = mine(seasonal)
        slots = pick_slots(full_rules, seasonal_rules, names)
        _scored, slot_summary = score_slots(slots, test)
        saved_agreement = locked_rows[month]["slot"]["kecocokan"]
        if abs(slot_summary["kecocokan"] - saved_agreement) > 1e-12:
            raise RuntimeError(f"Kecocokan {month} tidak sama dengan hasil terkunci")
        counts = item_counts(history)
        seasonal_keys = {(rule["antecedent"], rule["consequent"]) for rule in seasonal_rules}
        x_train, y_train = build_rows(history, full_rules, counts, len(history), seasonal_keys, MAX_TRAIN_ROWS)
        x_test, y_test = build_rows(test, full_rules, counts, len(history), seasonal_keys, None)
        saved_test_rows = next(item["baris_uji"] for item in locked_rows[month]["model"] if item["model"] == "CatBoost")
        if len(y_test) != saved_test_rows:
            raise RuntimeError(f"Baris uji {month}: {len(y_test)} bukan {saved_test_rows}")
        x_fit, x_val, y_fit, y_val = split_train(x_train, y_train)

        confidence_threshold, _ = tune_threshold(y_val, x_val[:, CONF_INDEX])
        confidence = score_at(y_test, x_test[:, CONF_INDEX], confidence_threshold)
        lift_val, lift_low, lift_high = normalize_lift(x_train[:, LIFT_INDEX], x_val[:, LIFT_INDEX])
        lift_test, _, _ = normalize_lift(x_train[:, LIFT_INDEX], x_test[:, LIFT_INDEX])
        lift_threshold, _ = tune_threshold(y_val, lift_val)
        lift = score_at(y_test, lift_test, lift_threshold)
        lift["lift_min_latih"] = lift_low
        lift["lift_max_latih"] = lift_high
        print(
            f"    aturan confidence f1+ {confidence['f1_positif']:.3f} auc {confidence['auc']:.3f}; "
            f"lift f1+ {lift['f1_positif']:.3f} auc {lift['auc']:.3f}",
            flush=True,
        )

        leaked_baskets = history + test
        leaked_seasonal = [basket for basket in leaked_baskets if basket["bulan"].endswith(month[-3:])]
        leaked_rules = mine(leaked_baskets)
        leaked_seasonal_rules = mine(leaked_seasonal)
        leaked_counts = item_counts(leaked_baskets)
        leaked_keys = {(rule["antecedent"], rule["consequent"]) for rule in leaked_seasonal_rules}
        leaked_train_x, leaked_train_y = build_rows(
            history, leaked_rules, leaked_counts, len(leaked_baskets), leaked_keys, MAX_TRAIN_ROWS
        )
        leaked_test_x, leaked_test_y = build_rows(
            test, leaked_rules, leaked_counts, len(leaked_baskets), leaked_keys, None
        )
        leaked_fit_x, leaked_val_x, leaked_fit_y, leaked_val_y = split_train(leaked_train_x, leaked_train_y)
        leaked_model = make_cat()
        leaked_model.fit(leaked_fit_x, leaked_fit_y)
        leaked = score_model(leaked_model, leaked_val_x, leaked_val_y, leaked_test_x, leaked_test_y)
        print(f"    bocor f1+ {leaked['f1_positif']:.3f} auc {leaked['auc']:.3f}", flush=True)

        reduced_models = fit_reduced(x_fit, y_fit)
        reduced = {}
        kept_val = x_val[:, KEEP_INDEX]
        kept_test = x_test[:, KEEP_INDEX]
        for name, model in reduced_models.items():
            reduced[name] = score_model(model, kept_val, y_val, kept_test, y_test)
            print(
                f"    tanpa nota {name}: f1+ {reduced[name]['f1_positif']:.3f} "
                f"auc {reduced[name]['auc']:.3f}",
                flush=True,
            )

        expected = alpha_harapan(slots, test)
        expected["kecocokan"] = slot_summary["kecocokan"]
        print(f"    alpha {expected['kecocokan']:.3f} harapan {expected['alpha_harapan']:.3f}", flush=True)

        note = month_note(month)
        monthly.append(
            {
                "bulan": month,
                "baris_uji": int(len(y_test)),
                "baris_uji_bocor": int(len(leaked_test_y)),
                "catatan": note,
                "confidence": confidence,
                "lift": lift,
                "bocor": leaked,
                "tanpa_nota": reduced,
                "alpha": expected,
            }
        )
        flat.append(flat_row(month, "aturan_saja", "rule_confidence", confidence, note))
        flat.append(flat_row(month, "aturan_saja", "rule_lift", lift, note))
        flat.append(flat_row(month, "bocor", "CatBoost", leaked, note))
        for name in MODELS:
            flat.append(flat_row(month, "tanpa_nota_selesai", name, reduced[name], note))
        flat.append(flat_row(month, "alpha_harapan", "slot", {}, note, expected))
        payload = assemble(monthly, flat, versions, locked_mean, started, complete=False)
        write_outputs(payload, flat)

    payload = assemble(monthly, flat, versions, locked_mean, started, complete=True)
    write_outputs(payload, flat)
    print_report(payload)
    print(f"Selesai dalam {round(time.perf_counter() - started, 1)} detik -> {NEW_JSON}", flush=True)


def stable(monthly: list[dict]) -> list[dict]:
    """Keep the April-November records.

    Args:
        monthly: Monthly records.

    Returns:
        Records from 2023-04 through 2023-11.
    """
    return [row for row in monthly if "2023-04" <= row["bulan"] <= "2023-11"]


def pack_mean(rows: list[dict], source: str) -> dict:
    """Store a raw April-November mean beside its displayed value.

    Args:
        rows: Monthly score rows.
        source: Short note on where the rows came from.

    Returns:
        Raw mean, displayed mean, and the source note.
    """
    raw = {
        "bulan": len(rows),
        "ambang": mean_of(rows, "ambang"),
        "akurasi": mean_of(rows, "akurasi"),
        "precision_positif": mean_of(rows, "precision_positif"),
        "recall_positif": mean_of(rows, "recall_positif"),
        "f1_positif": mean_of(rows, "f1_positif"),
        "auc": mean_of(rows, "auc"),
    }
    return {"mentah": raw, "tampilan": display_metrics(raw), "sumber": source}


def assemble(monthly: list[dict], flat: list[dict], versions: dict, locked_mean: dict, started: float, complete: bool) -> dict:
    """Build the comparison document from the monthly records.

    Args:
        monthly: One record per test month.
        flat: CSV rows.
        versions: Library versions.
        locked_mean: April-November CatBoost mean copied from the locked file.
        started: Timer start from perf_counter.
        complete: False while the loop is still running.

    Returns:
        The document written to hasil_pembanding.json.
    """
    window = stable(monthly)
    averages = {
        "CatBoost_terkunci": {
            "mentah": {
                "bulan": locked_mean.get("bulan", 8),
                "akurasi": locked_mean["akurasi"],
                "f1_positif": locked_mean["f1_positif"],
                "auc": locked_mean["auc"],
                "precision_positif": locked_mean["precision_positif"],
                "recall_positif": locked_mean["recall_positif"],
                "ambang": locked_mean["ambang"],
            },
            "tampilan": display_metrics(locked_mean),
            "sumber": "disalin dari hasil_uji_3model.json, tidak dilatih ulang",
        },
        "rule_confidence": pack_mean([row["confidence"] for row in window], "skor rule_confidence pada baris uji terkunci"),
        "rule_lift": pack_mean([row["lift"] for row in window], "rule_lift dinormalisasi 0-1 dari baris latih terkunci"),
        "CatBoost_bocor": pack_mean([row["bocor"] for row in window], "aturan dan rate dari riwayat ditambah bulan uji"),
    }
    for name in MODELS:
        averages[f"{name}_tanpa_nota"] = pack_mean(
            [row["tanpa_nota"][name] for row in window],
            "14 fitur dikurangi lima fitur nota selesai",
        )
    alpha_rows = [row["alpha"] for row in window]
    alpha_mean = {
        "kecocokan": mean_of(alpha_rows, "kecocokan"),
        "alpha_harapan": mean_of(alpha_rows, "alpha_harapan"),
    }
    averages["alpha"] = {
        "mentah": alpha_mean,
        "tampilan": {
            "kecocokan": half_up(alpha_mean["kecocokan"]) if alpha_mean["kecocokan"] is not None else None,
            "alpha_harapan": half_up(alpha_mean["alpha_harapan"]) if alpha_mean["alpha_harapan"] is not None else None,
        },
        "sumber": "rata-rata tidak berbobot dari alpha bulanan April-November",
    }
    return {
        "lengkap": complete,
        "versi": versions,
        "protokol": {
            "jendela": "12 bulan uji 2023 pada kalender susunan. Rata-rata April-November.",
            "baris": "200 aturan lift tertinggi. Baris hanya jika pemicu ada di nota. Puncak 100.000 baris latih, seed 42, lalu 85/15.",
            "ambang": "Grid 0,30 sampai 0,65, langkah 0,01, F1 kelas positif, seri dekat 0,50.",
            "aturan_saja": "Skor adalah rule_confidence, atau rule_lift yang dinormalisasi dengan minimum dan maksimum baris latih terkunci. Bulan uji tidak masuk normalisasi.",
            "bocor": "Aturan penuh, aturan bulan yang sama, dan rate ditambang pada riwayat ditambah bulan uji. Baris latih tetap nota sebelum bulan uji. Model CatBoost saja.",
            "tanpa_nota": "Fitur yang dibuang: current_basket_size, basket_total_value, basket_avg_price, unique_group_count, conf_x_basket_size.",
            "alpha": "p(B) adalah bagian nota uji yang berisi barang pasangan. alpha_harapan = jumlah n(A)*p(B) / jumlah n(A).",
            "fitur_tersisa": [FEATURES[index] for index in KEEP_INDEX],
        },
        "rata_rata_april_november": averages,
        "bulanan": monthly,
        "baris_csv": len(flat),
        "detik": round(time.perf_counter() - started, 1),
    }


def print_report(payload: dict) -> None:
    """Print the displayed April-November comparison means.

    Args:
        payload: The comparison document.
    """
    averages = payload["rata_rata_april_november"]
    print()
    print("April-November, half-up 3 desimal")
    print(f"{'pembanding':<24} {'F1+':>7} {'AUC':>7} {'akurasi':>8} {'P+':>7} {'R+':>7}")
    order = [
        "CatBoost_terkunci",
        "rule_confidence",
        "rule_lift",
        "CatBoost_bocor",
        "XGBoost_tanpa_nota",
        "LightGBM_tanpa_nota",
        "CatBoost_tanpa_nota",
    ]
    for name in order:
        shown = averages[name]["tampilan"]
        print(
            f"{name:<24} {shown.get('f1_positif', ''):>7} {shown.get('auc', ''):>7} "
            f"{shown.get('akurasi', ''):>8} {shown.get('precision_positif', ''):>7} {shown.get('recall_positif', ''):>7}"
        )
    alpha = averages["alpha"]["tampilan"]
    print(f"kecocokan {alpha['kecocokan']}  alpha_harapan {alpha['alpha_harapan']}")


if __name__ == "__main__":
    main()
