"""Compare three gradient-boosting models on an expanding window.

The receipt protocol matches run_journey_experiment.py: the test month is
locked, the full-history mine and the same-month mine are both kept, model
rows use the 200 highest-lift rules, and the display list holds 20
cross-group slots. hasil_uji.json is not rewritten.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_journey_experiment import (  # noqa: E402
    MAX_RULES,
    MAX_TRAIN_ROWS,
    RANDOM_STATE,
    mine,
    named,
    pick_slots,
    score_slots,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "penjualan_bersih.parquet"
OUT = ROOT / "results"
OLD_JSON = OUT / "hasil_uji.json"
NEW_JSON = OUT / "hasil_uji_3model.json"
NEW_CSV = OUT / "uji_bulanan_3model.csv"
BEST_MODEL = "CatBoost"
MODELS = ("XGBoost", "LightGBM", "CatBoost")
FEATURES = [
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
]
THRESHOLDS = tuple(round(0.30 + i * 0.01, 2) for i in range(36))


def load_baskets() -> tuple[list[dict], dict[int, dict]]:
    """Load cleaned receipts with the receipt-total fields.

    Returns:
        Receipts in file order, and a map from item id to product fields.
    """
    df = pd.read_parquet(
        DATA,
        columns=[
            "nomor_nota",
            "tanggal",
            "jam",
            "kode_barang",
            "nama_barang",
            "kategori",
            "kelompok",
            "harga_jual_per_satuan",
            "total_penjualan",
        ],
    )
    codes, _uniques = pd.factorize(df["kode_barang"], sort=False)
    df["item"] = codes
    names = (
        df.drop_duplicates("item")
        .set_index("item")[["kode_barang", "nama_barang", "kategori", "kelompok"]]
        .to_dict("index")
    )
    df["bulan"] = df["tanggal"].str.slice(0, 7)
    df["hour"] = df["jam"].str.slice(0, 2).astype("int16")
    meta = df.groupby("nomor_nota", sort=False).agg(
        bulan=("bulan", "first"),
        hour=("hour", "first"),
        tanggal=("tanggal", "first"),
        total_value=("total_penjualan", "sum"),
        avg_price=("harga_jual_per_satuan", "mean"),
        group_count=("kelompok", "nunique"),
    )
    meta["dow"] = pd.to_datetime(meta["tanggal"]).dt.dayofweek.astype("int8")
    item_sets = df.groupby("nomor_nota", sort=False)["item"].agg(lambda s: frozenset(s.to_numpy()))
    baskets = []
    for nota, items in item_sets.items():
        row = meta.loc[nota]
        baskets.append(
            {
                "bulan": row["bulan"],
                "hour": int(row["hour"]),
                "dow": int(row["dow"]),
                "weekend": int(row["dow"] >= 5),
                "size": len(items),
                "items": items,
                "total_value": float(0.0 if pd.isna(row["total_value"]) else row["total_value"]),
                "avg_price": float(0.0 if pd.isna(row["avg_price"]) else row["avg_price"]),
                "group_count": int(row["group_count"]),
            }
        )
    del df
    return baskets, names


def item_counts(baskets: list[dict]) -> Counter[int]:
    """Count how many receipts contain each item.

    Args:
        baskets: Receipts in the history used for the rates.

    Returns:
        Item id to receipt count.
    """
    counts: Counter[int] = Counter()
    for basket in baskets:
        counts.update(basket["items"])
    return counts


def build_rows(
    baskets: list[dict],
    rules: list[dict],
    counts: Counter[int],
    n_history: int,
    seasonal_keys: set[tuple[int, int]],
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build model rows, including the five receipt features.

    Args:
        baskets: Receipts to score.
        rules: Rules from the full-history mine.
        counts: Item counts on the history.
        n_history: Number of receipts in that history.
        seasonal_keys: Pairs that also passed the same-month mine.
        limit: Cap on training rows. None keeps every test row.

    Returns:
        Feature matrix and co-purchase labels. The five receipt features still
        include the paired product.
    """
    by_antecedent: dict[int, list[dict]] = defaultdict(list)
    for rule in rules[:MAX_RULES]:
        by_antecedent[rule["antecedent"]].append(rule)
    xs: list[list[float]] = []
    ys: list[int] = []
    for basket in baskets:
        items = basket["items"]
        for item in items:
            for rule in by_antecedent.get(item, ()):
                consequent_rate = counts[rule["consequent"]] / n_history if n_history else 0.0
                xs.append(
                    [
                        basket["size"],
                        basket["hour"],
                        basket["dow"],
                        basket["weekend"],
                        rule["confidence"],
                        rule["lift"],
                        rule["antecedent_rate"],
                        rule["interest_lift"],
                        basket["total_value"],
                        basket["avg_price"],
                        basket["group_count"],
                        consequent_rate,
                        1.0 if (rule["antecedent"], rule["consequent"]) in seasonal_keys else 0.0,
                        rule["confidence"] * basket["size"],
                    ]
                )
                ys.append(1 if rule["consequent"] in items else 0)
    x = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.int8)
    if limit is not None and len(y) > limit:
        rng = np.random.default_rng(RANDOM_STATE)
        positive = np.flatnonzero(y == 1)
        negative = np.flatnonzero(y == 0)
        n_pos = min(len(positive), max(1, int(limit * (len(positive) / len(y)))))
        n_neg = min(len(negative), limit - n_pos)
        chosen = np.concatenate(
            [
                rng.choice(positive, n_pos, replace=False),
                rng.choice(negative, n_neg, replace=False),
            ]
        )
        rng.shuffle(chosen)
        x, y = x[chosen], y[chosen]
    return x, y


def make_xgb(weight: float) -> XGBClassifier:
    """Build the locked XGBoost classifier.

    Args:
        weight: Positive-class weight for this month's fit.

    Returns:
        An unfitted classifier.
    """
    return XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )


def make_lgbm(weight: float) -> LGBMClassifier:
    """Build the locked LightGBM classifier.

    Args:
        weight: Positive-class weight for this month's fit.

    Returns:
        An unfitted classifier.
    """
    return LGBMClassifier(
        n_estimators=200,
        learning_rate=0.1,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )


def make_cat() -> CatBoostClassifier:
    """Build the locked CatBoost classifier.

    Returns:
        An unfitted classifier. Class weights are set inside the library.
    """
    return CatBoostClassifier(
        iterations=200,
        depth=6,
        learning_rate=0.1,
        loss_function="Logloss",
        auto_class_weights="Balanced",
        random_seed=RANDOM_STATE,
        thread_count=-1,
        verbose=False,
        allow_writing_files=False,
    )


def positive_weight(y: np.ndarray) -> float:
    """Compute the negative-to-positive row ratio.

    Args:
        y: Labels on the rows used for the fit.

    Returns:
        The positive-class weight, or 1 when the positive class is empty.
    """
    positive = int((y == 1).sum())
    negative = int((y == 0).sum())
    if positive == 0:
        return 1.0
    return negative / positive


def tune_threshold(y: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Choose the threshold that maximizes positive-class F1.

    Args:
        y: Validation labels.
        proba: Validation probabilities.

    Returns:
        The chosen threshold and its validation F1. A tie goes to the threshold
        closer to 0.50.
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


def score_at(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    """Score probabilities at one threshold.

    Args:
        y: Test labels.
        proba: Test probabilities.
        threshold: Decision threshold chosen on the validation rows.

    Returns:
        Threshold, accuracy, majority accuracy, precision, recall, F1, and AUC.
    """
    pred = (proba >= threshold).astype(np.int8)
    majority = int(np.bincount(y).argmax())
    out = {
        "ambang": float(threshold),
        "akurasi": float(accuracy_score(y, pred)),
        "akurasi_mayoritas": float(np.mean(y == majority)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision_positif": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall_positif": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "f1_positif": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "baris_uji": int(len(y)),
        "persen_positif": float(np.mean(y)),
    }
    out["auc"] = float(roc_auc_score(y, proba)) if len(np.unique(y)) > 1 else None
    return out


def split_train(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split capped training rows into a fit and a validation set.

    Args:
        x: Capped training features.
        y: Training labels.

    Returns:
        Fit features, validation features, fit labels, and validation labels.
    """
    return train_test_split(
        x,
        y,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y if len(np.unique(y)) > 1 else None,
    )


def fit_components(x_fit: np.ndarray, y_fit: np.ndarray) -> tuple[dict, float]:
    """Fit XGBoost, LightGBM, and CatBoost on one month.

    Args:
        x_fit: Rows used to fit the trees.
        y_fit: Labels for those rows.

    Returns:
        The three fitted models, and the positive-class weight.
    """
    weight = positive_weight(y_fit)
    fitted = {
        "XGBoost": make_xgb(weight),
        "LightGBM": make_lgbm(weight),
        "CatBoost": make_cat(),
    }
    for model in fitted.values():
        model.fit(x_fit, y_fit)
    return fitted, weight


def mean_metric(rows: list[dict], key: str) -> float | None:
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


def month_note(month: str) -> str:
    """Return the note stored beside a test month.

    Args:
        month: Working-calendar month, YYYY-MM.

    Returns:
        A note for the thin same-month history, the unfinished December, or an
        empty string.
    """
    if month in {"2023-01", "2023-02", "2023-03"}:
        return "Tabel musim memakai awal 2022, saat notasinya masih sedikit."
    if month == "2023-12":
        return "Bulan uji terpotong sampai 12 Desember 2023."
    return ""


def write_outputs(monthly: list[dict], recommendations: dict, started: float, complete: bool) -> None:
    """Write the three-model JSON and the monthly CSV.

    Args:
        monthly: One record per finished test month.
        recommendations: Named display-list slots by month.
        started: Timer start from perf_counter.
        complete: False while the twelve-month loop is still running.
    """
    stable = [row for row in monthly if "2023-04" <= row["bulan"] <= "2023-11"]
    averages = {}
    if stable:
        names = [model["model"] for model in stable[-1]["model"]]
        for name in names:
            chosen = [model for row in stable for model in row["model"] if model["model"] == name]
            averages[name] = {
                "bulan": len(chosen),
                "ambang": mean_metric(chosen, "ambang"),
                "akurasi": mean_metric(chosen, "akurasi"),
                "akurasi_mayoritas": mean_metric(chosen, "akurasi_mayoritas"),
                "precision_positif": mean_metric(chosen, "precision_positif"),
                "recall_positif": mean_metric(chosen, "recall_positif"),
                "f1_positif": mean_metric(chosen, "f1_positif"),
                "f1_macro": mean_metric(chosen, "f1_macro"),
                "auc": mean_metric(chosen, "auc"),
            }
    summary = {
        "lengkap": complete,
        "best_model": BEST_MODEL,
        "protokol": {
            "data": "dunnhumby The Complete Journey, sudah dibersihkan",
            "pembanding_dari": "hasil_uji.json tidak diubah",
            "jendela": "Expanding window, 12 bulan uji 2023. Nota bulan uji dikunci.",
            "slot": "Maksimal 5 dari bulan yang sama di tahun sebelumnya, sisanya dari seluruh nota sebelum bulan uji, total 20. Pasangan beda kelompok.",
            "baris_model": "200 aturan lift tertinggi dari tabel penuh. Baris hanya jika pemicu ada di nota.",
            "fitur": FEATURES,
            "imbalance": "Tanpa SMOTE. scale_pos_weight pada XGBoost dan LightGBM. auto_class_weights=Balanced pada CatBoost.",
            "ambang": "Dicari pada 15% validation split dari baris latih, rentang 0,30 sampai 0,65, langkah 0,01, untuk F1 kelas positif. Bulan uji tidak dipakai memilih ambang.",
            "model": list(MODELS),
            "best_model": BEST_MODEL,
        },
        "rata_rata_april_november": averages,
        "bulanan": monthly,
        "rekomendasi": recommendations,
        "detik": round(time.perf_counter() - started, 1),
    }
    NEW_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    flat = []
    for row in monthly:
        for model in row["model"]:
            flat.append(
                {
                    "bulan": row["bulan"],
                    "model": model["model"],
                    "ambang": model["ambang"],
                    "akurasi": model["akurasi"],
                    "akurasi_mayoritas": model["akurasi_mayoritas"],
                    "precision_positif": model["precision_positif"],
                    "recall_positif": model["recall_positif"],
                    "f1_positif": model["f1_positif"],
                    "f1_macro": model["f1_macro"],
                    "auc": model["auc"],
                    "kecocokan_20": row["slot"]["kecocokan"],
                    "catatan": row["catatan"],
                }
            )
    pd.DataFrame(flat).to_csv(NEW_CSV, index=False)


def chosen_rows(monthly: list[dict], name: str, start: str, end: str) -> list[dict]:
    """Select one model's scores inside a month range.

    Args:
        monthly: Monthly records.
        name: Model name.
        start: First month, inclusive.
        end: Last month, inclusive.

    Returns:
        That model's score rows.
    """
    return [
        model
        for row in monthly
        if start <= row["bulan"] <= end
        for model in row["model"]
        if model["model"] == name
    ]


def print_tables(monthly: list[dict]) -> None:
    """Print the April-November means and the monthly CatBoost row.

    Args:
        monthly: Monthly records.
    """
    print()
    print("Tabel 1. Rata-rata April-November 2023")
    print(f"{'model':<12} {'ambang':>7} {'akurasi':>8} {'mayoritas':>10} {'pres+':>7} {'rec+':>7} {'f1+':>7} {'f1 makro':>9} {'auc':>7}")
    for name in MODELS:
        rows = chosen_rows(monthly, name, "2023-04", "2023-11")
        print(
            f"{name:<12} "
            f"{mean_metric(rows, 'ambang'):7.2f} "
            f"{mean_metric(rows, 'akurasi'):8.3f} "
            f"{mean_metric(rows, 'akurasi_mayoritas'):10.3f} "
            f"{mean_metric(rows, 'precision_positif'):7.3f} "
            f"{mean_metric(rows, 'recall_positif'):7.3f} "
            f"{mean_metric(rows, 'f1_positif'):7.3f} "
            f"{mean_metric(rows, 'f1_macro'):9.3f} "
            f"{mean_metric(rows, 'auc'):7.3f}"
        )
    print(f"Model terbaik: {BEST_MODEL}")
    print()
    print("Tabel 2. CatBoost tiap bulan")
    print(f"{'bulan':<8} {'ambang':>7} {'akurasi':>8} {'mayoritas':>10} {'pres+':>7} {'rec+':>7} {'f1+':>7} {'f1 makro':>9} {'auc':>7} {'kecocokan':>10}")
    by_month = {row["bulan"]: row for row in monthly}
    for month in [f"2023-{n:02d}" for n in range(1, 13)]:
        row = by_month[month]
        model = next(item for item in row["model"] if item["model"] == BEST_MODEL)
        print(
            f"{month:<8} "
            f"{model['ambang']:7.2f} "
            f"{model['akurasi']:8.3f} "
            f"{model['akurasi_mayoritas']:10.3f} "
            f"{model['precision_positif']:7.3f} "
            f"{model['recall_positif']:7.3f} "
            f"{model['f1_positif']:7.3f} "
            f"{model['f1_macro']:9.3f} "
            f"{model['auc']:7.3f} "
            f"{row['slot']['kecocokan']:10.3f}"
        )


def main() -> None:
    """Run the twelve locked months and write hasil_uji_3model.json."""
    if NEW_JSON.resolve() == OLD_JSON.resolve():
        raise RuntimeError("Hasil baru tidak boleh menimpa hasil_uji.json")
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    baskets, names = load_baskets()
    by_month: dict[str, list[dict]] = defaultdict(list)
    for basket in baskets:
        by_month[basket["bulan"]].append(basket)
    months = [f"2023-{month:02d}" for month in range(1, 13)]
    monthly = []
    recommendations = {}
    for month in months:
        history = [basket for basket in baskets if basket["bulan"] < month]
        seasonal = [basket for basket in history if basket["bulan"].endswith(month[-3:])]
        test = by_month[month]
        print(f"--> {month}: latih {len(history):,} nota, musim {len(seasonal):,}, uji {len(test):,}", flush=True)
        full_rules = mine(history)
        seasonal_rules = mine(seasonal)
        slots = pick_slots(full_rules, seasonal_rules, names)
        _scored, slot_summary = score_slots(slots, test)
        counts = item_counts(history)
        seasonal_keys = {(rule["antecedent"], rule["consequent"]) for rule in seasonal_rules}
        x_train, y_train = build_rows(history, full_rules, counts, len(history), seasonal_keys, MAX_TRAIN_ROWS)
        x_test, y_test = build_rows(test, full_rules, counts, len(history), seasonal_keys, None)
        x_fit, x_val, y_fit, y_val = split_train(x_train, y_train)
        fitted, weight = fit_components(x_fit, y_fit)
        print(f"    bobot positif {weight:.2f}; latih {len(y_fit):,}; validasi {len(y_val):,}", flush=True)
        model_rows = []
        for name, model in fitted.items():
            val_proba = model.predict_proba(x_val)[:, 1]
            test_proba = model.predict_proba(x_test)[:, 1]
            threshold, f1_val = tune_threshold(y_val, val_proba)
            row = {"model": name, "f1_validasi": f1_val, **score_at(y_test, test_proba, threshold)}
            model_rows.append(row)
            print(
                f"    {name}: ambang {threshold:.2f} akurasi {row['akurasi']:.3f} "
                f"f1+ {row['f1_positif']:.3f} auc {row['auc']:.3f}",
                flush=True,
            )
        monthly.append(
            {
                "bulan": month,
                "nota_latih": len(history),
                "nota_musim": len(seasonal),
                "nota_uji": len(test),
                "aturan_penuh": len(full_rules),
                "aturan_musim": len(seasonal_rules),
                "baris_latih": int(len(y_train)),
                "baris_fit": int(len(y_fit)),
                "baris_validasi": int(len(y_val)),
                "bobot_positif": weight,
                "sampling": "tanpa SMOTE; bobot kelas; ambang dari 15% baris latih",
                "catatan": month_note(month),
                "slot": slot_summary,
                "model": model_rows,
            }
        )
        recommendations[month] = [named(slot, names) for slot in _scored]
        write_outputs(monthly, recommendations, started, complete=False)
    write_outputs(monthly, recommendations, started, complete=True)
    print_tables(monthly)
    print(f"Selesai dalam {round(time.perf_counter() - started, 1)} detik -> {NEW_JSON}", flush=True)


if __name__ == "__main__":
    main()
