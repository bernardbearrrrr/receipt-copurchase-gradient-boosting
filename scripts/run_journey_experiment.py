"""Score The Complete Journey with two mines and four models.

The 2017 files are not read. Rules and models for a test month use only
receipts before that month.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "penjualan_bersih.parquet"
OUT = ROOT / "results"
RANDOM_STATE = 42
MIN_CONFIDENCE = 0.1
MIN_LIFT = 1.2
MAX_RULES = 200
MAX_TRAIN_ROWS = 100_000
FEATURES = [
    "current_basket_size",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "rule_confidence",
    "rule_lift",
    "antecedent_rate",
    "interest_lift",
]


def load_baskets() -> tuple[list[dict], dict[int, dict]]:
    """Load cleaned receipts and product names.

    Returns:
        Receipts in file order, and a map from item id to product fields.
    """
    df = pd.read_parquet(
        DATA,
        columns=["nomor_nota", "tanggal", "jam", "kode_barang", "nama_barang", "kategori", "kelompok"],
    )
    codes, uniques = pd.factorize(df["kode_barang"], sort=False)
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
            }
        )
    del df
    return baskets, names


def mine(baskets: list[dict]) -> list[dict]:
    """Mine directed pairs from one set of receipts.

    Args:
        baskets: Receipts used for this mine. A test month passes either the
            full history or the same-month history.

    Returns:
        Rules that pass the count, confidence, and lift floors, highest lift first.
    """
    n = len(baskets)
    if n == 0:
        return []
    min_count = max(20, int(round(0.001 * n)))
    counts: Counter[int] = Counter()
    for basket in baskets:
        counts.update(basket["items"])
    frequent = {item for item, count in counts.items() if count >= min_count}
    pairs: Counter[tuple[int, int]] = Counter()
    for basket in baskets:
        present = sorted(item for item in basket["items"] if item in frequent)
        if len(present) >= 2:
            pairs.update(combinations(present, 2))
    rules = []
    for (left, right), both in pairs.items():
        if both < min_count:
            continue
        for antecedent, consequent in ((left, right), (right, left)):
            confidence = both / counts[antecedent]
            if confidence < MIN_CONFIDENCE:
                continue
            base = counts[consequent] / n
            lift = confidence / base if base else 0.0
            if lift < MIN_LIFT:
                continue
            rate = counts[antecedent] / n
            rules.append(
                {
                    "antecedent": antecedent,
                    "consequent": consequent,
                    "support": both / n,
                    "confidence": confidence,
                    "lift": lift,
                    "both": both,
                    "antecedent_rate": rate,
                    "interest_lift": rate * lift,
                }
            )
    rules.sort(key=lambda rule: (rule["lift"], rule["confidence"]), reverse=True)
    return rules


def build_rows(baskets: list[dict], rules: list[dict], limit: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Build model rows for receipts that already contain the trigger.

    Args:
        baskets: Receipts to score.
        rules: Rules from the full-history mine.
        limit: Cap on training rows. None keeps every test row.

    Returns:
        Feature matrix and co-purchase labels.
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


def fit_sample(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Oversample the training rows when both classes are large enough.

    Args:
        x: Capped training features.
        y: Training labels.

    Returns:
        The rows passed to the fit, their labels, and a short sampling note.
    """
    if len(np.unique(y)) < 2 or min(np.bincount(y)) < 6:
        return x, y, "tanpa SMOTE, kelas terlalu sedikit"
    sampler = SMOTE(random_state=RANDOM_STATE)
    x_fit, y_fit = sampler.fit_resample(x, y)
    return x_fit, y_fit, "SMOTE hanya pada data latih"


def score(y: np.ndarray, proba: np.ndarray) -> dict:
    """Score probabilities at a fixed threshold of 0.50.

    Args:
        y: Test labels.
        proba: Predicted probabilities of the positive class.

    Returns:
        Accuracy, majority accuracy, precision, recall, F1, and AUC.
    """
    pred = (proba >= 0.5).astype(np.int8)
    majority = int(np.bincount(y).argmax())
    out = {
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


def models() -> dict:
    """Build the four earlier-specification classifiers.

    Returns:
        XGBoost, LightGBM, random forest, and logistic regression.
    """
    return {
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.1,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Regresi Logistik": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
            ]
        ),
    }


def slot_ready(rule: dict, names: dict[int, dict], min_confidence: float, min_both: int) -> bool:
    """Keep a rule for the display list when the products are in different groups.

    Args:
        rule: One mined rule. Its display score is written in place.
        names: Item id to product fields.
        min_confidence: Minimum historical confidence.
        min_both: Minimum joint count.

    Returns:
        True when the rule may occupy a display-list slot.
    """
    if names[rule["antecedent"]]["kelompok"] == names[rule["consequent"]]["kelompok"]:
        return False
    if rule["confidence"] < min_confidence or rule["both"] < min_both:
        return False
    rule["score"] = rule["confidence"] * math.log1p(rule["lift"])
    return True


def take_slots(rules: list[dict], names: dict[int, dict], source: str, limit: int, seen: set, slots: list[dict]) -> None:
    """Append display-list slots from one mine until the cap is reached.

    Args:
        rules: Candidate rules, already filtered.
        names: Item id to product fields.
        source: Mine label stored on each accepted slot.
        limit: Maximum slots taken from this mine.
        seen: Pairs already placed. Updated in place.
        slots: Display list being filled. Updated in place.
    """
    ordered = sorted(rules, key=lambda rule: rule.get("score", 0), reverse=True)
    per_group: Counter[str] = Counter(names[slot["consequent"]]["kelompok"] for slot in slots)
    for rule in ordered:
        key = (rule["antecedent"], rule["consequent"])
        group = names[rule["consequent"]]["kelompok"]
        if key in seen or rule["consequent"] in {slot["consequent"] for slot in slots}:
            continue
        if per_group[group] >= 2:
            continue
        slots.append({**rule, "sumber": source})
        seen.add(key)
        per_group[group] += 1
        if sum(slot["sumber"] == source for slot in slots) == limit or len(slots) == 20:
            return


def pick_slots(full_rules: list[dict], seasonal_rules: list[dict], names: dict[int, dict]) -> list[dict]:
    """Build one display list from the same-month mine and the full-history mine.

    Args:
        full_rules: Rules from every receipt before the test month.
        seasonal_rules: Rules from the same-month mine.
        names: Item id to product fields.

    Returns:
        At most 20 slots. Up to five come from the same-month mine.
    """
    seasonal = [rule for rule in seasonal_rules if slot_ready(rule, names, 0.1, 20)]
    full = [rule for rule in full_rules if slot_ready(rule, names, 0.1, 20)]
    slots: list[dict] = []
    seen: set = set()
    take_slots(seasonal, names, "bulan_sama", 5, seen, slots)
    take_slots(full, names, "seluruh_nota", 20, seen, slots)
    return slots


def score_slots(slots: list[dict], baskets: list[dict]) -> tuple[list[dict], dict]:
    """Count how often the paired product is on a test receipt with the trigger.

    Args:
        slots: Display list for one test month.
        baskets: Test-month receipts.

    Returns:
        Scored slots, and the month's display agreement.
    """
    n = len(baskets)
    consequent_count: Counter[int] = Counter()
    for basket in baskets:
        consequent_count.update(basket["items"])
    scored = []
    both_total = 0
    antecedent_total = 0
    for slot in slots:
        antecedent_n = 0
        both = 0
        for basket in baskets:
            items = basket["items"]
            if slot["antecedent"] not in items:
                continue
            antecedent_n += 1
            if slot["consequent"] in items:
                both += 1
        confidence = both / antecedent_n if antecedent_n else 0.0
        base = consequent_count[slot["consequent"]] / n if n else 0.0
        lift = confidence / base if base else 0.0
        both_total += both
        antecedent_total += antecedent_n
        scored.append(
            {
                **slot,
                "uji_confidence": confidence,
                "uji_lift": lift,
                "uji_nota_pemicu": antecedent_n,
                "uji_nota_keduanya": both,
            }
        )
    summary = {
        "kecocokan": both_total / antecedent_total if antecedent_total else 0.0,
        "pasangan_lift_di_atas_1": int(sum(slot["uji_lift"] > 1 for slot in scored)),
        "jumlah_slot": len(scored),
        "slot_bulan_sama": int(sum(slot["sumber"] == "bulan_sama" for slot in scored)),
    }
    return scored, summary


def named(slot: dict, names: dict[int, dict]) -> dict:
    """Replace item ids on one slot with product names.

    Args:
        slot: One scored display-list slot.
        names: Item id to product fields.

    Returns:
        The slot fields written to the result file.
    """
    ant = names[slot["antecedent"]]
    cons = names[slot["consequent"]]
    return {
        "sumber": slot["sumber"],
        "pemicu": ant["nama_barang"],
        "pemicu_kode": ant["kode_barang"],
        "pemicu_kategori": ant["kategori"],
        "tawaran": cons["nama_barang"],
        "tawaran_kode": cons["kode_barang"],
        "tawaran_kategori": cons["kategori"],
        "latih_confidence": round(slot["confidence"], 4),
        "latih_lift": round(slot["lift"], 3),
        "uji_confidence": round(slot["uji_confidence"], 4),
        "uji_lift": round(slot["uji_lift"], 3),
        "uji_nota_pemicu": slot["uji_nota_pemicu"],
        "uji_nota_keduanya": slot["uji_nota_keduanya"],
    }


def mean_metric(rows: list[dict], key: str) -> float | None:
    """Average one numeric field, skipping missing values.

    Args:
        rows: Monthly score rows.
        key: Field name.

    Returns:
        The unweighted mean, or None when no value is present.
    """
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return None
    return float(np.mean(values))


def main() -> None:
    """Run the twelve test months and write the earlier-specification results."""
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
        slots, slot_summary = score_slots(pick_slots(full_rules, seasonal_rules, names), test)
        x_train, y_train = build_rows(history, full_rules, MAX_TRAIN_ROWS)
        x_test, y_test = build_rows(test, full_rules, None)
        x_fit, y_fit, sampling = fit_sample(x_train, y_train)
        model_rows = []
        fitted = models()
        for model_name, model in fitted.items():
            model.fit(x_fit, y_fit)
            proba = model.predict_proba(x_test)[:, 1]
            row = {"model": model_name, **score(y_test, proba)}
            model_rows.append(row)
            auc_text = "n/a" if row["auc"] is None else f"{row['auc']:.3f}"
            print(
                f"    {model_name}: akurasi {row['akurasi']:.3f} f1+ {row['f1_positif']:.3f} auc {auc_text}",
                flush=True,
            )
        note = ""
        if month in {"2023-01", "2023-02", "2023-03"}:
            note = "Tabel musim memakai awal 2022, saat notasinya masih sedikit."
        elif month == "2023-12":
            note = "Bulan uji terpotong sampai 12 Desember 2023."
        monthly.append(
            {
                "bulan": month,
                "nota_latih": len(history),
                "nota_musim": len(seasonal),
                "nota_uji": len(test),
                "aturan_penuh": len(full_rules),
                "aturan_musim": len(seasonal_rules),
                "baris_latih": int(len(y_train)),
                "sampling": sampling,
                "catatan": note,
                "slot": slot_summary,
                "model": model_rows,
            }
        )
        recommendations[month] = [named(slot, names) for slot in slots]

    stable = [row for row in monthly if "2023-04" <= row["bulan"] <= "2023-11"]
    xgb_stable = []
    for row in stable:
        xgb_stable.append(next(model for model in row["model"] if model["model"] == "XGBoost"))
    summary = {
        "protokol": {
            "data": "dunnhumby The Complete Journey, sudah dibersihkan",
            "kalender": "Hari ke-1 dipetakan ke 2022-01-01. Bukan tanggal asli toko.",
            "model": list(models().keys()),
            "fitur": FEATURES,
            "min_confidence": MIN_CONFIDENCE,
            "min_lift": MIN_LIFT,
            "min_count": "minimal 20 nota, atau 0,1% nota pada jendela itu",
            "slot": "Maksimal 5 dari bulan yang sama di tahun sebelumnya, sisanya dari seluruh nota sebelum bulan uji, total 20. Pasangan harus beda jenis barang. Satu barang tawaran hanya muncul sekali, dan satu jenis tawaran paling banyak dua slot.",
            "label": "Baris dibuat hanya jika barang pemicu ada di nota. y=1 jika barang pasangannya juga ada.",
            "samping": "SMOTE hanya pada data latih. Nota bulan uji tidak ikut menyusun aturan maupun model.",
        },
        "rata_rata_april_november": {
            "bulan": 8,
            "xgboost_akurasi": mean_metric(xgb_stable, "akurasi"),
            "xgboost_f1_positif": mean_metric(xgb_stable, "f1_positif"),
            "xgboost_auc": mean_metric(xgb_stable, "auc"),
            "xgboost_f1_macro": mean_metric(xgb_stable, "f1_macro"),
            "kecocokan_20": mean_metric([row["slot"] for row in stable], "kecocokan"),
        },
        "bulanan": monthly,
        "rekomendasi": recommendations,
        "detik": round(time.perf_counter() - started, 1),
    }
    (OUT / "hasil_uji.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    flat = []
    for row in monthly:
        for model in row["model"]:
            flat.append(
                {
                    "bulan": row["bulan"],
                    "model": model["model"],
                    "akurasi": model["akurasi"],
                    "f1_positif": model["f1_positif"],
                    "f1_macro": model["f1_macro"],
                    "auc": model["auc"],
                    "kecocokan_20": row["slot"]["kecocokan"],
                    "catatan": row["catatan"],
                }
            )
    pd.DataFrame(flat).to_csv(OUT / "uji_bulanan.csv", index=False)
    print(f"Selesai dalam {summary['detik']} detik -> {OUT / 'hasil_uji.json'}", flush=True)


if __name__ == "__main__":
    main()
