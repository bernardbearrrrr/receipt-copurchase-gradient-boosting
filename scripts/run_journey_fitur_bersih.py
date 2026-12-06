"""Refit the three models with the paired product removed from the receipt features.

In run_journey_ensemble_experiment.py, basket size, basket value, mean unit
price, group count, and confidence times basket size are computed from the
finished receipt. When the label is 1, the paired product is included, so
those features carry part of the answer.

Here the five receipt features are computed with the paired product left out.
Rows, labels, rules, the split, the seed, the models, and the threshold grid
match the locked protocol. The earlier result files are not rewritten.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_journey_ensemble_experiment import (  # noqa: E402
    DATA,
    FEATURES,
    MODELS,
    build_rows,
    fit_components,
    item_counts,
    load_baskets,
    make_cat,
    mean_metric,
    month_note,
    score_at,
    split_train,
    tune_threshold,
)
from run_journey_experiment import MAX_RULES, MAX_TRAIN_ROWS, RANDOM_STATE, mine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
LOCKED_JSON = OUT / "hasil_uji_3model.json"
PEMBANDING_CSV = OUT / "uji_bulanan_pembanding.csv"
NEW_JSON = OUT / "hasil_fitur_bersih.json"
NEW_CSV = OUT / "uji_bulanan_fitur_bersih.csv"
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
    "hasil_pembanding_confidence.json",
    "uji_bulanan_pembanding_confidence.csv",
}
SIZE_I = FEATURES.index("current_basket_size")
VALUE_I = FEATURES.index("basket_total_value")
PRICE_I = FEATURES.index("basket_avg_price")
GROUP_I = FEATURES.index("unique_group_count")
CONF_I = FEATURES.index("rule_confidence")
CXS_I = FEATURES.index("conf_x_basket_size")
STABLE = [f"2023-{m:02d}" for m in range(4, 12)]


def refuse_protected(path: Path) -> None:
    """Stop if a path would overwrite a locked result file.

    Args:
        path: File about to be written.
    """
    if path.name in PROTECTED:
        raise RuntimeError(f"Berkas terkunci tidak boleh ditulis: {path}")


def attach_lines(baskets: list[dict], names: dict[int, dict]) -> None:
    """Attach each line's value and unit price to each receipt.

    The receipt order matches load_baskets.

    Args:
        baskets: Receipts returned by load_baskets. Updated in place.
        names: Item id to product fields.
    """
    df = pd.read_parquet(DATA, columns=["nomor_nota", "kode_barang", "harga_jual_per_satuan", "total_penjualan"])
    code_to_item = {meta["kode_barang"]: item for item, meta in names.items()}
    df["item"] = df["kode_barang"].map(code_to_item)
    if df["item"].isna().any():
        raise RuntimeError("Ada kode barang yang tidak dikenal")
    df["item"] = df["item"].astype(np.int64)
    if df.duplicated(["nomor_nota", "item"]).any():
        raise RuntimeError("Satu barang muncul lebih dari satu baris pada satu nota")
    grouped = df.groupby("nomor_nota", sort=False)
    if grouped.ngroups != len(baskets):
        raise RuntimeError("Jumlah nota tidak sama dengan load_baskets")
    for basket, (_nota, part) in zip(baskets, grouped):
        items = part["item"].to_numpy()
        if frozenset(items) != basket["items"]:
            raise RuntimeError("Urutan nota tidak sama dengan load_baskets")
        values = part["total_penjualan"].to_numpy()
        prices = part["harga_jual_per_satuan"].to_numpy()
        basket["value_of"] = dict(zip(items.tolist(), values.tolist()))
        basket["price_of"] = dict(zip(items.tolist(), prices.tolist()))
        basket["price_sum"] = float(prices.sum())
        basket["group_items"] = Counter(names[i]["kelompok"] for i in items.tolist())
        if abs(basket["price_sum"] / basket["size"] - basket["avg_price"]) > 1e-6:
            raise RuntimeError("Harga rata-rata nota tidak cocok dengan load_baskets")
        if abs(float(values.sum()) - basket["total_value"]) > 1e-6:
            raise RuntimeError("Nilai nota tidak cocok dengan load_baskets")
        if len(basket["group_items"]) != basket["group_count"]:
            raise RuntimeError("Jumlah kelompok tidak cocok dengan load_baskets")
    del df


def clean_rows(
    baskets: list[dict],
    rules: list[dict],
    counts: Counter[int],
    n_history: int,
    seasonal_keys: set[tuple[int, int]],
    limit: int | None,
    names: dict[int, dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the same rows as build_rows, with the paired product removed from five receipt features.

    The original features, which still include the paired product, are returned
    for the refit check and the size diagnosis.

    Args:
        baskets: Receipts to score.
        rules: Rules from one mine.
        counts: Item counts on the history used for the rates.
        n_history: Number of receipts in that history.
        seasonal_keys: Pairs that also passed the same-month mine.
        limit: Cap on training rows. None keeps every test row.
        names: Item id to product fields, used to find the paired product's group.

    Returns:
        Clean features, original features, and labels.
    """
    old_x, y = build_rows(baskets, rules, counts, n_history, seasonal_keys, None)
    new_x = old_x.copy()
    k = 0
    by_antecedent: dict[int, list[dict]] = defaultdict(list)
    for rule in rules[:MAX_RULES]:
        by_antecedent[rule["antecedent"]].append(rule)
    for basket in baskets:
        items = basket["items"]
        for item in items:
            for rule in by_antecedent.get(item, ()):
                b = rule["consequent"]
                if (b in items) != bool(y[k]):
                    raise RuntimeError("Urutan baris tidak sama dengan build_rows")
                if b in items:
                    size = basket["size"] - 1
                    group = names[b]["kelompok"]
                    new_x[k, SIZE_I] = size
                    new_x[k, VALUE_I] = basket["total_value"] - basket["value_of"][b]
                    new_x[k, PRICE_I] = (basket["price_sum"] - basket["price_of"][b]) / size
                    new_x[k, GROUP_I] = basket["group_count"] - (1 if basket["group_items"][group] == 1 else 0)
                    new_x[k, CXS_I] = rule["confidence"] * size
                k += 1
    if k != len(y):
        raise RuntimeError("Jumlah baris tidak sama dengan build_rows")
    negative = y == 0
    if not np.array_equal(old_x[negative], new_x[negative]):
        raise RuntimeError("Baris label 0 harus sama persis dengan fitur lama")
    if (new_x[:, SIZE_I] < 1).any():
        raise RuntimeError("Nota tanpa barang pasangan harus tetap memuat pemicu")
    if limit is not None and len(y) > limit:
        # Same draw as build_rows: it depends only on the labels and the seed.
        rng = np.random.default_rng(RANDOM_STATE)
        positive = np.flatnonzero(y == 1)
        negative_i = np.flatnonzero(y == 0)
        n_pos = min(len(positive), max(1, int(limit * (len(positive) / len(y)))))
        n_neg = min(len(negative_i), limit - n_pos)
        chosen = np.concatenate(
            [rng.choice(positive, n_pos, replace=False), rng.choice(negative_i, n_neg, replace=False)]
        )
        rng.shuffle(chosen)
        old_x, new_x, y = old_x[chosen], new_x[chosen], y[chosen]
    return new_x, old_x, y


def fit_score(models: dict, x_val, y_val, x_test, y_test) -> list[dict]:
    """Tune each model on its validation rows and score the test rows.

    Args:
        models: Fitted classifiers keyed by name.
        x_val: Validation features.
        y_val: Validation labels.
        x_test: Test features.
        y_test: Test labels.

    Returns:
        One score record per model.
    """
    rows = []
    for name, model in models.items():
        threshold, f1_val = tune_threshold(y_val, model.predict_proba(x_val)[:, 1])
        rows.append({"model": name, "f1_validasi": f1_val, **score_at(y_test, model.predict_proba(x_test)[:, 1], threshold)})
    return rows


def averages(monthly: list[dict], key: str) -> dict:
    """Average one experiment's scores over April through November.

    Args:
        monthly: Monthly records.
        key: Experiment name, such as the clean fit or the original-feature refit.

    Returns:
        One mean record per model.
    """
    out = {}
    stable = [row for row in monthly if row["bulan"] in STABLE]
    names = sorted({m["model"] for row in stable for m in row[key]})
    for name in names:
        chosen = [m for row in stable for m in row[key] if m["model"] == name]
        out[name] = {
            metric: mean_metric(chosen, metric)
            for metric in ("ambang", "akurasi", "akurasi_mayoritas", "precision_positif", "recall_positif", "f1_positif", "f1_macro", "auc")
        }
        out[name]["bulan"] = len(chosen)
    return out


def write(monthly: list[dict], started: float, complete: bool) -> None:
    """Write the clean-feature JSON and CSV unless the path is locked.

    Args:
        monthly: One record per finished test month.
        started: Timer start from perf_counter.
        complete: False while a full twelve-month run is still going.
    """
    refuse_protected(NEW_JSON)
    refuse_protected(NEW_CSV)
    summary = {
        "lengkap": complete,
        "protokol": {
            "dasar": "Sama dengan run_journey_ensemble_experiment.py: 200 aturan lift tertinggi, puncak 100.000 baris, seed 42, split 85/15, grid ambang 0,30-0,65.",
            "perubahan": "Lima fitur nota dihitung tanpa barang pasangan: ukuran nota, nilai nota, harga rata-rata, jumlah kelompok, confidence x ukuran. Baris label 0 tidak berubah.",
            "bocor_bersih": "CatBoost dengan aturan dan rate ditambang pada riwayat ditambah bulan uji; baris latih tetap nota sebelum bulan uji; fitur nota bersih.",
            "cek_ulang_lama": "CatBoost dengan fitur lama dilatih ulang tiap bulan dan dibandingkan dengan hasil_uji_3model.json.",
            "fitur": FEATURES,
        },
        "rata_rata_april_november": {
            "bersih": averages(monthly, "bersih"),
            "bocor_bersih": averages(monthly, "bocor_bersih"),
            "lama_ulang": averages(monthly, "lama_ulang"),
            "confidence": averages(monthly, "confidence"),
        },
        "bulanan": monthly,
        "detik": round(time.perf_counter() - started, 1),
    }
    NEW_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    flat = []
    for row in monthly:
        for key in ("bersih", "bocor_bersih", "lama_ulang", "confidence"):
            for m in row[key]:
                flat.append(
                    {
                        "bulan": row["bulan"],
                        "percobaan": key,
                        "model": m["model"],
                        **{c: m[c] for c in ("ambang", "akurasi", "akurasi_mayoritas", "precision_positif", "recall_positif", "f1_positif", "f1_macro", "auc", "baris_uji")},
                        "auc_ukuran_nota_lama": row["diagnosis"]["auc_ukuran_nota_lama"],
                        "auc_ukuran_nota_bersih": row["diagnosis"]["auc_ukuran_nota_bersih"],
                        "catatan": row["catatan"],
                    }
                )
    pd.DataFrame(flat).to_csv(NEW_CSV, index=False)


def main() -> None:
    """Run the clean fit. A month argument prints that month and does not write results."""
    locked = json.loads(LOCKED_JSON.read_text(encoding="utf-8"))
    locked_rows = {row["bulan"]: {m["model"]: m for m in row["model"]} for row in locked["bulanan"]}
    saved_conf = {
        r["bulan"]: float(r["auc"])
        for r in pd.read_csv(PEMBANDING_CSV).to_dict("records")
        if r["percobaan"] == "aturan_saja" and r["model"] == "rule_confidence"
    }
    started = time.perf_counter()
    baskets, names = load_baskets()
    attach_lines(baskets, names)
    print(f"nota {len(baskets):,}; fitur per barang terpasang", flush=True)
    by_month: dict[str, list[dict]] = defaultdict(list)
    for basket in baskets:
        by_month[basket["bulan"]].append(basket)
    only = sys.argv[1:]  # optional: month list for a short check
    months = only or [f"2023-{m:02d}" for m in range(1, 13)]
    monthly = []
    for month in months:
        history = [b for b in baskets if b["bulan"] < month]
        seasonal = [b for b in history if b["bulan"].endswith(month[-3:])]
        test = by_month[month]
        print(f"--> {month}: riwayat {len(history):,}, uji {len(test):,}", flush=True)
        full_rules = mine(history)
        seasonal_rules = mine(seasonal)
        counts = item_counts(history)
        keys = {(r["antecedent"], r["consequent"]) for r in seasonal_rules}
        x_train, old_train, y_train = clean_rows(history, full_rules, counts, len(history), keys, MAX_TRAIN_ROWS, names)
        x_test, old_test, y_test = clean_rows(test, full_rules, counts, len(history), keys, None, names)
        if len(y_test) != locked_rows[month]["CatBoost"]["baris_uji"]:
            raise RuntimeError(f"Baris uji {month} tidak sama dengan hasil terkunci")

        x_fit, x_val, y_fit, y_val = split_train(x_train, y_train)
        old_fit, old_val, old_y_fit, old_y_val = split_train(old_train, y_train)
        if not (np.array_equal(y_fit, old_y_fit) and np.array_equal(y_val, old_y_val)):
            raise RuntimeError("Split bersih dan lama harus memakai baris yang sama")

        clean_models, weight = fit_components(x_fit, y_fit)
        clean = fit_score(clean_models, x_val, y_val, x_test, y_test)

        old_model = make_cat()
        old_model.fit(old_fit, old_y_fit)
        old = fit_score({"CatBoost": old_model}, old_val, old_y_val, old_test, y_test)
        drift = abs(old[0]["auc"] - locked_rows[month]["CatBoost"]["auc"])

        conf_t, _ = tune_threshold(y_val, x_val[:, CONF_I])
        conf = [{"model": "rule_confidence", "f1_validasi": None, **score_at(y_test, x_test[:, CONF_I], conf_t)}]
        if abs(conf[0]["auc"] - saved_conf[month]) > 1e-9:
            raise RuntimeError(f"AUC confidence {month} tidak sama dengan pembanding")

        leaked_baskets = history + test
        leaked_rules = mine(leaked_baskets)
        leaked_seasonal = mine([b for b in leaked_baskets if b["bulan"].endswith(month[-3:])])
        leaked_counts = item_counts(leaked_baskets)
        leaked_keys = {(r["antecedent"], r["consequent"]) for r in leaked_seasonal}
        lx_train, _, ly_train = clean_rows(history, leaked_rules, leaked_counts, len(leaked_baskets), leaked_keys, MAX_TRAIN_ROWS, names)
        lx_test, _, ly_test = clean_rows(test, leaked_rules, leaked_counts, len(leaked_baskets), leaked_keys, None, names)
        lx_fit, lx_val, ly_fit, ly_val = split_train(lx_train, ly_train)
        leaked_model = make_cat()
        leaked_model.fit(lx_fit, ly_fit)
        leaked = fit_score({"CatBoost": leaked_model}, lx_val, ly_val, lx_test, ly_test)

        diagnosis = {
            "auc_ukuran_nota_lama": float(roc_auc_score(y_test, old_test[:, SIZE_I])),
            "auc_ukuran_nota_bersih": float(roc_auc_score(y_test, x_test[:, SIZE_I])),
            "selisih_auc_catboost_lama_vs_terkunci": drift,
        }
        for m in clean:
            print(f"    bersih {m['model']}: ambang {m['ambang']:.2f} f1+ {m['f1_positif']:.3f} auc {m['auc']:.3f} akurasi {m['akurasi']:.3f}", flush=True)
        print(
            f"    lama ulang CatBoost auc {old[0]['auc']:.3f} (selisih {drift:.2e}); confidence auc {conf[0]['auc']:.3f}; "
            f"bocor bersih auc {leaked[0]['auc']:.3f}; auc ukuran nota lama {diagnosis['auc_ukuran_nota_lama']:.3f} -> bersih {diagnosis['auc_ukuran_nota_bersih']:.3f}",
            flush=True,
        )
        monthly.append(
            {
                "bulan": month,
                "catatan": month_note(month),
                "baris_uji": int(len(y_test)),
                "bobot_positif": weight,
                "bersih": clean,
                "lama_ulang": old,
                "confidence": conf,
                "bocor_bersih": leaked,
                "diagnosis": diagnosis,
            }
        )
        if not only:
            write(monthly, started, complete=False)
    if not only:
        write(monthly, started, complete=True)
        avg = averages(monthly, "bersih")
        print("\nRata-rata April-November, fitur bersih")
        for name in MODELS:
            a = avg[name]
            print(f"{name:<9} ambang {a['ambang']:.3f} akurasi {a['akurasi']:.3f} p+ {a['precision_positif']:.3f} r+ {a['recall_positif']:.3f} f1+ {a['f1_positif']:.3f} f1m {a['f1_macro']:.3f} auc {a['auc']:.3f}")
    print(f"Selesai {round(time.perf_counter() - started, 1)} detik", flush=True)


if __name__ == "__main__":
    main()
