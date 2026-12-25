"""Extra fits requested by the JAIC reviewers.

Rows, rules, split, seed, models, and thresholds are imported from the locked
scripts. The three clean fits must reproduce uji_bulanan_fitur_bersih.csv, or
the run stops. Everything is written to results/revision/; the
locked files in results/ are only read. The prediksi_*.npz files hold one row per
test row and are not tracked by git.

Usage:
    python run_journey_revisi.py check 2023-06            print one month, write nothing
    python run_journey_revisi.py months 2023-01 2023-02   fit and store these months
    python run_journey_revisi.py anchor 5 10              store the anchor check for these shifts

Each month and each shift has its own output file, so the parts can run in parallel.
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_journey_ensemble_experiment import (  # noqa: E402
    DATA,
    FEATURES,
    fit_components,
    item_counts,
    load_baskets,
    make_cat,
    score_at,
    split_train,
    tune_threshold,
)
from run_journey_experiment import MAX_RULES, MAX_TRAIN_ROWS, RANDOM_STATE, mine  # noqa: E402
from run_journey_fitur_bersih import CONF_I, CXS_I, GROUP_I, PRICE_I, SIZE_I, STABLE, VALUE_I, attach_lines, clean_rows  # noqa: E402
from run_journey_pembanding_confidence import tune_threshold as tune_confidence  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "results"
OUT = LOCKED / "revision"
RECEIPT = (SIZE_I, VALUE_I, PRICE_I, GROUP_I, CXS_I)
CALENDAR = (FEATURES.index("day_of_week"), FEATURES.index("is_weekend"))
NINE = [i for i in range(len(FEATURES)) if i not in RECEIPT]
EXTRA_SEEDS = (43, 44, 45, 46)


def month_rows(baskets: list[dict], names: dict, month: str) -> dict:
    """Build the locked clean rows of one test month.

    Args:
        baskets: All receipts, with line values attached.
        names: Item id to product fields.
        month: Test month, YYYY-MM.

    Returns:
        Fit, validation, and test arrays, and the receipt index of each test row.
    """
    history = [b for b in baskets if b["bulan"] < month]
    test = [b for b in baskets if b["bulan"] == month]
    rules = mine(history)
    keys = {(r["antecedent"], r["consequent"]) for r in mine([b for b in history if b["bulan"].endswith(month[-3:])])}
    counts = item_counts(history)
    x_train, _, y_train = clean_rows(history, rules, counts, len(history), keys, MAX_TRAIN_ROWS, names)
    x_test, _, y_test = clean_rows(test, rules, counts, len(history), keys, None, names)
    per_trigger = Counter(rule["antecedent"] for rule in rules[:MAX_RULES])
    receipt = np.repeat(np.arange(len(test)), [sum(per_trigger[i] for i in b["items"]) for b in test])
    if len(receipt) != len(y_test):
        raise RuntimeError("Receipt index does not match the test rows")
    x_fit, x_val, y_fit, y_val = split_train(x_train, y_train)
    return dict(x_fit=x_fit, x_val=x_val, y_fit=y_fit, y_val=y_val, x_test=x_test, y_test=y_test, receipt=receipt)


def score(y_val, p_val, y_test, p_test, tune=tune_threshold) -> dict:
    """Tune on validation rows, then score the test rows with PR-AUC and the confusion matrix."""
    threshold, _ = tune(y_val, p_val)
    tn, fp, fn, tp = confusion_matrix(y_test, p_test >= threshold).ravel()
    return {
        **score_at(y_test, p_test, threshold),
        "pr_auc": float(average_precision_score(y_test, p_test)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def fit_cat(rows: dict, keep: list[int], seed: int = RANDOM_STATE) -> tuple[dict, np.ndarray]:
    """Fit the locked CatBoost on a subset of feature columns.

    Args:
        rows: Output of month_rows.
        keep: Feature columns to keep.
        seed: Model seed. The rows and the split never change.

    Returns:
        The score record and the test probabilities.
    """
    model = make_cat()
    model.set_params(random_seed=seed)
    model.fit(rows["x_fit"][:, keep], rows["y_fit"])
    p_val, p_test = (model.predict_proba(rows[k][:, keep])[:, 1] for k in ("x_val", "x_test"))
    return score(rows["y_val"], p_val, rows["y_test"], p_test), p_test


def shap_values(name: str, model, x: np.ndarray) -> np.ndarray:
    """Return exact TreeSHAP values in log-odds from the library's own implementation.

    The last column is the base value. The row sum must equal the model margin.
    """
    if name == "XGBoost":
        booster = model.get_booster()
        values, margin = booster.predict(xgb.DMatrix(x), pred_contribs=True), model.predict(x, output_margin=True)
    elif name == "LightGBM":
        values, margin = model.predict(x, pred_contrib=True), model.predict(x, raw_score=True)
    else:
        from catboost import Pool

        values, margin = model.get_feature_importance(Pool(x), type="ShapValues"), model.predict(x, prediction_type="RawFormulaVal")
    if np.abs(values.sum(axis=1) - margin).max() > 1e-2:
        raise RuntimeError(f"SHAP values of {name} do not add up to the margin")
    return values


def anchor_check(baskets: list[dict], names: dict, shifts: list[int]) -> None:
    """Repeat April-November after moving day 1 by a few days.

    The receipt order is untouched. Month edges, weekday, and weekend move.
    """
    dates = pd.read_parquet(DATA, columns=["nomor_nota", "tanggal"]).groupby("nomor_nota", sort=False)["tanggal"].first()
    dates = pd.to_datetime(dates).reset_index(drop=True)
    if len(dates) != len(baskets) or any(d != b["bulan"] for d, b in zip(dates.dt.strftime("%Y-%m"), baskets)):
        raise RuntimeError("Dates do not line up with the receipts")
    for shift in shifts:
        out = []
        moved = dates + pd.Timedelta(days=shift)
        shifted = [
            {**b, "bulan": m, "dow": int(d), "weekend": int(d >= 5)}
            for b, m, d in zip(baskets, moved.dt.strftime("%Y-%m"), moved.dt.dayofweek)
        ]
        for month in STABLE:
            rows = month_rows(shifted, names, month)
            cat, _ = fit_cat(rows, list(range(len(FEATURES))))
            conf = score(rows["y_val"], rows["x_val"][:, CONF_I], rows["y_test"], rows["x_test"][:, CONF_I], tune_confidence)
            out += [{"geser_hari": shift, "bulan": month, "model": "CatBoost", **cat},
                    {"geser_hari": shift, "bulan": month, "model": "confidence", **conf}]
        pd.DataFrame(out).to_csv(OUT / f"anchor_{shift:02d}.csv", index=False)
        part = pd.DataFrame(out).groupby("model")[["auc", "pr_auc", "f1_positif"]].mean()
        print(f"anchor +{shift} days\n{part.round(4)}", flush=True)


def main() -> None:
    """Run the reviewer fits and store scores, probabilities, and SHAP values."""
    started = time.perf_counter()
    mode, *chosen = sys.argv[1:]
    if mode not in ("check", "months", "anchor") or not chosen:
        raise SystemExit(__doc__)
    OUT.mkdir(exist_ok=True)
    locked = pd.read_csv(LOCKED / "uji_bulanan_fitur_bersih.csv").query("percobaan == 'bersih'").set_index(["bulan", "model"])
    locked_conf = pd.read_csv(LOCKED / "uji_bulanan_pembanding_confidence.csv").set_index("bulan")
    baskets, names = load_baskets()
    attach_lines(baskets, names)
    if mode == "anchor":
        anchor_check(baskets, names, [int(s) for s in chosen])
        return
    everything = list(range(len(FEATURES)))
    for month in chosen:
        flat, shap_flat = [], []
        rows = month_rows(baskets, names, month)
        x_test, y_test = rows["x_test"], rows["y_test"]
        keep = {"y": y_test, "receipt": rows["receipt"], "x": x_test}

        def add(kind: str, name: str, scored: dict) -> None:
            flat.append({"bulan": month, "percobaan": kind, "model": name, **scored})

        models, _ = fit_components(rows["x_fit"], rows["y_fit"])
        for name, model in models.items():
            p_test = model.predict_proba(x_test)[:, 1]
            scored = score(rows["y_val"], model.predict_proba(rows["x_val"])[:, 1], y_test, p_test)
            old = locked.loc[(month, name)]
            for key in ("ambang", "akurasi", "precision_positif", "recall_positif", "f1_positif", "auc"):
                if abs(scored[key] - old[key]) > 1e-9:
                    raise RuntimeError(f"{month} {name} {key}: {scored[key]} is not the locked {old[key]}")
            add("utama", name, scored)
            keep[name] = p_test
            values = shap_values(name, model, x_test)[:, :-1]
            size = np.abs(values).mean(axis=0)
            shap_flat += [{"bulan": month, "model": name, "fitur": f, "shap": s, "bagian": s / size.sum()} for f, s in zip(FEATURES, size)]
            if name == "CatBoost":
                keep["shap"] = values.astype(np.float32)

        conf = score(rows["y_val"], rows["x_val"][:, CONF_I], y_test, x_test[:, CONF_I], tune_confidence)
        if abs(conf["f1_positif"] - locked_conf.loc[month, "f1_positif"]) > 1e-9:
            raise RuntimeError(f"{month} confidence F1 is not the locked value")
        add("utama", "confidence", conf)
        keep["confidence"] = x_test[:, CONF_I]

        nine, keep["nine"] = fit_cat(rows, NINE)
        add("tanpa_lima", "CatBoost", nine)
        add("tanpa_kalender", "CatBoost", fit_cat(rows, [i for i in everything if i not in CALENDAR])[0])
        for i in RECEIPT:
            add(f"hapus:{FEATURES[i]}", "CatBoost", fit_cat(rows, [j for j in everything if j != i])[0])
            add(f"tambah:{FEATURES[i]}", "CatBoost", fit_cat(rows, sorted([*NINE, i]))[0])
        for seed in EXTRA_SEEDS:
            add(f"seed:{seed}", "CatBoost", fit_cat(rows, everything, seed)[0])

        best = [r for r in flat if r["percobaan"] == "utama"]
        print(month, *(f"{r['model']} auc {r['auc']:.4f} pr {r['pr_auc']:.4f} f1 {r['f1_positif']:.4f};" for r in best), f"{time.perf_counter() - started:.0f}s", flush=True)
        if mode == "check":
            print(pd.DataFrame(flat)[["percobaan", "model", "auc", "pr_auc", "f1_positif"]].round(4).to_string())
            continue
        np.savez_compressed(OUT / f"prediksi_{month}.npz", **keep)
        pd.DataFrame(flat).to_csv(OUT / f"skor_{month}.csv", index=False)
        pd.DataFrame(shap_flat).to_csv(OUT / f"shap_{month}.csv", index=False)


if __name__ == "__main__":
    main()
