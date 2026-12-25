"""Summarise the reviewer fits stored by run_journey_revisi.py. No model is trained.

The bootstrap reads prediksi_*.npz, which are not tracked by git. Run
run_journey_revisi.py for all twelve months first.

Intervals resample whole test receipts, because one receipt can give several rows.
They describe sampling of receipts inside the fixed test months. They do not cover
refitting, and they do not make the months independent.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

LOCKED = Path(__file__).resolve().parents[1] / "results"
OUT = LOCKED / "revision"
MONTHS = [f"2023-{m:02d}" for m in range(1, 13)]
STABLE = MONTHS[3:11]
SCORES = ("XGBoost", "LightGBM", "CatBoost", "confidence", "nine")
RIVALS = ("XGBoost", "LightGBM", "confidence", "nine")
METRICS = ("auc", "pr_auc", "f1_positif")
DRAWS = 1000


def weighted(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """ROC-AUC and average precision with integer row weights. Tied scores form one step."""
    order = np.argsort(-p, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
    tp = np.cumsum((w * y)[order])[last]
    fp = np.cumsum((w * (1 - y))[order])[last]
    auc = np.trapz(np.r_[0, tp], np.r_[0, fp]) / (tp[-1] * fp[-1])
    seen = tp + fp
    precision = np.divide(tp, seen, out=np.zeros(len(tp)), where=seen > 0)
    return float(auc), float(np.sum(np.diff(np.r_[0, tp]) * precision) / tp[-1])


def bootstrap(job: tuple[str, dict]) -> np.ndarray:
    """Draw receipts with replacement in one month.

    Returns:
        Array of draws by score by metric (AUC, PR-AUC, F1 at the locked threshold).
    """
    month, thresholds = job
    data = np.load(OUT / f"prediksi_{month}.npz")
    y, receipt = data["y"].astype(np.int64), data["receipt"]
    probs = {s: data[s].astype(np.float64) for s in SCORES}
    ones = np.ones(len(y), dtype=np.int64)
    for p in probs.values():
        exact = (roc_auc_score(y, p), average_precision_score(y, p))
        if not np.allclose(weighted(y, p, ones), exact, atol=1e-9):
            raise RuntimeError(f"{month}: weighted scores disagree with scikit-learn")
    ids, index = np.unique(receipt, return_inverse=True)
    rng = np.random.default_rng([42, MONTHS.index(month)])
    out = np.empty((DRAWS, len(SCORES), 3))
    for d in range(DRAWS):
        w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[index]
        for s, name in enumerate(SCORES):
            pred = probs[name] >= thresholds[name]
            tp = np.sum(w * y * pred)
            out[d, s] = (*weighted(y, probs[name], w), 2 * tp / (np.sum(w * y) + np.sum(w * pred)))
    return out


def main() -> None:
    """Print and store the monthly gaps, intervals, tests, ablations, SHAP shares, and anchor check."""
    scores = pd.concat(pd.read_csv(OUT / f"skor_{m}.csv") for m in MONTHS)
    main_fit = pd.concat([
        scores.query("percobaan == 'utama'"),
        scores.query("percobaan == 'tanpa_lima'").assign(model="nine"),
    ])
    table = {k: main_fit.pivot(index="bulan", columns="model", values=k) for k in (*METRICS, "ambang")}
    stable = main_fit[main_fit["bulan"].isin(STABLE)]
    result: dict = {"rata_rata": stable.groupby("model")[["ambang", "akurasi", "precision_positif", "recall_positif", "f1_positif", "auc", "pr_auc", "persen_positif"]].mean().to_dict("index")}
    result["confusion_april_november"] = stable.groupby("model")[["tp", "fp", "fn", "tn"]].sum().to_dict("index")
    result["selisih_bulanan_vs_confidence"] = {k: (table[k]["CatBoost"] - table[k]["confidence"]).to_dict() for k in METRICS}

    with ProcessPoolExecutor(8) as pool:
        draws = np.stack(list(pool.map(bootstrap, [(m, table["ambang"].loc[m].to_dict()) for m in STABLE])))
    cat = SCORES.index("CatBoost")
    result["uji"] = {}
    for k, metric in enumerate(METRICS):
        t = table[metric].loc[STABLE]
        result["uji"][metric] = {"friedman_p": float(friedmanchisquare(t["XGBoost"], t["LightGBM"], t["CatBoost"]).pvalue)}
        for rival in RIVALS:
            gap = draws[:, :, cat, k] - draws[:, :, SCORES.index(rival), k]
            low, high = np.quantile(gap.mean(axis=0), [0.025, 0.975])
            result["uji"][metric][rival] = {
                "selisih": float((t["CatBoost"] - t[rival]).mean()),
                "ci95": [float(low), float(high)],
                "menang": int((t["CatBoost"] > t[rival]).sum()),
                "wilcoxon_p": float(wilcoxon(t["CatBoost"], t[rival], method="exact").pvalue),
                "bulan_ci_di_atas_nol": int((np.quantile(gap, 0.025, axis=1) > 0).sum()),
            }

    ablation = scores[scores["bulan"].isin(STABLE) & (scores["model"] == "CatBoost")].pivot(index="bulan", columns="percobaan", values=list(METRICS))
    result["ablasi"] = {}
    for kind in ablation["auc"].columns:
        base = "tanpa_lima" if kind.startswith("tambah") else "utama"
        gaps = {m: ablation[m][kind] - ablation[m][base] for m in METRICS}
        result["ablasi"][kind] = {**{m: float(ablation[m][kind].mean()) for m in METRICS}, **{f"selisih_{m}": float(g.mean()) for m, g in gaps.items()}, "bulan_auc_naik": int((gaps["auc"] > 0).sum())}

    shap = pd.concat(pd.read_csv(OUT / f"shap_{m}.csv") for m in STABLE)
    result["shap_bagian"] = shap.groupby(["model", "fitur"])["bagian"].mean().unstack(0).to_dict()
    ranks = shap.query("model == 'CatBoost'").pivot(index="bulan", columns="fitur", values="bagian").rank(axis=1, ascending=False)
    result["shap_peringkat_catboost"] = {f: [int(ranks[f].min()), int(ranks[f].max())] for f in ranks}

    anchors = pd.concat(pd.read_csv(p) for p in sorted(OUT.glob("anchor_*.csv")))
    result["anchor"] = {}
    for shift, part in anchors.groupby("geser_hari"):
        t = part.pivot(index="bulan", columns="model", values=list(METRICS))
        result["anchor"][int(shift)] = {m: {"CatBoost": float(t[m]["CatBoost"].mean()), "confidence": float(t[m]["confidence"].mean()), "menang": int((t[m]["CatBoost"] > t[m]["confidence"]).sum())} for m in METRICS}

    alpha = [r for r in json.loads((LOCKED / "hasil_pembanding.json").read_text())["bulanan"] if r["bulan"] in STABLE]
    result["agreement"] = {r["bulan"]: {k: r["alpha"][k] for k in ("kecocokan", "alpha_harapan", "penyebut", "jumlah_slot")} for r in alpha}

    (OUT / "ringkasan_revisi.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
