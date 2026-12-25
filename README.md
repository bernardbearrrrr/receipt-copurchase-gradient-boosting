# Gradient Boosting with Receipt Features for Imbalanced Retail Co-Purchase Prediction

Bernardo Frederick Kowe and Adi Suryaputra Paramita.  
Information System for Business, School of Information Technology, Universitas Ciputra Surabaya.

This repository repeats the evaluation in the manuscript. On dunnhumby The Complete Journey, three gradient-boosting classifiers score whether a paired product is on the same receipt as a trigger product. Rules, class weights, and the decision threshold for a test month use only earlier receipts. Five receipt features (basket size, basket value, mean unit price, commodity-group count, and confidence times basket size) exclude the paired product. For April through November on the working calendar, CatBoost reaches a positive-class F1 of 0.432 and an area under the receiver operating characteristic curve of 0.716, against 0.688 for historical rule confidence. The area under the precision–recall curve is 0.396 against 0.354. Accuracy is 0.736, below the majority accuracy of 0.812. Keeping the paired product inside those five features raises the area to 0.737. That increase is a label leak. The measure is co-presence on a receipt, not an increase in sales.

## Working calendar

The source file has a day index from 1 to 711 and no calendar date. This project maps day 1 to 1 January 2022, so the indexed file runs through 12 December 2023. The years 2022 and 2023 are a nominal anchor. They are not the store's dates, and they are not a claim that the purchases occurred in those years. Weekday and weekend features belong to that anchor. Choosing another anchor changes the weekday, weekend, and month boundaries.

## Data

Download **The Complete Journey** from dunnhumby's official Source Files page:

https://www.dunnhumby.com/source-files/

Accept dunnhumby's terms there. This repository does not redistribute the source files or the cleaned table. Place only these two files in `data/raw/`:

- `transaction_data.csv`
- `product.csv`

The cleaner does not read the household, campaign, coupon, or causal tables. The household key is not written into the cleaned table.

## Installation

The saved results were produced with Python 3.11.16.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

To open the notebook outside an editor with Jupyter support, also run `pip install jupyterlab`.

On Windows, activate with `.venv\Scripts\activate`.

On Apple Silicon, LightGBM 4.1.0 has no ready wheel, so pip builds it from source. Install CMake and OpenMP first, and tell CMake 4 to accept LightGBM's build files:

```bash
brew install cmake libomp
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export LDFLAGS="-L/opt/homebrew/opt/libomp/lib"
export CPPFLAGS="-I/opt/homebrew/opt/libomp/include"
```

If Anaconda is active in the same terminal, run `conda deactivate` before creating the virtual environment. Anaconda's OpenSSL can conflict with Homebrew Python.

`imbalanced-learn` is included because `scripts/run_journey_experiment.py` imports SMOTE. The main three-model fits do not add synthetic rows. Importing that earlier-specification script still loads the package.

## Run order

Run the commands from the repository root. Times below are the `detik` field in the saved JSON from the run that produced these result files. A later machine will differ.

| Step | Command | About |
|---|---|---|
| Clean | `python scripts/clean_complete_journey.py` | Writes `data/processed/penjualan_bersih.parquet` and refreshes `results/ringkasan_pembersihan.json` and `results/ringkasan_bulanan.csv`. A 20-row sample is written under `data/processed/` and is not tracked. |
| Earlier specification (Section 3.6) | `python scripts/run_journey_experiment.py` | 128.0 seconds. Overwrites `results/hasil_uji.json`. |
| Three locked models with the paired product kept | `python scripts/run_journey_ensemble_experiment.py` | 100.0 seconds. Overwrites `results/hasil_uji_3model.json`. |
| Rule scores, mining leak, and nine-feature refit | `python scripts/run_journey_pembanding.py` | 162.6 seconds. |
| Confidence threshold on 0.10–0.65 | `python scripts/run_journey_pembanding_confidence.py` | 51.5 seconds. |
| Main result: paired product removed from the five receipt features | `python scripts/run_journey_fitur_bersih.py` | 204.6 seconds. |
| One month only, without writing results | `python scripts/run_journey_fitur_bersih.py 2023-06` | Prints June and does not replace the result files. |
| Reviewer fits: PR-AUC, confusion matrix, SHAP, ablations, and extra seeds | `python scripts/run_journey_revisi.py months 2023-01 2023-02 2023-03 2023-04 2023-05 2023-06 2023-07 2023-08 2023-09 2023-10 2023-11 2023-12` | Fits several models per month. Writes `skor_*.csv`, `shap_*.csv`, and `prediksi_*.npz` in `results/revision/`. |
| Calendar anchor moved by 5, 10, 15, and 20 days | `python scripts/run_journey_revisi.py anchor 5 10 15 20` | Fits CatBoost for eight months per shift. Writes `anchor_*.csv`. |
| Intervals, tests, and summary | `python scripts/statistik_revisi.py` | Does not train a model. Needs the `prediksi_*.npz` files from the reviewer fits. Overwrites `results/revision/ringkasan_revisi.json`. |
| Numbers stated only in the text | `python scripts/text_checks.py` | Does not train a model. Mines the rules again and overwrites `results/revision/text_checks.json`. |
| Figures 1 and 2 | `python scripts/make_figure.py` | Does not train a model. |
| Rank checks | `python scripts/extra_stats.py` | Does not train a model. |

The full twelve-month scripts overwrite the JSON and CSV files in `results/`. Do not run them if you want to keep the files shipped with this repository.

The `prediksi_*.npz` files are not in this repository. They hold features and scores for every test row, which are derived from the dunnhumby receipts. `run_journey_revisi.py` writes them again after you download the source files and run the cleaner.

## Where each manuscript number is stored

Half-up to three decimals is applied to the mean of the monthly raw values. Table 5 uses four decimals for the AUC change, and Table 4 uses two decimals for the threshold. Differences in the text use unrounded scores. Slots, agreement, and chance do not depend on the classifier.

`R` stands for `results/revision/ringkasan_revisi.json`.

| Manuscript | Script | File | Key or rows |
|---|---|---|---|
| Table 2, three classifiers | `run_journey_fitur_bersih.py` | `results/hasil_fitur_bersih.json` | `rata_rata_april_november.bersih` |
| Table 2, PR-AUC and the confidence row | `run_journey_revisi.py`, `statistik_revisi.py` | `R` and `results/revision/skor_*.csv` | `rata_rata`; macro-F1 of confidence is the mean of `f1_macro` in the CSV rows `utama`, `confidence` |
| Table 2, majority row | `run_journey_revisi.py` | `results/revision/skor_*.csv` | means of `akurasi_mayoritas` and `persen_positif` |
| Table 3 | `statistik_revisi.py` | `R` | `confusion_april_november` |
| Table 4, scores | `run_journey_revisi.py` | `results/revision/skor_*.csv` | `percobaan` = `utama`, `model` = `CatBoost` and `confidence` |
| Table 4, agreement and chance | `run_journey_pembanding.py` | `results/hasil_pembanding.json` | `bulanan[].alpha.kecocokan` and `alpha_harapan` |
| Table 5 | `statistik_revisi.py` | `R` | `shap_bagian` and `ablasi` (`tambah:` adds one feature to the other nine, `hapus:` drops one) |
| Table 6, locked month | `run_journey_fitur_bersih.py` | `results/hasil_fitur_bersih.json` | `rata_rata_april_november.bersih.CatBoost` |
| Table 6, lift only and nine features | `run_journey_pembanding.py` | `results/hasil_pembanding.json` | `rule_lift`, `XGBoost_tanpa_nota`, `LightGBM_tanpa_nota`, `CatBoost_tanpa_nota` |
| Table 6, no weekday and weekend | `statistik_revisi.py` | `R` | `ablasi.tanpa_kalender` |
| Table 6, test month in the mine, paired product excluded | `run_journey_fitur_bersih.py` | `results/hasil_fitur_bersih.json` | `rata_rata_april_november.bocor_bersih` |
| Table 6, paired product kept | `run_journey_ensemble_experiment.py` | `results/hasil_uji_3model.json` | `rata_rata_april_november.CatBoost` |
| Table 6, test month in the mine, paired product kept | `run_journey_pembanding.py` | `results/hasil_pembanding.json` | `CatBoost_bocor` |
| Table 7 | `run_journey_ensemble_experiment.py` | `results/hasil_uji_3model.json` | first four entries of `rekomendasi["2023-06"]` |
| Figure 1 | `make_figure.py` | `results/fig1_temporal_validation.png` | drawn from the working calendar |
| Figure 2 | `make_figure.py` | `results/fig2_monthly_scores.png` | reads `results/revision/skor_*.csv`, rows `utama` |
| Gaps, 95% intervals, and Wilcoxon tests | `statistik_revisi.py` | `R` | `uji` |
| Calendar anchor check | `run_journey_revisi.py`, `statistik_revisi.py` | `results/revision/anchor_*.csv` and `R` | `anchor` |
| Month order against CatBoost scores | `extra_stats.py` | printed only | Spearman 0.67 and −0.19 |
| June rule counts and receipt example (Section 2.2), feature correlation and purchase size (Section 3.3) | `text_checks.py` | `results/revision/text_checks.json` | all keys |
| Earlier specification (Section 3.6) | `run_journey_experiment.py` | `results/hasil_uji.json` | `bulanan[].model`, entry `Regresi Logistik` |

## Glossary

Indonesian words in the file names and JSON keys:

- `nota` = receipt
- `bulan` = month
- `ambang` = threshold
- `akurasi` = accuracy
- `bersih` = paired product removed from the five receipt features (in `penjualan_bersih`, bersih means cleaned)
- `bocor` / `bocor_bersih` = rules mined with the test month included
- `tanpa_nota` = without the five receipt features
- `pembanding` = comparison
- `hasil_uji` = test results
- `rata_rata_april_november` = April–November mean
- `kecocokan` = display agreement, Eq. (9) in the manuscript
- `penjualan_bersih` = cleaned sales table
- `ringkasan` = summary
- `ringkasan_pembersihan` = cleaning summary
- `fitur_bersih` = the clean-feature refit
- `musim` = same-month history
- `slot` = one place on the display list
- `aturan` = rule
- `lama_ulang` = refit on the original features
- `tampilan` / `mentah` = displayed / raw
- `terkunci` = locked month
- `mayoritas` = majority
- `diagnosis` = the basket-size check stored beside a month
- `baris` = rows
- `bobot_positif` = positive class weight
- `revisi` = revision
- `skor` = score
- `prediksi` = prediction
- `percobaan` = run; `utama` = main run, `tanpa_lima` = without the five receipt features, `tanpa_kalender` = without weekday and weekend
- `hapus` / `tambah` = drop / add one feature
- `bagian` = share of the SHAP total
- `selisih` = difference
- `menang` = number of months in which CatBoost is ahead
- `geser_hari` = days by which day 1 is moved

## Reproducibility

The draw and the 85/15 split use seed 42. Inside `run_journey_fitur_bersih.py`, CatBoost is also refit on the original features, which still contain the paired product. On every month, that refit's area matches `results/hasil_uji_3model.json` with a difference of 0. The drop from 0.737 to 0.716 is the removal of the paired product from the five receipt features, not a new split.

`run_journey_revisi.py` refits the three clean models and stops if any score differs from `results/uji_bulanan_fitur_bersih.csv` by more than 1e-9. The bootstrap in `statistik_revisi.py` resamples whole receipts 1,000 times with a fixed seed.

An earlier specification had been scored on the same test months before the final one was fixed. The final scores are therefore not from a test year that was never seen.

The cleaned receipt features still use the other lines on the finished receipt. They are not the features a checkout screen would compute from items scanned so far.

## Layout

```text
receipt-copurchase-gradient-boosting/
├── LICENSE
├── README.md
├── requirements.txt
├── scripts/
├── notebooks/walkthrough.ipynb
├── results/
│   └── revision/     reviewer fits, tests, and text numbers
└── data/
    ├── raw/          transaction_data.csv and product.csv, not tracked
    └── processed/    penjualan_bersih.parquet, not tracked
```

## Citation

Bernardo Frederick Kowe and Adi Suryaputra Paramita. Gradient Boosting with Receipt Features for Imbalanced Retail Co-Purchase Prediction. Manuscript submitted to the Journal of Applied Informatics and Computing (JAIC), 2026. The DOI will be added after publication.

## License

MIT License. Copyright (c) 2026 Bernardo Frederick Kowe and Adi Suryaputra Paramita. The full text is in `LICENSE`.
