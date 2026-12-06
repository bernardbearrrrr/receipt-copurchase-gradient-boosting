# Gradient Boosting with Receipt Features for Imbalanced Retail Co-Purchase Prediction

Bernardo Frederick Kowe and Adi Suryaputra Paramita.  
Information System for Business, School of Information Technology, Universitas Ciputra Surabaya.

This repository repeats the evaluation in the manuscript. On dunnhumby The Complete Journey, three gradient-boosting classifiers score whether a paired product is on the same receipt as a trigger product. Rules, class weights, and the decision threshold for a test month use only earlier receipts. Five receipt features (basket size, basket value, mean unit price, commodity-group count, and confidence times basket size) exclude the paired product. For April through November on the working calendar, CatBoost reaches a positive-class F1 of 0.432 and an area under the receiver operating characteristic curve of 0.716, against 0.688 for historical rule confidence. Accuracy is 0.736, below the majority accuracy of 0.812. Keeping the paired product inside those five features raises the area to 0.737. That increase is a label leak. The measure is co-presence on a receipt, not an increase in sales.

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
| Earlier specification (Table 4, Earlier rows) | `python scripts/run_journey_experiment.py` | 128.0 seconds. Overwrites `results/hasil_uji.json`. |
| Three locked models with the paired product kept | `python scripts/run_journey_ensemble_experiment.py` | 100.0 seconds. Overwrites `results/hasil_uji_3model.json`. |
| Rule scores, mining leak, and nine-feature refit | `python scripts/run_journey_pembanding.py` | 162.6 seconds. |
| Confidence threshold on 0.10–0.65 | `python scripts/run_journey_pembanding_confidence.py` | 51.5 seconds. |
| Main result: paired product removed from the five receipt features | `python scripts/run_journey_fitur_bersih.py` | 204.6 seconds. |
| One month only, without writing results | `python scripts/run_journey_fitur_bersih.py 2023-06` | Prints June and does not replace the result files. |
| Figure 1 | `python scripts/make_figure.py` | |
| Rank checks | `python scripts/extra_stats.py` | Does not train a model. |

The full twelve-month scripts overwrite the JSON and CSV files in `results/`. Do not run them if you want to keep the files shipped with this repository.

## Where each manuscript number is stored

Half-up to three decimals is applied to the mean of the monthly raw values. Table 3 thresholds use two decimals. Slots, agreement, and test-receipt counts do not depend on the classifier.

| Manuscript | Script | File | JSON key |
|---|---|---|---|
| Tables 2 and 3, and the locked-month row of Table 6 | `run_journey_fitur_bersih.py` | `results/hasil_fitur_bersih.json` | `rata_rata_april_november.bersih` and `bulanan[].bersih` |
| Figure 1 | `make_figure.py` | `results/uji_bulanan_fitur_bersih.csv` | rows with `percobaan` = `bersih` |
| Table 6, confidence only | `run_journey_pembanding_confidence.py` | `results/hasil_pembanding_confidence.json` | `rata_rata_april_november.tampilan` |
| Table 6, lift only and the nine-feature rows | `run_journey_pembanding.py` | `results/hasil_pembanding.json` | `rule_lift`, `XGBoost_tanpa_nota`, `LightGBM_tanpa_nota`, `CatBoost_tanpa_nota` |
| Table 6, test month in the mine, paired product excluded | `run_journey_fitur_bersih.py` | `results/hasil_fitur_bersih.json` | `rata_rata_april_november.bocor_bersih` |
| Table 6, paired product kept | `run_journey_ensemble_experiment.py` | `results/hasil_uji_3model.json` | `rata_rata_april_november.CatBoost` |
| Table 6, test month in the mine, paired product kept | `run_journey_pembanding.py` | `results/hasil_pembanding.json` | `CatBoost_bocor` |
| Table 4, Earlier rows | `run_journey_experiment.py` | `results/hasil_uji.json` | `bulanan[].model` for XGBoost, LightGBM, Random Forest, and Regresi Logistik. The `rata_rata_april_november` block stores the XGBoost mean only (`xgboost_akurasi`, `xgboost_f1_positif`, `xgboost_auc`). |
| Table 4, Final rows | `run_journey_fitur_bersih.py` | `results/hasil_fitur_bersih.json` | same means as Table 2 |
| Table 5 and the slot columns of Table 3 | `run_journey_ensemble_experiment.py` | `results/hasil_uji_3model.json` | slot fields; the cleaner and the year anchor do not change these counts |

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

## Reproducibility

The draw and the 85/15 split use seed 42. Inside `run_journey_fitur_bersih.py`, CatBoost is also refit on the original features, which still contain the paired product. On every month, that refit's area matches `results/hasil_uji_3model.json` with a difference of 0. The drop from 0.737 to 0.716 is the removal of the paired product from the five receipt features, not a new split.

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
└── data/
    ├── raw/          transaction_data.csv and product.csv, not tracked
    └── processed/    penjualan_bersih.parquet, not tracked
```

## Citation

Bernardo Frederick Kowe and Adi Suryaputra Paramita. Gradient Boosting with Receipt Features for Imbalanced Retail Co-Purchase Prediction. Manuscript submitted to the Journal of Applied Informatics and Computing (JAIC), 2026. The DOI will be added after publication.

## License

MIT License. Copyright (c) 2026 Bernardo Frederick Kowe and Adi Suryaputra Paramita. The full text is in `LICENSE`.
