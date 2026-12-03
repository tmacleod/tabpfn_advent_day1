# Go Big with TabPFN-4 — Advent of TabPFN, Day 1

> **Work in progress.** Experiments are running; numbers, plots and the write-up will land here.

**Track 3: Get the most out of it.** How do accuracy and runtime change as TabPFN-4 sees more rows, which kinds of data gain the most, and when the data is bigger than the context, which rows should you put in?

## Datasets (all public, all larger than the context limit)

| dataset | task | rows available | features | test set | metric |
|---|---|---|---|---|---|
| [HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) | particle physics, binary classification | 10.5M train pool | 28 numeric | 50k from the standard last-500k split | ROC AUC |
| [NYC yellow taxi 2024](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | booking-time ETA, regression on log(duration) | 5.8M trips (Jan+Feb) | pickup/dropoff zone, time, vendor, passengers | 50k trips from March (future) | RMSE |
| [Numerai v6](https://numer.ai/data) | stock-return ranking, regression | 3.6M rows (2003–2016) | 101 ("small" set) | 500 stocks × 100 weekly dates, 2017–2018, after an 8-week embargo | mean per-date Spearman corr |

Training samples are **nested** (the 100k sample is inside the 300k sample, which is inside the 1M sample) and every model and size is scored on the **same fixed test set**.

## Models

- **TabPFN-4** via the Prior Labs API (`v4_default`; the server reported checkpoint `tabpfn-v4-20261116`).
- **TabPFN-3.5** with open weights, run locally on an RTX 5090 (32 GB).
- **LightGBM** baseline: early stopping on 10% of the training sample, leaves scaled with data size.

## Reproduce

```bash
uv venv .venv && uv pip install -r requirements.txt
bash scripts/download_data.sh                 # ~5 GB of public raw data
python scripts/prepare_data.py                # -> data/proc/*.parquet
python scripts/run_lgbm.py nyc                # baselines (CPU)
python scripts/run_tabpfn_local.py nyc 10000 100000 300000   # TabPFN-3.5 on local GPU
TABPFN_TOKEN=... python scripts/run_tabpfn_api.py nyc 100000 300000 1100000  # TabPFN-4 (API credits)
python scripts/make_report.py                 # plots + results/summary.md, no credits used
```

Every run appends one JSON line to `results/runs.jsonl` and saves its test predictions under `results/preds/`, so the plots and tables can be regenerated without spending API credits. `run_tabpfn_api.py --quote` prints the credit cost of a run without running it.
