# Go Big with TabPFN-4: when the data doesn't fit, which rows go in?

**Advent of TabPFN-4, Day 1 · Track 3: get the most out of it.**

**Result:** for New York taxi ETAs, 300k training trips sampled to cover every route give TabPFN-4 better predictions on rare routes than 1.1M random trips (8.35 vs 9.44 min mean error on April trips, 7.84 vs 8.75 on March), for 11% of the API credits. Over all trips the two are within about 0.1 min: ahead in April, level in March.

[![Watch the music video: Go Big with TabPFN-4 (2:10, YouTube)](results/music_video.jpg)](https://youtu.be/6aNuTK2Eycw)

**[▶ Watch the music video on YouTube (2:10)](https://youtu.be/6aNuTK2Eycw).** Cabby, a cocky New York cab, pitches route-balanced sampling to Juniper, a sceptical elf reviewer, until Santa's workshop signs off. Every number on screen comes from the results below.

![300k route-balanced taxi trips beat 1.1M random trips on rare routes in both test months, at 11% of the credits](results/nyc_hero.png)

## The question

You book a yellow cab in New York. How long will the ride take? TabPFN-4 gets trips from January and February 2024 as its context and predicts the duration of 50,000 trips from **March 2024** (used to choose the method) and 50,000 from **April 2024** (confirmation). The training pool has 5,844,741 trips; this account lets TabPFN-4 hold 1.1M rows. So most rows must stay out: **which ones go in?**

**Route-balanced sampling** draws each pickup-dropoff route in proportion to the square root of its popularity, so a route with 100× the trips gets 10× the rows, and rare routes stop being crowded out. A **rare route** has fewer than 60 Jan-Feb trips; 4% of test trips are on one.

## Findings

1. **Choosing rows beat adding rows on rare routes, in both months.** Against the 1.1M random context, the 300k route-balanced one is 1.09 min better on April's rare routes (95% interval −1.39 to −0.81) and 0.91 min better on March's (−1.16 to −0.67). A rider on a rare route gets an ETA more than 10 minutes off on 25% of April trips instead of 29% (504 vs 581 of 2,017 trips; −3.8 points, −5.3 to −2.2).
   - *All trips:* 3.90 vs 3.97 min in April (−0.07, −0.10 to −0.04), 3.64 vs 3.61 in March (+0.03, −0.02 to +0.09). On RMSE of log duration, the 1.1M context is slightly ahead in March (0.359 vs 0.362).
   - *Not a lucky draw:* four independent route-balanced draws score 8.25-8.35 min on April's rare routes; four random 300k draws score 9.59-10.29.
   - *Not a TabPFN quirk:* the same sampling helps CatBoost even more (rare routes −2.75 min, all trips −0.15 min in April; four draws of each, none overlapping).
2. **What extra random rows buy depends on the data.**
   - *Long tail (NYC):* from 300k to 1.1M random trips, April's rare-route error falls 0.65 min (10.10 → 9.44; 0.15 to 0.85 across four 300k draws) for 8.7× the credits; choosing the 300k by route cuts it 1.74 min at the same price. From 100k to 1.1M rows, March's error (RMSE of log duration) falls 16.5% on rare routes and 0.9% on the busiest. The likely reason is coverage: 26% of rare-route test trips have their route in a random 100k context, 77% in 1.1M, 93% in a 300k route-balanced one.
   - *Dense and simple (NYC airport pickups):* no gain. 30,000 trips are slightly *better* than all 424,174 in both months (6.20 vs 6.31 min in March, 7.21 vs 7.33 in April).
   - *Large and clean (HIGGS):* still climbing at the cap (AUC 0.850 at 300k, 0.858 at 1.1M): the clearest case for a 10M-row context.
   - *Very noisy (Numerai):* scores bounce around zero below 1M rows (−0.001 to 0.016) and reach 0.024 at 1.1M.
3. **TabPFN-4 at its 1.1M cap against CatBoost on all the data: ahead on NYC, level on Numerai, behind on HIGGS.**
   - *NYC:* 0.09 min (March) and 0.07 min (April) lower mean error than CatBoost on all 5.8M trips (intervals −0.14 to −0.04 and −0.10 to −0.05), about 1 min lower on rare routes; a slower CatBoost search doesn't close it. On RMSE of log duration they are level (0.359 vs 0.361 in March, 0.375 each in April). The 300k route-balanced context beats full-data CatBoost by 2.0 min on rare routes in both months.
   - *Numerai:* 0.0244 against 0.0268 for CatBoost with Numerai's example-model settings on all 3.6M rows; the per-week difference is well inside the noise (±0.010).
   - *HIGGS:* at equal rows TabPFN-4 leads clearly (AUC 0.8577 vs 0.8432, the better of two CatBoost searches). CatBoost with all 10.5M events and the slower search reaches 0.8616, ahead by 0.004 (+0.002 to +0.006), and was still improving at its 30,000-tree limit.
4. **Not every selection rule helps.** "Most recent rows" is worse than random on NYC (3.89 vs 3.67 min in March) and no better on Numerai (0.013 vs 0.016, within noise). Adding the rows a quick model is least sure about ties random on HIGGS (AUC 0.8499 vs 0.8500).
5. **Averaging four 300k contexts** (46% of the 1.1M credits): four route-balanced ones give our best NYC result (3.88 / 8.19 min on April's all / rare-route trips). Four random ones don't reliably replace 1.1M rows: level on April's rare routes (+0.16 min, −0.06 to +0.36), 0.32 min worse on March's.
6. **TabPFN-4 vs TabPFN-3.5:** TabPFN-4 is ahead or level at every size we ran both (10k-100k on all three datasets, 300k on NYC). TabPFN-3.5 at 300k rows did not finish on HIGGS or Numerai on our GPU; TabPFN-4 answers for 1.1M rows from Prior Labs' servers in 30-44 s.

**Limits.** One random 1.1M draw per dataset and `n_estimators=1` throughout, to fit the 5M monthly credit budget. Intervals are paired bootstraps over test days with the contexts fixed, so they leave out draw-to-draw variation (the four-draw ranges above show it). The account cap was 1.1M rows, not the challenge's 10M. The row-selection result is on one dataset, and its gain sits on the 4% of trips on rare routes.

## Setup

| dataset | task | training pool | features | test sets (50k rows each) | metric |
|---|---|---|---|---|---|
| [NYC yellow taxi 2024](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | ETA at booking time: regression on log(duration), trips of 1-180 min | 5,844,741 trips, Jan + Feb | pickup and dropoff zone, time of day, weekday, day of month, vendor, passengers (the destination is known at booking) | March; April (confirmation) | mean absolute error in minutes; RMSE of log duration |
| ↳ airport cohort | same, pickups at JFK or LaGuardia | 424,174 trips (the whole cohort fits) | same | March / April airport pickups | same |
| [HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) | particle physics, binary classification | 10.5M events | 28 numeric | from the standard last-500k split | ROC AUC |
| [Numerai v6](https://numer.ai/data) | stock-return ranking, regression | 3.6M rows, 2003-2016 | 101 (the "small" set) | 500 stocks × 100 weekly dates, 2017-2018; 95 scored after a 13-week embargo | mean per-week Spearman correlation |

**Hardware.** TabPFN-4 runs on Prior Labs' hosted GPUs through the API; its wall-clock includes upload and network. TabPFN-3.5 and CatBoost run locally on an NVIDIA RTX 5090 (32 GB, Windows/WSL2, also driving the display); the Numerai-settings CatBoost runs on the CPU (Intel Core i9-13900K, 16 threads). Every wall-clock is one run, timed end to end.

## Results

### Accuracy as the context grows (random samples)

![accuracy vs training rows for HIGGS, NYC and Numerai, with the 1.1M account cap marked](results/scaling_accuracy.png)

| rows in context | HIGGS AUC ↑<br>TabPFN-4 / 3.5 / CatBoost | NYC (March) RMSE of log duration ↓<br>TabPFN-4 / 3.5 / CatBoost | Numerai corr ↑<br>TabPFN-4 / 3.5 / CatBoost |
|---:|---|---|---|
| 10k | 0.820 / 0.814 / 0.780 | 0.394 / 0.406 / 0.459 | −0.001 / −0.016 / 0.004 |
| 30k | 0.834 / 0.826 / 0.801 | 0.377 / 0.380 / 0.416 | 0.010 / −0.007 / 0.004 |
| 100k | 0.843 / 0.836 / 0.816 | 0.368 / 0.370 / 0.391 | 0.005 / 0.001 / 0.004 |
| 300k | 0.850 / ✗ / 0.827 | 0.363 / 0.364 / 0.375 | 0.016 / ✗ / 0.006 |
| 1.1M | 0.858 / – / 0.841 | **0.359** / – / 0.366 | 0.024 / – / 0.008 |
| 3M | – / – / 0.849 | – / – / 0.363 | – / – / 0.016 |
| full pool | – / – / 0.858 (10.5M) | – / – / 0.361 (5.8M) | – / – / 0.016 (3.6M) |
| full pool, stronger CatBoost† | – / – / **0.862** | – / – / 0.361 | – / – / **0.027** |

† HIGGS and NYC: the slower search (learning rate 0.03, up to 30,000 trees); Numerai: Numerai's example-model settings (below). ✗ = attempted, did not finish (see runtime); – = beyond the model's limit (TabPFN-4: the account's 1.1M-row cap). Full table with timings: [`results/summary.md`](results/summary.md).

Our light CatBoost search is a weak baseline on Numerai: on this very noisy target, early stopping at learning rate 0.1 kept only 3 to 74 trees. So we also ran CatBoost with the settings of Numerai's example model ([`example_model.ipynb`](https://github.com/numerai/example-scripts/blob/master/numerai/example_model.ipynb): learning rate 0.01, 2,000 trees, depth 5, 10% of features), fixed in advance and run once:

| Numerai rows | 10k | 30k | 100k | 300k | 1.1M | 3M | all 3.6M |
|---|---:|---:|---:|---:|---:|---:|---:|
| TabPFN-4 | −0.001 | 0.010 | 0.005 | 0.016 | **0.024** | – | – |
| CatBoost, Numerai example settings | 0.002 | 0.011 | 0.011 | 0.007 | 0.023 | 0.025 | **0.027** |

TabPFN-4 at 1.1M minus this CatBoost at 1.1M, 3M and all 3.6M rows: +0.002, −0.000 and −0.002 per week, all inside 95% intervals of about ±0.010 over the 95 test weeks (optimistic, since the 60-day targets overlap). The rows past 1.1M are worth +0.004 to CatBoost (+0.000 to +0.008): borderline.

### Where the extra rows help: NYC by route popularity

![error by route popularity as the context grows, and the share of rare routes the context covers](results/nyc_routes.png)

### Which rows to pay for: rare-route error against credits

![rare-route ETA error against API credits, March and April](results/nyc_credits.png)

| context (TabPFN-4) | credits | March: all / rare routes (min) | April: all / rare routes (min) |
|---|---:|---|---|
| 300k random | 61,683 | 3.67 / 9.38 | 4.00 / 10.10 |
| 300k most recent | 61,683 | 3.89 / 9.49 | – |
| **300k route-balanced** | 61,683 | **3.64 / 7.84** | **3.90 / 8.35** |
| 1.1M random | 539,546 | 3.61 / 8.75 | 3.97 / 9.44 |
| average of 4 × 300k random | 246,732* | 3.63 / 9.06 | 3.95 / 9.60 |
| average of 4 × 300k route-balanced | 246,732* | 3.61 / 7.71 | 3.88 / 8.19 |
| _CatBoost (local GPU), 300k random_ | – | 3.94 / 11.61 | 4.26 / 12.32 |
| _CatBoost, 300k route-balanced_ | – | 3.81 / 9.13 | 4.10 / 9.58 |
| _CatBoost, 1.1M random_ | – | 3.79 / 10.53 | 4.13 / 11.29 |
| _CatBoost, all 5.8M trips_ | – | 3.71 / 9.80 | 4.05 / 10.39 |
| _CatBoost, all 5.8M trips, slower search_ | – | 3.71 / 9.82 | 4.05 / 10.42 |

\* Nominal, 4 × 61,683: credits are per context with one 50k-row test set. Seeds 1-3 predicted March and April together and were charged 80,021 each.

Route-balancing helps CatBoost more than TabPFN-4 in minutes (rare routes −2.5 / −2.7 min in March / April, against −1.5 / −1.7; all trips −0.13 / −0.15 min; intervals exclude zero). On a log scale it is slightly worse for CatBoost in March (RMSE 0.381 vs 0.375): it trades small relative errors on common trips for large savings in minutes on rare ones. CatBoost's four draws don't overlap either: 9.54-9.74 vs 12.15-12.40 min on April's rare routes.

### Full set vs sample: the airport cohort

Airport pickups are the one NYC slice small enough for TabPFN-4 to hold every training trip ([`results/airport_minutes.csv`](results/airport_minutes.csv)):

| context | rows | credits* | wall-clock* | March: min / log-RMSE | April: min / log-RMSE |
|---|---:|---:|---:|---|---|
| TabPFN-4, sample | 30,000 | 12,000 | 7 s | **6.20** / **0.265** | 7.21 / 0.295 |
| TabPFN-4, full set | 424,174 | 136,075 | 11 s | 6.31 / 0.268 | 7.33 / 0.299 |
| CatBoost (local GPU), full set | 424,174 | – | 67 s | 6.25 / 0.268 | **7.06** / **0.291** |

\* One fit, predicting both months' test sets (100k rows) in one call.

11× the credits bought nothing: the 30k sample is slightly better than the full set in both months (−0.11 min in March, interval −0.23 to −0.001; −0.12 in April, −0.19 to −0.06). We read this as a dense problem with few distinct routes, which a small context already covers; with one context and one estimator each, this can't prove the cause. CatBoost keeps improving up to the full set (log-RMSE 0.279 at 30k, 0.268 at 424k in March) and ends level with the 30k sample in March (+0.05 min, −0.19 to +0.25) and ahead in April (−0.15, −0.23 to −0.07).

### The rider's view

![share of rare-route ETAs off by more than 2, 5 and 10 minutes, April](results/nyc_rider.png)

Route-balancing cuts the share of rare-route ETAs that miss by more than 2, 5 and 10 minutes at every threshold (−2.1, −5.4 and −3.8 points in April; every interval excludes zero, in both months). Across all trips the contexts barely differ (23-24% of ETAs off by more than 5 min). Numbers: [`results/nyc_rider.csv`](results/nyc_rider.csv); intervals: [`results/nyc_rider_comparisons.csv`](results/nyc_rider_comparisons.csv).

### Runtime, hardware and cost

| | HIGGS | NYC | Numerai |
|---|---:|---:|---:|
| TabPFN-4 at 1.1M rows: wall-clock (upload + predict 50k rows) | 40 s | 30 s | 44 s |
| ↳ of which model compute on the server | 20 s | 20 s | 29 s |
| ↳ API credits | 546,690 | 539,546 | 571,524 |
| TabPFN-4 at 300k rows: wall-clock / credits | 17 s / 64,064 | 17 s / 61,683 | 16 s / 72,342 |
| TabPFN-4 at 100k rows: credits (10k and 30k: 12,000) | 13,650 | 12,630 | 17,198 |
| TabPFN-3.5 at 300k rows, local RTX 5090 | did not finish¹ | 243 s² (13.6 GB peak) | crashed¹ |
| CatBoost at 1.1M rows, RTX 5090 (depth search + refit + predict) | 121 s | 258 s³ | 4 s |
| CatBoost on the full pool, RTX 5090 (depth search + refit + predict) | 605 s (10.5M) | 607 s³ (5.8M) | 6 s (3.6M)⁴ |
| CatBoost, slower search (lr 0.03, one depth), full pool, RTX 5090 | 2,185 s | 1,635 s³ | |
| CatBoost, Numerai example settings, full pool, 16 CPU threads | | | 162 s (3.6M) |

¹ HIGGS at 300k ran for 77 minutes with the GPU memory full and no progress before we stopped it; Numerai at 300k crashed the GPU driver and took the display down, so we did not repeat it. A dedicated GPU server may well run both. TabPFN-3.5 at 100k takes 32-46 s on all three datasets.
² Measured while other jobs shared the machine; a re-run on an idle machine crashed the driver.
³ Predicts both NYC test months (100k rows).
⁴ Early stopping kept only 29 trees; the 2,000-tree Numerai-settings run is the next row.

Credits grow faster than the context: 8.7× the credits for 3.7× the rows from 300k to 1.1M on NYC. With 5M credits a month, that is the difference between about 80 and about 9 experiments, which is why choosing 300k good rows matters.

## Method notes

- **Fixed evaluation sets** of 50k rows, shared by every model and size. NYC trains on January-February and tests on later months only. Numerai tests on 2017-2018 after a 13-week embargo, because its 60-day return targets overlap; the embargo was lengthened after the first scores, and every run was rescored from its saved predictions ([`rescore.py`](scripts/rescore.py)).
- **What was fixed before April.** Route-balanced sampling and the 60-trip rare threshold were chosen on March, before any April trip was scored. The TabPFN-4 April runs were then each made once, in one session: 300k random and 300k route-balanced (four draws each), then 1.1M random minutes later. The CatBoost baselines and the rider's view were added afterwards and scored on both months.
- **Nested samples.** The 100k random sample is inside the 300k sample, which is inside the 1.1M sample, so the curves show the effect of adding rows, not of drawing a new sample. Seeds 1-3 draw independent samples.
- **One estimator.** All TabPFN runs use `n_estimators=1`; the model's own random seed is fixed, and seeds vary only the sample.
- **Route-balanced sampling** (NYC): weighted sampling without replacement, each row weighted by (trips on its pickup-dropoff route)^−½. Uses only the training months.
- **CatBoost baseline** ([`run_gbdt_gpu.py`](scripts/run_gbdt_gpu.py)), tuned the same way at every size: hold out the latest 10% of the sample by time (NYC; Numerai, which also purges the 13 weeks before it) or a random 10% (HIGGS); try depth 6, 8 and 10 at learning rate 0.1 with early stopping (at most 5,000 trees); refit the best on all n rows. Zones, weekday and vendor are native categorical features. Two follow-ups, each fixed before running and run once: the **slower search** (learning rate 0.03, up to 30,000 trees, at the depth the light search picked) on the full NYC and HIGGS pools and on HIGGS 1.1M, and the **Numerai example settings** on the CPU (CatBoost's GPU build supports feature sampling only for ranking losses).
- **What we did not do:** no hyperparameter search or feature engineering for TabPFN; no XGBoost or LightGBM baselines (LightGBM only ranks rows for the HIGGS "least sure" rule).

## Reproduce

```bash
uv venv .venv && uv pip install -r requirements.txt && source .venv/bin/activate
bash scripts/download_data.sh            # ~5 GB of public raw data (HIGGS, NYC Jan-Apr 2024, Numerai v6)
python scripts/prepare_data.py           # -> data/proc/*.parquet (the report needs the test labels)
python scripts/make_report.py            # every table and figure from saved predictions: no GPU, no API calls, no credits
```

Every run appended one JSON line to [`results/runs.jsonl`](results/runs.jsonl) and saved its test predictions under `results/preds/`, which is why the report needs no model. To rerun the experiments themselves, point `RESULTS_DIR` at an empty folder; otherwise the runners skip every run already recorded in `results/runs.jsonl`. These commands spend real API credits or GPU time:

```bash
export RESULTS_DIR=$PWD/rerun TABPFN_TOKEN=...                       # fresh results folder; Prior Labs API token
python scripts/run_tabpfn_api.py nyc 300000 --quote                   # price a run, spend nothing
python scripts/run_tabpfn_api.py nyc 300000 1100000 --eval nyc,nyc_apr                     # TabPFN-4, March + April from one fit
python scripts/run_tabpfn_api.py nyc 300000 --strategy pair_balanced --eval nyc,nyc_apr    # route-balanced
python scripts/run_tabpfn_api.py nyc_air 30000 424174 --eval nyc_air,nyc_air_apr           # airport cohort, full set
python scripts/run_gbdt_gpu.py catboost nyc --eval nyc,nyc_apr        # CatBoost baseline (GPU), 10k to all 5.8M rows
python scripts/run_gbdt_gpu.py catboost numerai --device cpu --preset numerai   # Numerai example-model settings (CPU)
python scripts/run_tabpfn_local.py nyc 10000 100000 300000            # TabPFN-3.5 on a local GPU
python scripts/make_report.py                                          # tables and figures for the rerun
```

`run_tabpfn_api.py` quotes every call first and refuses to run if it would eat into a credit reserve (`--reserve`).

## Repository

| path | what |
|---|---|
| `scripts/prepare_data.py` | raw files → processed tables with fixed splits and nested sample order |
| `scripts/common.py` | data access, row-selection strategies, test sets, metrics |
| `scripts/run_tabpfn_api.py`, `run_tabpfn_local.py`, `run_gbdt_gpu.py` | the model runners: TabPFN-4 (API), TabPFN-3.5 (local GPU), CatBoost (local GPU or CPU) |
| `scripts/run_lgbm.py` | training sizes and the validation split shared with `run_gbdt_gpu.py` (its LightGBM runner is not used in the results) |
| `scripts/make_report.py`, `analyze_routes.py`, `nyc_story.py`, `significance.py` | every table, figure and quoted interval, from saved predictions |
| `results/` | `runs.jsonl` (one line per run), predictions, figures, CSVs, `summary.md` |
