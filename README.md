# Go Big with TabPFN-4: which rows should you put in the context?

**Advent of TabPFN, Day 1 · Track 3: get the most out of it.**

![300k well-chosen taxi trips beat 1.1M random ones on April 2024 trips](results/nyc_hero.png)

**The use case:** you book a yellow cab in New York. How long will the ride take? We give TabPFN-4 trips from January and February 2024 as its context and ask it for the duration of trips it has never seen: every trip of **March 2024**, and then every trip of **April 2024**, a month we did not look at while choosing the method.

There are 5.8 million training trips, more than the 1.1M rows this account lets TabPFN-4 hold in one context. So the practical question becomes: **when the data is bigger than the context, which rows do you put in?**

## Findings

1. **Choosing the rows beats adding rows.** A 300k context that samples each pickup-dropoff route in proportion to the square root of its popularity ("route-balanced") gives better ETAs than a random 1.1M context, **at 1/9 of the API credits**. On April 2024 trips:
   - every trip: **3.90 vs 3.97 min** mean error (−0.07 min, 95% interval −0.10 to −0.04);
   - rare routes (fewer than 60 Jan-Feb trips): **8.35 vs 9.44 min** (−1.09 min, interval −1.39 to −0.82).

   The result is not a lucky sample: four independent route-balanced draws score 8.25-8.35 min on April's rare routes, four random draws score 9.59-10.29. And it is not a TabPFN quirk: the same 300k route-balanced sample also helps a tuned CatBoost model (−0.15 min on all April trips, −2.75 min on rare routes).
2. **TabPFN-4 with 1.1M rows beats a tuned CatBoost trained on all 5.8M trips.** On NYC its mean error is lower by 0.09 min in March and 0.07 min in April (intervals −0.14 to −0.04 and −0.10 to −0.05), and by about 1 min on rare routes. TabPFN-4's 300k route-balanced context beats CatBoost on all 5.8M trips by 2.0 min on rare routes, in both months. On HIGGS, TabPFN-4 at 1.1M rows (AUC 0.8577) matches CatBoost on all 10.5M events (0.8576); at the same 1.1M rows CatBoost reaches 0.8406.
3. **More rows keep helping where the data has a long tail.** From 10k to 1.1M random rows TabPFN-4 improves on all three full datasets, and none has levelled off at the 1.1M cap. On NYC, the gain sits in the long tail: from 100k to 1.1M rows the error on rare routes falls 16.5%, on the busiest routes 0.9%.
4. **...and stop helping where it doesn't.** Trips from the two airports (JFK, LaGuardia) form a simple, dense problem: TabPFN-4 does as well with **30k** of those trips as with **all 424,174** of them (slightly better, in fact), in March and in April. This is also where the tree model catches up: CatBoost keeps improving up to the whole cohort and ends level in March (RMSE 0.268 vs TabPFN-4's 0.265) and ahead in April (0.291 vs 0.296).
5. **Not every selection rule helps.** "Most recent rows" is worse than random on NYC and on Numerai. An active-learning rule on HIGGS (add the rows a quick model is least sure about) ties random (AUC 0.8499 vs 0.8500).
6. **Several small contexts are a cheap stand-in for one large one.** Averaging four random 300k contexts slightly beats a single 1.1M context on all April trips (−0.03 min) and ties it on rare routes, for 46% of the credits; averaging four route-balanced 300k contexts beats it by 0.09 min overall and 1.26 min on rare routes.
7. **TabPFN-4 vs TabPFN-3.5:** TabPFN-4 is ahead at every size we ran both (HIGGS, NYC and Numerai at 10k-100k rows; NYC at 300k). TabPFN-3.5 at 300k rows did not run on HIGGS or Numerai on our 32 GB GPU (see [runtime](#runtime-hardware-and-cost)), while TabPFN-4 handles 1.1M rows on Prior Labs' servers in under a minute.

## Datasets

All three are public and bigger than the 1.1M-row context, so every size is a real subsample of more data.

| dataset | task | training pool | features | test set | metric |
|---|---|---|---|---|---|
| [NYC yellow taxi 2024](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | ETA at booking time, regression on log(duration) | 5.8M trips, Jan + Feb | pickup and dropoff zone, time, weekday, vendor, passengers | 50k March trips; 50k April trips (confirmation) | RMSE of log duration; mean error in minutes |
| ↳ airport cohort | same, pickups at JFK or LaGuardia only | 424,174 trips (the whole cohort fits) | same | 50k March / 50k April airport pickups | same |
| [HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) | particle physics, binary classification | 10.5M events | 28 numeric | 50k from the standard last-500k split | ROC AUC |
| [Numerai v6](https://numer.ai/data) | stock-return ranking, regression | 3.6M rows, 2003-2016 | 101 (the "small" set) | 500 stocks × 100 weekly dates, 2017-2018, 13-week embargo | mean per-date Spearman corr |

## Results

### Accuracy as the context grows (random samples)

![accuracy vs training rows](results/scaling_accuracy.png)

| rows in context | HIGGS AUC ↑<br>TabPFN-4 / 3.5 / CatBoost | NYC RMSE ↓<br>TabPFN-4 / 3.5 / CatBoost | Numerai corr ↑<br>TabPFN-4 / 3.5 / CatBoost |
|---:|---|---|---|
| 10k | 0.820 / 0.814 / 0.780 | 0.394 / 0.406 / 0.459 | −0.001 / −0.016 / 0.004 |
| 30k | 0.834 / 0.826 / 0.801 | 0.377 / 0.380 / 0.416 | 0.011 / −0.007 / 0.004 |
| 100k | 0.843 / 0.836 / 0.816 | 0.368 / 0.370 / 0.391 | 0.005 / 0.001 / 0.004 |
| 300k | 0.850 / ✗ / 0.827 | 0.363 / 0.364 / 0.375 | 0.016 / ✗ / 0.006 |
| 1.1M | **0.858** / – / 0.841 | **0.359** / – / 0.366 | **0.024** / – / 0.008 |
| 3M | – / – / 0.849 | – / – / 0.363 | – / – / 0.016 |
| full pool | – / – / **0.858** (10.5M) | – / – / 0.361 (5.8M) | – / – / 0.016 (3.6M) |

✗ = did not run on a 32 GB GPU; – = beyond this model's limit (TabPFN-4: the account's 1.1M-row cap). CatBoost is tuned at every size (see method notes). Full table with timings: [`results/summary.md`](results/summary.md).

Numerai is the hardest case: below 300k rows the correlation is close to zero and not even monotonic (30k beats 100k), and the 1.1M context is the first to stand clearly apart (0.024, Sharpe 0.52 over 95 test weeks). Read the CatBoost Numerai column as a weak baseline: on this very noisy target, early stopping at learning rate 0.1 kept only 3 to 74 trees at every size, where Numerai practitioners typically train thousands of trees at a much smaller learning rate.

### Where the extra rows help: NYC by route popularity

![NYC error by route popularity](results/nyc_routes.png)

### Which rows to put in: error against credits spent

![NYC error vs credits](results/nyc_credits.png)

| context (TabPFN-4) | credits | March: all / rare routes (min) | April: all / rare routes (min) |
|---|---:|---|---|
| 300k random | 61,683 | 3.67 / 9.38 | 4.00 / 10.10 |
| 300k most recent | 61,683 | 3.89 / 9.49 | – |
| **300k route-balanced** | 61,683 | **3.64 / 7.84** | **3.90 / 8.35** |
| 1.1M random | 539,546 | 3.62 / 8.75 | 3.97 / 9.44 |
| average of 4 × 300k random | 246,732 | 3.63 / 9.06 | 3.95 / 9.60 |
| average of 4 × 300k route-balanced | 246,732 | 3.61 / 7.71 | 3.88 / 8.19 |
| _CatBoost (local GPU), 300k random_ | – | 3.94 / 11.61 | 4.26 / 12.32 |
| _CatBoost, 300k route-balanced_ | – | 3.81 / 9.14 | 4.10 / 9.58 |
| _CatBoost, 1.1M random_ | – | 3.79 / 10.53 | 4.13 / 11.29 |
| _CatBoost, all 5.8M trips_ | – | 3.71 / 9.80 | 4.05 / 10.39 |

In minutes, route-balancing helps CatBoost as much as TabPFN-4 (rare routes: −2.5 min in March, −2.7 min in April; all trips: −0.13 and −0.15 min, every interval excluding zero). On the log-scale RMSE of the scaling table it looks slightly worse for CatBoost (0.381 vs 0.375): the gain is in minutes on rare, mostly longer trips, which a log scale discounts.

Route-balanced sampling and the 60-trip "rare" threshold were chosen on March; April was scored once, afterwards. Intervals are paired 95% bootstrap intervals over pickup days ([`results/nyc_comparisons.csv`](results/nyc_comparisons.csv)).

### Runtime, hardware and cost

| | HIGGS | NYC | Numerai |
|---|---:|---:|---:|
| TabPFN-4 at 1.1M rows: wall-clock (upload + predict 50k rows) | 40 s | 31 s | 44 s |
| ↳ of which model compute on the server | 20 s | 20 s | 29 s |
| ↳ API credits | 546,690 | 539,546 | 571,524 |
| TabPFN-4 at 300k rows: wall-clock / credits | 17 s / 64,064 | 17 s / 61,683 | 16 s / 72,342 |
| TabPFN-3.5 at 300k rows, local RTX 5090 (32 GB) | did not finish¹ | 243 s² (13.6 GB peak) | not run¹ |
| CatBoost at 1.1M rows, RTX 5090 (depth search + refit + predict) | 121 s | 258 s | 4 s |
| CatBoost on the full pool, RTX 5090 (depth search + refit + predict) | 605 s (10.5M) | 607 s (5.8M) | 6 s (3.6M)³ |

¹ HIGGS at 300k ran for 77 minutes with the GPU memory full and no progress before we stopped it; a Numerai 300k attempt (101 features) ran the card out of memory and took the display down, so we did not repeat it. TabPFN-3.5 at 100k takes 32-46 s on all three datasets.
² Measured while other jobs shared the machine; a re-run on an idle machine crashed the GPU driver, so this is the only timing we have.
³ Fast because early stopping kept only 29 trees; see the Numerai note above.

TabPFN-4 runs on Prior Labs' hosted GPUs; its wall-clock includes the upload and the network. Credits grow roughly with the square of the context size (12k at ≤100k rows, ~62-72k at 300k, ~540-570k at 1.1M), which is why choosing 300k good rows instead of 1.1M random ones matters: it is the difference between ~80 and ~9 experiments per monthly 5M-credit allowance.

## Method notes

- **Fixed test sets.** Each dataset has one 50k-row test set shared by every model and size. NYC trains on January-February and tests on later months only; Numerai tests on 2017-2018 after a 13-week embargo, because its 60-day return targets overlap.
- **Nested samples.** The 100k random sample is inside the 300k sample, which is inside the 1.1M sample, so the curves show the effect of adding rows, not of drawing a new sample. Repeat seeds draw independent samples.
- **One estimator.** All TabPFN runs use `n_estimators=1` to fit the credit budget; the model's own random seed is fixed, and seeds vary only the sample.
- **Route-balanced sampling** (NYC): weighted sampling without replacement, weight = (trips on the row's pickup-dropoff route)^−½, so a route with 100× the trips gets 10× the rows. Uses only the training months.
- **Context cap.** This account caps TabPFN-4 at 1.1M training rows; the 10M-row regime the challenge mentions was out of reach. The price quote for a full 10M-row HIGGS context equals the 1.1M price, so it would be a single extra run if the cap is lifted.
- **CatBoost baseline** (`scripts/run_gbdt_gpu.py`), tuned the same way at every size: hold out the latest 10% of the sample by time (NYC, Numerai; Numerai also purges the 13 weeks before it) or a random 10% (HIGGS); try depth 6, 8 and 10 at learning rate 0.1 with early stopping (100 rounds, at most 5,000 trees); refit the best depth and tree count on all n rows. Zones, weekday and vendor are native categorical features. On HIGGS at 10M rows and above the search hit the 5,000-tree cap, so those two points slightly undersell CatBoost. Runs on the same RTX 5090, with CatBoost's GPU memory capped at 50%.
- **What we did not do:** no hyperparameter search or feature engineering for TabPFN, and only the light search above for CatBoost; the NYC features are only what is known at booking time. We dropped XGBoost and LightGBM to keep the run time down: a second tree model would not change the story.

## Reproduce

```bash
uv venv .venv && uv pip install -r requirements.txt
bash scripts/download_data.sh            # ~5 GB of public raw data (HIGGS, NYC Jan-Apr 2024, Numerai v6)
python scripts/prepare_data.py           # -> data/proc/*.parquet
python scripts/make_report.py            # every table and figure from saved predictions: no API calls, no credits
```

Every run appended one JSON line to [`results/runs.jsonl`](results/runs.jsonl) and saved its test predictions under `results/preds/`, which is why the last command needs no model. To rerun the experiments themselves:

```bash
python scripts/run_gbdt_gpu.py catboost nyc --eval nyc,nyc_apr       # CatBoost baseline (GPU), 10k to all 5.8M rows
python scripts/run_tabpfn_local.py nyc 10000 100000 300000            # TabPFN-3.5 on a local GPU
export TABPFN_TOKEN=...                                               # Prior Labs API token
python scripts/run_tabpfn_api.py nyc 300000 --quote                   # price a run, spend nothing
python scripts/run_tabpfn_api.py nyc 100000 300000 1100000 --eval nyc,nyc_apr        # TabPFN-4, March + April from one fit
python scripts/run_tabpfn_api.py nyc 300000 --strategy pair_balanced --eval nyc,nyc_apr
python scripts/run_tabpfn_api.py nyc_air 30000 424174 --eval nyc_air,nyc_air_apr      # airport cohort, full set
```

`run_tabpfn_api.py` quotes every call first and refuses to run if it would eat into a credit reserve (`--reserve`).

## Repository

| path | what |
|---|---|
| `scripts/prepare_data.py` | raw files -> processed tables with fixed splits and nested sample order |
| `scripts/common.py` | data access, row-selection strategies, test sets, metrics |
| `scripts/run_tabpfn_api.py`, `run_tabpfn_local.py`, `run_gbdt_gpu.py` | the model runners: TabPFN-4 (API), TabPFN-3.5 (local GPU), CatBoost (local GPU) |
| `scripts/run_lgbm.py` | training sizes and the validation split shared with `run_gbdt_gpu.py` (its LightGBM runner is not used in the results) |
| `scripts/make_report.py`, `analyze_routes.py`, `nyc_story.py` | tables and figures, from saved predictions |
| `results/` | `runs.jsonl` (one line per run), predictions, figures, `summary.md` |
