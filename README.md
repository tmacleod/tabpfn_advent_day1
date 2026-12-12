# Go Big with TabPFN-4: which rows should you put in the context?

**Advent of TabPFN-4, Day 1 · Track 3: get the most out of it.**

[![Watch the music video: Go Big with TabPFN-4 (2:10, YouTube)](results/music_video.jpg)](https://youtu.be/6aNuTK2Eycw)

**[▶ Watch the music video on YouTube (2:10)](https://youtu.be/6aNuTK2Eycw).** Cabby, a cocky New York cab, pitches route-balanced sampling to Juniper, a sceptical elf reviewer, until Santa's workshop signs off. Every number on screen comes from the results below.

![300k well-chosen taxi trips beat 1.1M random ones on April 2024 trips](results/nyc_hero.png)

**The use case:** you book a yellow cab in New York. How long will the ride take? We give TabPFN-4 trips from January and February 2024 as its context and ask it for the duration of trips it has never seen: 50,000 trips sampled from **March 2024**, and 50,000 from **April 2024**, a month we did not look at while choosing the method.

There are 5.8 million training trips, more than the 1.1M rows this account lets TabPFN-4 hold in one context. So the practical question becomes: **when the data is bigger than the context, which rows do you put in?**

## Findings

**What did the extra rows buy?** It depends on the data. Our three datasets, plus the airport slice of NYC, give four different answers:
- **Long tail (NYC, all trips):** going from 300k to 1.1M random trips cut April's ETA error on rare routes by 0.65 min (10.10 → 9.44) and on all trips by only 0.03 min, for 8.7× the credits. Choosing the 300k trips by route cut the rare-route error by 1.74 min at no extra cost.
- **Dense and simple (NYC airport pickups):** nothing. 30k trips are as good as all 424,174 ([table](#full-set-vs-sample-the-airport-cohort)).
- **Large and clean (HIGGS):** TabPFN-4 is still improving at its 1.1M cap and is far ahead of CatBoost at equal rows. But CatBoost with all 10.5M events and a slower search passes it: the clearest case for a bigger context.
- **Very noisy (Numerai):** below 1M rows both models score a noisy −0.001 to 0.016; from 1.1M rows up they reach 0.022-0.027 and tie.

1. **Choosing the rows beats adding rows.** A 300k context that samples each pickup-dropoff route in proportion to the square root of its popularity ("route-balanced") gives better ETAs than a random 1.1M context, **at 1/9 of the API credits**. On April 2024 trips (mean absolute error):
   - every trip: **3.90 vs 3.97 min** mean error (−0.07 min, 95% interval −0.10 to −0.04);
   - rare routes (fewer than 60 Jan-Feb trips): **8.35 vs 9.44 min** (−1.09 min, interval −1.39 to −0.82);
   - for a rider on a rare route, the ETA misses by more than 10 minutes on **25% vs 29%** of trips (−3.8 points, interval −5.3 to −2.2; [rider's view](#the-riders-view)).

   On March, the month used to choose the method, the rare-route gain is similar (−0.91 min, interval −1.16 to −0.67) but on all trips the two tie (+0.03 min, interval −0.02 to +0.09).

   The result is not a lucky sample: four independent route-balanced draws score 8.25-8.35 min on April's rare routes, four random 300k draws score 9.59-10.29. And it is not a TabPFN quirk: the same 300k route-balanced sample also helps a lightly tuned CatBoost model (−0.15 min on all April trips, −2.75 min on rare routes; four draws of each kind, none overlapping).
2. **TabPFN-4 at its 1.1M cap against CatBoost on all the data: a win on NYC, a tie on Numerai, a loss on HIGGS.**
   - **NYC:** TabPFN-4 with 1.1M trips beats CatBoost trained on all 5.8M. Its mean absolute error is lower by 0.09 min in March and 0.07 min in April (intervals −0.14 to −0.04 and −0.10 to −0.05), and by about 1 min on rare routes. A slower CatBoost search (learning rate 0.03, up to 30,000 trees) doesn't close the gap (−0.10 and −0.08 min; intervals exclude zero). On the log-scale RMSE the two tie in April (0.375 each; [`results/summary.md`](results/summary.md) has both months). TabPFN-4's 300k route-balanced context beats CatBoost on all 5.8M trips by 2.0 min on rare routes, in both months.
   - **Numerai:** CatBoost with the settings of Numerai's example model, trained on all 3.6M rows, ties TabPFN-4's 1.1M context (correlation 0.0268 vs 0.0244, a gap well inside the noise; [details](#accuracy-as-the-context-grows-random-samples)).
   - **HIGGS:** at the same 1.1M rows TabPFN-4 is far ahead: AUC 0.8577 against 0.8406 for CatBoost's light search and 0.8432 for the slower one (interval for the gap 0.013 to 0.016). But CatBoost on all 10.5M events with the slower search reaches 0.8616, beating TabPFN-4 at its cap by 0.004 AUC (interval +0.002 to +0.006), and it was still improving when it hit the 30,000-tree limit. With the light search's 5,000-tree limit it had only tied (0.8576).
3. **More rows keep helping where the data has a long tail.** Across random contexts from 10k to 1.1M rows, 1.1M gives TabPFN-4's best score on all three full datasets (Numerai's curve is noisy below 300k), and none has clearly levelled off at the 1.1M cap. On NYC, the gain sits in the long tail: from 100k to 1.1M rows the error on rare routes falls 16.5%, on the busiest routes 0.9%.
4. **...and stop helping where it doesn't.** Trips from the two airports (JFK, LaGuardia) form a simple, dense problem: TabPFN-4 does as well with **30k** of those trips as with **all 424,174** of them (slightly better, in fact, in both months; we have not found why, and each is a single context with one estimator). This is also where the tree model catches up: CatBoost keeps improving up to the whole cohort (log-RMSE 0.279 at 30k, 0.268 at 424k in March) and ends level with TabPFN-4's 30k sample in March and ahead in April (by 0.15 min; [table](#full-set-vs-sample-the-airport-cohort)).
5. **Not every selection rule helps.** "Most recent rows" is worse than random on NYC and on Numerai. An active-learning rule on HIGGS (add the rows a quick model is least sure about) ties random (AUC 0.8499 vs 0.8500).
6. **Several small contexts are a cheap stand-in for one large one.** Averaging four random 300k contexts slightly beats a single 1.1M context on all April trips (−0.03 min) and ties it on rare routes (+0.16 min, interval −0.06 to +0.36; in March it is 0.32 min worse), for 46% of the credits; averaging four route-balanced 300k contexts beats it by 0.09 min overall and 1.26 min on rare routes.
7. **TabPFN-4 vs TabPFN-3.5:** TabPFN-4 is ahead at every size we ran both (HIGGS, NYC and Numerai at 10k-100k rows; NYC at 300k). TabPFN-3.5 at 300k rows did not complete on HIGGS or Numerai on our machine (see [runtime](#runtime-hardware-and-cost)), while TabPFN-4 handles 1.1M rows on Prior Labs' servers in under a minute.

## Datasets

All three are public and bigger than the 1.1M-row context, so every size is a real subsample of more data.

| dataset | task | training pool | features | test set | metric |
|---|---|---|---|---|---|
| [NYC yellow taxi 2024](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | ETA at booking time, regression on log(duration) | 5.8M trips, Jan + Feb | pickup and dropoff zone, time, weekday, vendor, passengers | 50k March trips; 50k April trips (confirmation) | RMSE of log duration; mean error in minutes |
| ↳ airport cohort | same, pickups at JFK or LaGuardia only | 424,174 trips (the whole cohort fits) | same | 50k March / 50k April airport pickups | same |
| [HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) | particle physics, binary classification | 10.5M events | 28 numeric | 50k from the standard last-500k split | ROC AUC |
| [Numerai v6](https://numer.ai/data) | stock-return ranking, regression | 3.6M rows, 2003-2016 | 101 (the "small" set) | 500 stocks × 100 weekly dates, 2017-2018; the first 5 are not scored, completing a 13-week embargo (95 scored dates) | mean per-date Spearman corr |

## Results

### Accuracy as the context grows (random samples)

![accuracy vs training rows](results/scaling_accuracy.png)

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

† HIGGS and NYC: the slower search (learning rate 0.03, up to 30,000 trees); Numerai: Numerai's example-model settings (table below). ✗ = did not complete on our machine (see runtime notes); – = beyond this model's limit (TabPFN-4: the account's 1.1M-row cap). CatBoost runs a light search at every size (see method notes); on Numerai that search is weak, and a CatBoost with Numerai's example settings ties TabPFN-4 (table below). Full table with timings: [`results/summary.md`](results/summary.md).

Numerai is the hardest case: below 300k rows the correlation is close to zero and not even monotonic (30k beats 100k), and the 1.1M context is the first to stand clearly apart (0.024, Sharpe 0.52 over 95 test weeks). Our light CatBoost search is a weak baseline here: on this very noisy target, early stopping at learning rate 0.1 kept only 3 to 74 trees. So we also ran CatBoost with the settings of Numerai's example model ([`example_model.ipynb`](https://github.com/numerai/example-scripts/blob/master/numerai/example_model.ipynb): LightGBM, learning rate 0.01, 2,000 trees, depth 5, 10% of features per tree), translated to CatBoost (`rsm=0.1` samples 10% of features at each split rather than per tree), fixed in advance and run once, on the CPU:

| Numerai rows | 10k | 30k | 100k | 300k | 1.1M | 3M | all 3.6M |
|---|---:|---:|---:|---:|---:|---:|---:|
| TabPFN-4 | −0.001 | 0.010 | 0.005 | 0.016 | **0.024** | – | – |
| CatBoost, Numerai example settings | 0.002 | 0.011 | 0.011 | 0.007 | 0.023 | 0.025 | **0.027** |

With a sensible tree model, Numerai is a tie. The per-week differences, TabPFN-4 at 1.1M minus this CatBoost at 1.1M (+0.002), 3M (−0.000) and all 3.6M rows (−0.002), all sit inside 95% bootstrap intervals of about ±0.010 over the 95 test weeks. The 60-day targets overlap from week to week, so even those intervals are optimistic. The rows beyond TabPFN-4's 1.1M cap are worth +0.004 to CatBoost here (interval +0.000 to +0.008): a borderline gain. On HIGGS the rows past 1.1M let CatBoost clearly overtake TabPFN-4 at its cap (finding 2); on Numerai the result is inconclusive.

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
| _CatBoost, all 5.8M trips, slower search_ | – | 3.71 / 9.82 | 4.05 / 10.42 |

In minutes, route-balancing helps CatBoost even more than TabPFN-4 (rare routes: −2.5 min in March, −2.7 min in April, against −1.5 and −1.7 for TabPFN-4; all trips: −0.13 and −0.15 min; every interval excludes zero). Four independent draws of each kind don't overlap: on April's rare routes route-balanced CatBoost scores 9.54-9.74 min, random 12.15-12.40; on all April trips 4.10-4.15 vs 4.24-4.26. On a log scale it looks slightly worse for CatBoost (RMSE 0.381 vs 0.375, MAE 0.281 vs 0.279 in March): it trades small relative errors on common trips for large savings in minutes on rare ones.

Route-balanced sampling and the 60-trip "rare" threshold were chosen on March; April was scored once, afterwards. Intervals are paired 95% bootstrap intervals over pickup days ([`results/nyc_comparisons.csv`](results/nyc_comparisons.csv)); HIGGS, Numerai and airport intervals are in [`results/other_comparisons.csv`](results/other_comparisons.csv).

### Full set vs sample: the airport cohort

The airport pickups are the one NYC slice small enough for TabPFN-4 to hold every training trip, so they are our direct full-set vs sample comparison (mean absolute error in minutes / RMSE of log duration; lower is better):

| context | rows | credits | wall-clock | March: min / log-RMSE | April: min / log-RMSE |
|---|---:|---:|---:|---|---|
| TabPFN-4, sample | 30,000 | 12,000 | 7 s | **6.20** / **0.265** | 7.21 / 0.295 |
| TabPFN-4, full set | 424,174 | 136,075 | 11 s | 6.31 / 0.268 | 7.33 / 0.299 |
| CatBoost (local GPU), full set | 424,174 | – | 67 s | 6.25 / 0.268 | **7.06** / **0.291** |

11× the credits bought nothing here: the 30k sample is slightly *better* than the full set in both months (−0.11 min in March, interval −0.23 to −0.001; −0.12 min in April, −0.19 to −0.05). CatBoost on the full set ties the 30k sample in March (+0.05, −0.19 to +0.25) and beats it in April (−0.15, −0.23 to −0.07). We read this as a dense problem with few distinct routes being covered by a small context, though this comparison alone cannot prove the cause. CatBoost, by contrast, keeps improving up to the full set (log-RMSE 0.279 at 30k, 0.272 at 100k, 0.268 at 424k in March).

### The rider's view

![share of rare-route ETAs off by more than 2, 5 and 10 minutes](results/nyc_rider.png)

Mean error hides what a rider feels: how often the ETA is badly wrong. On April's rare-route trips, route-balancing cuts the share of ETAs that miss by more than 2, 5 and 10 minutes at every threshold, against the 1.1M random context (−2.1, −5.4 and −3.8 points; every 95% day-bootstrap interval excludes zero, and the same holds in March). All three thresholds are shown; none was picked. Across all trips the contexts barely differ (23-24% of ETAs off by more than 5 min). Numbers: [`results/nyc_rider.csv`](results/nyc_rider.csv), intervals: [`results/nyc_rider_comparisons.csv`](results/nyc_rider_comparisons.csv).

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
| CatBoost, slower search (lr 0.03, one depth), full pool, RTX 5090 | 2,185 s | 1,635 s | |
| CatBoost, Numerai example settings, full pool, 16 CPU threads (fit + predict) | | | 162 s (3.6M) |

¹ HIGGS at 300k ran for 77 minutes with the GPU memory full and no progress before we stopped it; a Numerai 300k attempt (101 features) crashed the GPU driver (`CUDA error: unknown error`) and took the display down, so we did not repeat it. This is a Windows/WSL2 machine whose RTX 5090 (32 GB) also drives the display; a dedicated GPU server may well run both. TabPFN-3.5 at 100k takes 32-46 s on all three datasets.
² Measured while other jobs shared the machine; a re-run on an idle machine crashed the GPU driver, so this is the only timing we have.
³ Fast because early stopping kept only 29 trees; the Numerai-settings run with 2,000 trees is in the next row.

TabPFN-4 runs on Prior Labs' hosted GPUs; its wall-clock includes the upload and the network. Credits grow faster than the context (12k at ≤100k rows, ~62-72k at 300k, ~540-570k at 1.1M: 8.7× the credits for 3.7× the rows on NYC), which is why choosing 300k good rows instead of 1.1M random ones matters: it is the difference between ~80 and ~9 experiments per monthly 5M-credit allowance.

## Method notes

- **Fixed evaluation sets.** Every evaluation set has 50k rows and is shared by every model and size: one each for HIGGS and Numerai; for NYC and the airport cohort, one from March (used to choose the method) and one from April (confirmation only). NYC trains on January-February and tests on later months only; Numerai tests on 2017-2018 after a 13-week embargo, because its 60-day return targets overlap.
- **Nested samples.** The 100k random sample is inside the 300k sample, which is inside the 1.1M sample, so the curves show the effect of adding rows, not of drawing a new sample. Repeat seeds draw independent samples.
- **One estimator.** All TabPFN runs use `n_estimators=1` to fit the credit budget; the model's own random seed is fixed, and seeds vary only the sample.
- **Route-balanced sampling** (NYC): weighted sampling without replacement, weight = (trips on the row's pickup-dropoff route)^−½, so a route with 100× the trips gets 10× the rows. Uses only the training months.
- **Context cap.** This account caps TabPFN-4 at 1.1M training rows; the 10M-row regime the challenge mentions was out of reach. HIGGS is where it would matter most: TabPFN-4 is still improving at 1.1M, and CatBoost with all 10.5M events and a slower search passes it. The quote for a full 10M-row HIGGS context equals the 1.1M price; we cannot tell whether pricing flattens at about 1M rows or the quote is clamped to the account cap.
- **CatBoost baseline** (`scripts/run_gbdt_gpu.py`), tuned the same way at every size: hold out the latest 10% of the sample by time (NYC, Numerai; Numerai also purges the 13 weeks before it) or a random 10% (HIGGS); try depth 6, 8 and 10 at learning rate 0.1 with early stopping (100 rounds, at most 5,000 trees); refit the best depth and tree count on all n rows. Zones, weekday and vendor are native categorical features. On HIGGS the light search's 10M- and 10.5M-row runs (in `results/summary.md`) hit its 5,000-tree cap; the slower search below addresses that. Runs on the same RTX 5090, with CatBoost's GPU memory capped at 50%. Seeds 1-3 of the NYC 300k samples repeat this search on independent draws. **Slower search** (`--search slow`), fixed before running and run once each on the full NYC and HIGGS pools and on HIGGS at 1.1M: learning rate 0.03, up to 30,000 trees, 300 rounds of patience, at the depth the light search picked on validation (8 for NYC and HIGGS 1.1M, 10 for the full HIGGS pool). On NYC it stopped at 15,201 trees and changed nothing; at HIGGS 1.1M it stopped at 14,932 trees (AUC 0.8432); on the full HIGGS pool it used all 30,000. For Numerai we also ran the fixed example-model settings (`--preset numerai`), on the CPU because CatBoost's GPU build supports feature sampling (`rsm`) only for ranking losses.
- **What we did not do:** no hyperparameter search or feature engineering for TabPFN; for CatBoost, only the three configurations above (light search everywhere, the slower search and the Numerai settings where noted), each fixed before seeing test scores; the NYC features are only what is known at booking time. We did not run XGBoost or LightGBM, to keep the run time down.

## Reproduce

```bash
uv venv .venv && uv pip install -r requirements.txt && source .venv/bin/activate
bash scripts/download_data.sh            # ~5 GB of public raw data (HIGGS, NYC Jan-Apr 2024, Numerai v6)
python scripts/prepare_data.py           # -> data/proc/*.parquet (the report needs the test labels)
python scripts/make_report.py            # every table and figure from saved predictions: no GPU, no API calls, no credits
```

Every run appended one JSON line to [`results/runs.jsonl`](results/runs.jsonl) and saved its test predictions under `results/preds/`, which is why the last command needs no model. To rerun the experiments themselves:

```bash
python scripts/run_gbdt_gpu.py catboost nyc --eval nyc,nyc_apr       # CatBoost baseline (GPU), 10k to all 5.8M rows
python scripts/run_gbdt_gpu.py catboost nyc 300000 --strategy pair_balanced --seed 1 --eval nyc,nyc_apr   # an independent draw
python scripts/run_gbdt_gpu.py catboost numerai --device cpu --preset numerai   # Numerai example-model settings (CPU)
python scripts/run_gbdt_gpu.py catboost higgs 10500000 --search slow --depths 10  # slower search, ~36 min on the GPU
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
| `scripts/make_report.py`, `analyze_routes.py`, `nyc_story.py`, `significance.py` | tables, figures (incl. the rider's view) and every quoted interval, from saved predictions |
| `results/` | `runs.jsonl` (one line per run), predictions, figures, `summary.md` |
