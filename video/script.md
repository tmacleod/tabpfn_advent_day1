# Day 1 video: first-draft script (superseded)

The rendered video uses the dialogue in [`lines.json`](lines.json) (voiced by `tts.py`, animated by
`explainer.py`, muxed by `assemble.py`); its numbers come from `results/` via `screen_numbers.py`.
This earlier narrated draft is kept for reference only.

Every number below is in the README. Visuals are the existing figures in `results/`, so the
video can be cut from screenshots alone; the animation ideas are optional upgrades.

| time | on screen | voice-over |
|---|---|---|
| 0:00 | Title card: "Which rows should you put in the context?" over a NYC street map / taxi | You book a yellow cab in New York. How long will the ride take? That's a tabular prediction problem, and TabPFN-4 can learn it from examples, with no training loop, just a context of past trips. |
| 0:15 | Text: "5.8M trips (Jan–Feb 2024) vs a 1.1M-row context" | We have 5.8 million trips from January and February. My account lets TabPFN-4 hold 1.1 million rows at once. So the real question for this challenge is: when the data is bigger than the context, which rows do you put in? |
| 0:35 | `nyc_routes.png` | First, what do extra rows buy? On taxi data, almost all the gain from more rows lands on rare routes, the trips the model has hardly seen. From 100k to 1.1M rows, rare-route error falls 16 percent; on the busiest routes, under 1 percent. |
| 0:55 | `nyc_hero.png` (dots appear one by one) | That suggests a better idea than "more rows": choose them. I sampled each pickup-to-dropoff route in proportion to the square root of its popularity, so rare routes get covered. 300 thousand route-balanced trips beat 1.1 million random ones, on April trips the model never saw while I designed the method. And they cost one ninth of the API credits. |
| 1:20 | `nyc_rider.png`, highlight the 10-minute panel | For a rider on a rare route, that means the ETA is off by more than ten minutes on 25 percent of trips instead of 29. Four independent samples of each kind give the same answer, so it's not luck. |
| 1:40 | Airport table (screenshot) | Extra rows don't always help. Airport pickups are a simple, dense problem: 30 thousand trips do as well as all 424 thousand, for one eleventh of the credits. |
| 1:55 | `scaling_accuracy.png`, point at each panel | I also checked HIGGS physics data and Numerai stock data, against TabPFN-3.5 and CatBoost. TabPFN-4 beats TabPFN-3.5 at every size I ran both. Against CatBoost given all the data, it's a win on taxis, a tie on Numerai, and a loss on HIGGS, where CatBoost, given all 10.5 million events and a long training run, passes TabPFN-4 at its cap. At equal rows, TabPFN-4 is far ahead there. |
| 2:25 | Text: "1.1M rows in under a minute · one command rebuilds every figure" | TabPFN-4 handles 1.1 million rows in under a minute on Prior Labs' servers. HIGGS is exactly where a 10-million-row context should pay off, and that's the experiment I'd run next. |
| 2:40 | Repo URL + `python scripts/make_report.py` | Everything rebuilds from saved predictions with one command. Link in the description. Thanks for watching. |

## Recording notes

- Read it once out loud and cut anything that trips you up; keep the numbers, drop adjectives.
- Screen-record the README on GitHub (or the PNGs full-screen) and zoom into each figure as it is mentioned.
- 1080p, 16:9; add captions (YouTube auto-captions, or the SRT from a TTS pipeline).
