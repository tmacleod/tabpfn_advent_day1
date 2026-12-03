"""Export every number the video shows on screen from the saved results (project venv).

Usage: .venv/bin/python video/screen_numbers.py   -> video/build/numbers.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import common  # noqa: E402

R = ROOT / "results"


def main() -> None:
    runs = [json.loads(line) for line in (R / "runs.jsonl").read_text().splitlines()]

    def credits(ds, model, n):
        return next(r["credits_charged"] for r in runs if r["dataset"] == ds and r["model"] == model
                    and r["n_train"] == n and r.get("seed", 0) == 0)
    rider = pd.read_csv(R / "nyc_rider.csv").set_index(["month", "run", "scope"])
    minutes = pd.read_csv(R / "nyc_minutes.csv").set_index(["month", "run"])
    air = {}
    for ds, month in (("nyc_air", "March"), ("nyc_air_apr", "April")):
        _, y, _ = common.load_test(ds)
        for n in (30_000, 424_174):
            p = np.load(R / "preds" / f"{ds}_tabpfn-4-api-e1_{n}_s0.npy")
            air[f"{month}_{n}"] = float(np.mean(np.abs(np.exp(p) - np.exp(y))) / 60)
    out = {
        "pool_trips": common.train_pool_size("nyc"),
        "credits_300k": credits("nyc", "tabpfn-4-api-e1", 300_000),
        "credits_1100k": credits("nyc", "tabpfn-4-api-e1", 1_100_000),
        "credits_air_30k": credits("nyc_air", "tabpfn-4-api-e1", 30_000),
        "credits_air_full": credits("nyc_air", "tabpfn-4-api-e1", 424_174),
        "rider_gt10_random_1100k": float(rider.loc[("April", "1.1M random", "rare"), "off_gt_10min"]),
        "rider_gt10_balanced_300k": float(rider.loc[("April", "300k route-balanced", "rare"), "off_gt_10min"]),
        "apr_rare_balanced": float(minutes.loc[("April", "300k route-balanced"), "mae_rare_min"]),
        "apr_rare_random_1100k": float(minutes.loc[("April", "1.1M random"), "mae_rare_min"]),
        "air_min": air,
    }
    (ROOT / "video" / "build").mkdir(parents=True, exist_ok=True)
    (ROOT / "video" / "build" / "numbers.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
