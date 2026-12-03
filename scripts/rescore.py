"""Recompute every run's metrics from its saved test predictions (no model calls, no credits).

Use after a change to scoring (e.g. the Numerai 13-week embargo). Rewrites
results/runs.jsonl in place; run-level fields other than the metrics are kept.

Usage: python scripts/rescore.py [--drop-model PREFIX ...]
"""
import json
import sys

import numpy as np

from common import RESULTS, load_test, score

if __name__ == "__main__":
    drop = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = RESULTS / "runs.jsonl"
    tests = {}
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if any(r["model"].startswith(p) for p in drop):
            (RESULTS / r["preds_file"]).unlink(missing_ok=True)
            print("dropped", r["dataset"], r["model"], r["n_train"])
            continue
        if r["dataset"] not in tests:
            tests[r["dataset"]] = load_test(r["dataset"])
        _, y, dates = tests[r["dataset"]]
        pred = np.load(RESULTS / r["preds_file"]).astype(np.float64)
        r.update(score(r["dataset"], y, pred, dates))
        out.append(json.dumps(r))
    path.write_text("\n".join(out) + "\n")
    print(f"rescored {len(out)} runs")
