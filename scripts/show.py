"""Print results/runs.jsonl compactly."""
import json
from common import RESULTS
for l in (RESULTS / "runs.jsonl").read_text().splitlines():
    r = json.loads(l)
    m = {k: round(r[k], 4) for k in ("auc", "rmse", "corr", "corr_sharpe", "r2") if k in r}
    print(f"{r['dataset']:8s} {r['model']:24s} {r['n_train']:>9,} s{r.get('seed',0)} {m} t={r.get('fit_predict_s')}s gpu={r.get('peak_gpu_gb','')} cr={r.get('credits_charged','')}")
