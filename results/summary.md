# Results (value, wall-clock seconds)

### higgs (auc, higher is better)

| train rows | tabpfn-3.5-local-e1 | tabpfn-4-api-e1 | tabpfn-4-api-e1@boundary |
|---:|---:|---:|---:|
| 10k | 0.8140 (4s) | 0.8196 (6s) |  |
| 30k | 0.8261 (5s) | 0.8340 (11s) |  |
| 100k | 0.8359 (32s) | 0.8431 (8s) |  |
| 300k |  | 0.8500 (17s) | 0.8499 (15s) |
| 1.1M |  | 0.8577 (40s) |  |

### nyc (rmse, lower is better)

| train rows | tabpfn-3.5-local-e1 | tabpfn-4-api-e1 | tabpfn-4-api-e1@pair_balanced | tabpfn-4-api-e1@recent |
|---:|---:|---:|---:|---:|
| 10k | 0.4058 (4s) | 0.3935 (3s) |  |  |
| 30k | 0.3796 (7s) | 0.3769 (4s) |  |  |
| 100k | 0.3700 (33s) | 0.3681 (7s) |  |  |
| 300k | 0.3642 (243s) | 0.3628 (17s) | 0.3620 (8s) | 0.3788 (8s) |
| 1.1M |  | 0.3586 (30s) |  |  |

### numerai (corr, higher is better)

| train rows | tabpfn-3.5-local-e1 | tabpfn-4-api-e1 | tabpfn-4-api-e1@recent |
|---:|---:|---:|---:|
| 10k | -0.0159 (11s) | -0.0011 (4s) |  |
| 30k | -0.0070 (19s) | 0.0105 (5s) |  |
| 100k | 0.0010 (46s) | 0.0051 (36s) |  |
| 300k |  | 0.0164 (16s) | 0.0131 (14s) |
| 1.1M |  | 0.0244 (44s) |  |
