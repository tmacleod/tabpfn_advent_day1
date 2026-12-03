#!/usr/bin/env bash
# Download the three public raw datasets into data/ (≈5 GB). Nothing here is redistributed.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/higgs data/nyc data/numerai

# UCI HIGGS (11M rows): https://archive.ics.uci.edu/dataset/280/higgs
[ -f data/higgs/HIGGS.csv.gz ] || curl -L -o data/higgs/HIGGS.csv.gz \
  https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz

# NYC TLC yellow taxi trips, Jan–Apr 2024 (April = untouched confirmation test month): https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
for m in 01 02 03 04; do
  f=data/nyc/yellow_tripdata_2024-$m.parquet
  [ -f "$f" ] || curl -L -o "$f" https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-$m.parquet
done

# Numerai v6.0 training data (public, no account needed): https://numer.ai/data
python - <<'EOF'
import os, numerapi
n = numerapi.NumerAPI()
for f in ["features.json", "train.parquet"]:
    out = f"data/numerai/{f}"
    if not os.path.exists(out):
        n.download_dataset(f"v6.0/{f}", out)
EOF
