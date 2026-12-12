# OutlierAtlas

OutlierAtlas is an unsupervised anomaly scoring tool for numeric CSV data. It implements Local Outlier Factor (LOF), saves a standardized reference set as JSON, and scores new rows by how sparse their local neighborhood is compared with nearby reference points.

## Features

- LOF novelty scoring with configurable neighbor count.
- Standard scaling learned from the reference dataset.
- A contamination quantile threshold learned at fit time.
- Per-row score and anomaly flag in JSON output.
- Pure Python standard-library implementation.

## Quick start

Python 3.11 or newer is required.

```console
python -m pip install .
outlieratlas train examples/observations.csv --neighbors 3 --contamination 0.15 --model sensors.json
outlieratlas score sensors.json examples/observations.csv
```

CSV columns are treated as numeric features. To score a new CSV, keep the same feature names; extra columns are ignored.

## Interpreting scores

LOF compares local reachability density with neighboring densities. Scores near 1 indicate density similar to nearby observations; higher values indicate lower local density. The anomaly threshold is a quantile of the training scores, and rows must score strictly above it to be flagged. Tied scores can make the actual flagged fraction smaller than the configured contamination.

## Layout and tests

```text
src/outlieratlas/   LOF model, CSV utilities, and CLI
tests/              standard-library unit tests
examples/           small sensor-like dataset
docs/               design and known limits
```

```console
python -m unittest discover -s tests -v
```

See [design](docs/design.md) and [known limits](docs/limits.md). LOF is a review aid, not a decision by itself.
