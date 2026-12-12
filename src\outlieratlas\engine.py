"""Local Outlier Factor novelty scoring with standard-library math."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class OutlierScore:
    score: float
    is_anomaly: bool


@dataclass(frozen=True)
class LOFModel:
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    reference_vectors: tuple[tuple[float, ...], ...]
    k_distances: tuple[float, ...]
    local_densities: tuple[float, ...]
    neighbors: int
    contamination: float
    threshold: float

    def score(self, row: Sequence[float]) -> OutlierScore:
        if len(row) != len(self.feature_names):
            raise ValueError("feature count does not match the fitted model")
        vector = tuple((float(value) - mean) / scale
                       for value, mean, scale in zip(row, self.means, self.scales, strict=True))
        if any(not math.isfinite(value) for value in vector):
            raise ValueError("features must be finite numbers")
        distances = sorted((_distance(vector, point), index)
                           for index, point in enumerate(self.reference_vectors))
        k_distance = distances[self.neighbors - 1][0]
        chosen = [(distance, index) for distance, index in distances
                  if distance <= k_distance + 1e-12]
        reachability = [max(self.k_distances[index], distance) for distance, index in chosen]
        query_density = 1.0 / max(sum(reachability) / len(reachability), 1e-12)
        lof = (sum(self.local_densities[index] for _, index in chosen) / len(chosen)) / query_density
        return OutlierScore(lof, lof > self.threshold)

    def to_json(self) -> str:
        return json.dumps({"format": "outlieratlas-lof-v1", **asdict(self)}, indent=2)

    @classmethod
    def from_json(cls, content: str) -> "LOFModel":
        data = json.loads(content)
        if data.pop("format", None) != "outlieratlas-lof-v1":
            raise ValueError("unsupported OutlierAtlas model format")
        for key in ("feature_names", "means", "scales", "k_distances", "local_densities"):
            data[key] = tuple(data[key])
        data["reference_vectors"] = tuple(tuple(row) for row in data["reference_vectors"])
        model = cls(**data)
        if (not model.reference_vectors or model.neighbors < 1
                or model.neighbors > len(model.reference_vectors)):
            raise ValueError("invalid reference set or neighbor count")
        if not (len(model.feature_names) == len(model.means) == len(model.scales)):
            raise ValueError("invalid feature dimensions")
        return model


def _distance(left: Sequence[float], right: Sequence[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


def _neighborhoods(vectors: Sequence[Sequence[float]], k: int):
    distances = [[(_distance(vectors[i], vectors[j]), j)
                  for j in range(len(vectors)) if i != j]
                 for i in range(len(vectors))]
    distances = [sorted(row) for row in distances]
    kdist = [row[k - 1][0] for row in distances]
    neighborhoods = [[j for distance, j in row if distance <= kdist[i] + 1e-12]
                     for i, row in enumerate(distances)]
    return kdist, neighborhoods


def fit(rows: Sequence[Sequence[float]], feature_names: Sequence[str], *,
        neighbors: int = 5, contamination: float = 0.05) -> LOFModel:
    if len(rows) < 3 or not feature_names:
        raise ValueError("at least three rows and one feature are required")
    if neighbors < 1 or not 0 <= contamination < 1:
        raise ValueError("neighbors must be positive and contamination must be in [0, 1)")
    width = len(feature_names)
    values = [[float(value) for value in row] for row in rows]
    if any(len(row) != width for row in values):
        raise ValueError("every row must match the feature count")
    if any(not math.isfinite(value) for row in values for value in row):
        raise ValueError("features must be finite numbers")
    n = len(values)
    k = min(neighbors, n - 1)
    means = [sum(row[j] for row in values) / n for j in range(width)]
    scales = [math.sqrt(sum((row[j] - means[j]) ** 2 for row in values) / n)
              for j in range(width)]
    scales = [scale if scale > 1e-12 else 1.0 for scale in scales]
    vectors = [[(row[j] - means[j]) / scales[j] for j in range(width)] for row in values]
    kdist, neighborhoods = _neighborhoods(vectors, k)
    densities = []
    for i, neighborhood in enumerate(neighborhoods):
        reach = [max(kdist[j], _distance(vectors[i], vectors[j])) for j in neighborhood]
        densities.append(1.0 / max(sum(reach) / len(reach), 1e-12))
    lof_scores = [sum(densities[j] for j in neighborhood) / len(neighborhood) / densities[i]
                  for i, neighborhood in enumerate(neighborhoods)]
    ordered = sorted(lof_scores)
    index = max(0, min(n - 1, math.ceil((1 - contamination) * n) - 1))
    threshold = ordered[index]
    return LOFModel(tuple(feature_names), tuple(means), tuple(scales),
                    tuple(tuple(row) for row in vectors), tuple(kdist), tuple(densities),
                    k, contamination, threshold)


def read_numeric_csv(path: str | Path, feature_names: Sequence[str] | None = None):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        names = tuple(feature_names or (reader.fieldnames or ()))
        missing = set(names) - set(reader.fieldnames or ())
        if not names or missing:
            raise ValueError(f"missing numeric feature columns: {', '.join(sorted(missing))}")
        rows = []
        for line, row in enumerate(reader, start=2):
            try:
                rows.append([float(row[name]) for name in names])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid numeric value on CSV line {line}") from exc
    return rows, names
