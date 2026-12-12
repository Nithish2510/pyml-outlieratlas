"""Command-line interface for OutlierAtlas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .engine import LOFModel, fit, read_numeric_csv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="outlieratlas", description="Find locally unusual numeric rows.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit a reference set and anomaly threshold")
    train.add_argument("csv")
    train.add_argument("--model", default="outlieratlas-model.json")
    train.add_argument("--neighbors", type=int, default=5)
    train.add_argument("--contamination", type=float, default=0.05)
    score = commands.add_parser("score", help="score rows against a saved reference set")
    score.add_argument("model")
    score.add_argument("csv")
    args = parser.parse_args(argv)
    try:
        if args.command == "train":
            rows, names = read_numeric_csv(args.csv)
            model = fit(rows, names, neighbors=args.neighbors, contamination=args.contamination)
            Path(args.model).write_text(model.to_json(), encoding="utf-8")
            print(json.dumps({"model": args.model, "reference_rows": len(rows),
                              "features": names, "threshold": model.threshold}, indent=2))
        else:
            model = LOFModel.from_json(Path(args.model).read_text(encoding="utf-8"))
            rows, _ = read_numeric_csv(args.csv, model.feature_names)
            print(json.dumps([{"row": i + 1, **model.score(row).__dict__}
                              for i, row in enumerate(rows)], indent=2))
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.exit(2, f"outlieratlas: error: {exc}\n")
