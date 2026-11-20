"""Predict new rows with the pipeline saved by main.py, without training."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.predict import predict


def main():
    parser = argparse.ArgumentParser(description="Predict a CSV with the model saved by main.py.")
    parser.add_argument("input", help="CSV to predict (no target needed)")
    parser.add_argument("output", nargs="?", default="predictions.csv")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    with open(args.config) as stream:
        config = yaml.safe_load(stream)
    pipeline = joblib.load(config["output"]["model_path"])
    predictions = predict(pd.read_csv(args.input), pipeline, config)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"{len(predictions)} rows predicted -> {args.output}")


if __name__ == "__main__":
    main()
