"""Week 10 required comparison: python compare_imputers.py [config.yaml]."""
import argparse
import copy
import json
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from main import load_config, run_pipeline
from src.evaluate import corrected_paired_test


def main():
    parser = argparse.ArgumentParser(description="Compare four numeric imputers on identical development folds")
    parser.add_argument("config", nargs="?", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(config.get("output", {}).get("results_dir", "results")) / "week10"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for strategy in ("median", "knn", "iterative", "random_forest"):
        candidate = copy.deepcopy(config)
        candidate["tuning"]["enabled"] = False
        candidate["preprocessing"]["imputation"]["numeric_strategy"] = strategy
        candidate["output"]["model_path"] = str(Path("models") / f"week10_{strategy}.joblib")
        if "prediction" in candidate:
            candidate["prediction"]["enabled"] = False
        print(f"Starting {strategy} (tuning off, same development folds)", flush=True)
        with TemporaryDirectory(prefix="imputer_cache_") as cache:
            with (output / f"{strategy}.log").open("w") as log, redirect_stdout(log):
                row = run_pipeline(candidate, cache)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output / "scoreboard.csv", index=False)
        print(f"Finished {strategy}: {row['mean']:.6f} +/- {row['std']:.6f}", flush=True)
    folds = [f"fold_{i}" for i in range(1, config["cv"]["n_splits"] + 1)]
    results = []
    for a, b in combinations(rows, 2):
        result = corrected_paired_test(
            [a[f] for f in folds], [b[f] for f in folds],
            test_train_ratio=1 / (config["cv"]["n_splits"] - 1),
        )
        result.update(imputer_a=a["imputer"], imputer_b=b["imputer"],
                      run_a=a["run"], run_b=b["run"], difference="a - b")
        results.append(result)
    artifact = {"metric": config["cv"]["selection_metric"], "tuning": False,
                "n_splits": config["cv"]["n_splits"], "comparisons": results}
    (output / "comparison.json").write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
