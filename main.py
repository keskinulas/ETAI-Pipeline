"""
Entry point for the baseline predictive pipeline.

Run with:
    python main.py [config.yaml]

This orchestrates the full (deliberately simple) pipeline:
    load config -> load data -> clean -> deduplicate -> dev/test split
    -> cross-validate preprocessing + model on development data
    -> optional nested CV and Optuna tuning on development data
    -> out-of-fold evaluation -> final development refit -> save results
"""
from datetime import datetime
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
import joblib
from sklearn.model_selection import StratifiedKFold

from src.data import load_data
from src.preprocessing import (
    clean_dataset, drop_duplicate_rows, split_features_target,
    split_dev_test,
)
from src.model import build_pipeline
from src.tuning import tune_pipeline, nested_cross_validate, tuning_report
from src.evaluate import (
    build_scorers, cross_validate_pipeline, cv_report, oof_classification_report, fairness_report,
)
from src.results import save_run, save_scores
from src.predict import predict_new_data


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Run a configured predictive pipeline")
    parser.add_argument("config", nargs="?", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    with TemporaryDirectory(prefix="pipeline_cache_") as cache_dir:
        run_pipeline(config, cache_dir)


def run_pipeline(config, cache_dir):
    run = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    model_type = config["model"]["type"]

    df = load_data(config["data"]["path"])
    df_clean = clean_dataset(df, config["diagnostics"])

    df_clean = drop_duplicate_rows(df_clean, config["diagnostics"].get("id_column"))
    prep_cfg = config["preprocessing"]
    X, y, extras = split_features_target(
        df_clean, config["data"], prep_cfg.get("mnar_indicator_sources", [])
    )
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = split_dev_test(
        X, y, extras,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"],
    )

    selection_cfg = config.get("feature_selection", {})
    anomaly_cfg = config.get("anomaly")
    anomaly_method = (anomaly_cfg or {}).get("method", "none")
    pipe = build_pipeline(prep_cfg, config["model"], selection_cfg,
                          memory=cache_dir, anomaly_config=anomaly_cfg)
    cv_cfg = config["cv"]
    cv = StratifiedKFold(
        n_splits=cv_cfg["n_splits"],
        shuffle=cv_cfg["shuffle"],
        random_state=cv_cfg["random_state"] if cv_cfg["shuffle"] else None,
    )
    metrics = cv_cfg["metrics"]
    selection_metric = cv_cfg["selection_metric"]
    if selection_metric not in metrics:
        raise ValueError("cv.selection_metric must be included in cv.metrics")
    scorers = build_scorers(metrics)
    floor_pipeline = build_pipeline(prep_cfg, {"type": "dummy"})
    floor_scores, _ = cross_validate_pipeline(
        floor_pipeline, X_dev, y_dev, cv, {selection_metric: scorers[selection_metric]},
        selection_metric, n_jobs=cv_cfg.get("n_jobs", 1),
    )
    floor = floor_scores["validation"].mean()
    fold_scores, oof_proba = cross_validate_pipeline(
        pipe, X_dev, y_dev, cv, scorers, selection_metric, n_jobs=cv_cfg.get("n_jobs", 1)
    )
    print("Baseline (before tuning):")
    report = cv_report(fold_scores, metrics, selection_metric, "Baseline (before tuning)")
    print(report)
    untuned = fold_scores["validation"].mean()
    final_scores = fold_scores
    floor_text = f"No-model floor (dummy, same folds): {selection_metric} = {floor:.3f}"
    print(floor_text)
    report += "\n\n" + floor_text
    tuning_cfg = config.get("tuning", {})
    tuning_enabled = tuning_cfg.get("enabled", False)
    if tuning_enabled:
        search_spaces = tuning_cfg.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"No tuning search space configured for {model_type!r}. "
                             "Add tuning.search_spaces for this model or disable tuning.")
        search_space = dict(search_spaces[model_type])
        if selection_cfg.get("enabled", False):
            search_space.update(selection_cfg.get("search_space", {}))
        tuning_seed = tuning_cfg["random_state"]
        inner_cv = StratifiedKFold(n_splits=tuning_cfg["n_splits"], shuffle=True,
                                  random_state=tuning_seed)
        tuning_args = dict(search_space=search_space,
                           n_trials=tuning_cfg["n_trials"], random_state=tuning_seed,
                           n_jobs=cv_cfg.get("n_jobs", 1))
        nested_scores, oof_proba = nested_cross_validate(
            pipe, X_dev, y_dev, cv, inner_cv, scorers, selection_metric, **tuning_args
        )
        final_scores = nested_scores
        print("Tuned model (nested cross-validation):")
        nested_report = cv_report(nested_scores, metrics, selection_metric, "Tuned model (nested cross-validation)")
        print(nested_report)
        report += "\n\n" + nested_report
        pipe, study = tune_pipeline(pipe, X_dev, y_dev, inner_cv, scorers[selection_metric], **tuning_args)
        tuning_text = tuning_report(study, nested_scores, selection_metric)
        print(tuning_text)
        report += "\n\n" + tuning_text
    classification_text = oof_classification_report(y_dev, oof_proba)
    fairness_text = fairness_report(
        y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"],
    )
    print(classification_text)
    print(fairness_text)
    report += "\n\n" + classification_text + "\n" + fairness_text

    # CV evaluates fresh fold models; refit the recipe on all development rows for use.
    # The locked test set is neither scored nor used for model selection here.
    pipe.fit(X_dev, y_dev)
    model_path = Path(config.get("output", {}).get("model_path", "models/model.joblib"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    pipe.set_params(memory=None)
    joblib.dump(pipe, model_path)
    print(f"Fitted pipeline saved to {model_path}")
    report += f"\nFitted pipeline saved to {model_path}\n"
    selection_setting = "disabled"
    kept = pipe["prep"].get_feature_names_out()
    if "anomaly" in pipe.named_steps:
        kept = pipe["anomaly"].get_feature_names_out(kept)
    if "select" in pipe.named_steps:
        selector = pipe["select"]
        kept = kept[selector.get_support()]
        selection_setting = f"vote(min_votes={selector.min_votes})"
        features_text = f"Features kept: {len(kept)}/{selector.n_features_in_}: " + ", ".join(kept)
        print(features_text)
        report += "\n" + features_text + "\n"
    final_summary = (
        f"Final model refit on {len(X_dev)} development rows. "
        f"Locked test set: {len(X_test)} rows (not evaluated)."
    )
    print(final_summary)
    report += "\n" + final_summary + "\n"

    if config.get("prediction", {}).get("enabled", False):
        predictions = predict_new_data(pipe, config)
        prediction_text = f"Saved {len(predictions)} predictions to {config['prediction']['output_path']}"
        print(prediction_text)
        report += "\n" + prediction_text + "\n"

    results_dir = config.get("output", {}).get("results_dir", "results")
    row = {
        "run": run, "data": config["data"]["path"], "model": model_type,
        "feature_selection": selection_setting, "anomaly": anomaly_method,
        "tuned": tuning_enabled, "encoder": prep_cfg["encoder"], "scaler": prep_cfg["scaler"],
        "imputer": prep_cfg.get("imputation", {}).get("numeric_strategy", "median"),
        "params": str(config["model"].get("params")),
        "tuned_params": str(study.best_params) if tuning_enabled else "",
        "metric": selection_metric, "mean": final_scores["validation"].mean(),
        "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
        **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)},
        **{f"{metric}_mean": final_scores[metric].mean() for metric in metrics},
        **{f"{metric}_std": final_scores[metric].std(ddof=1) for metric in metrics},
        "features_kept": ", ".join(kept),
    }
    runs = save_scores(config.get("output", {}).get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "feature_selection", "anomaly", "encoder", "scaler", "imputer", "mean", "std", "untuned", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (same data and selection metric; best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"
    path = save_run(results_dir, run, config, report)
    print(f"Full results saved to {path}")
    return row


if __name__ == "__main__":
    main()
