"""Row-preserving inference with the development-refitted recipe."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_data
from src.preprocessing import clean_dataset, split_features_target


def predict(raw, pipeline, config):
    """Predict every input row with fitted steps; never refit or deduplicate."""
    id_column = config["diagnostics"]["id_column"]
    # Preserve identifiers and order, including repeated IDs/rows. Never deduplicate here.
    identifiers = raw[id_column].copy()
    clean = clean_dataset(raw, config["diagnostics"])
    X, _, _ = split_features_target(
        clean, config["data"], config["preprocessing"].get("mnar_indicator_sources", [])
    )
    classes = np.asarray(pipeline.classes_)
    positive = np.flatnonzero(classes == 1)
    if set(classes.tolist()) != {0, 1}:
        raise ValueError("Prediction export requires binary labels 0 and 1")
    probabilities = pipeline.predict_proba(X)[:, positive[0]]
    result = pd.DataFrame({
        id_column: identifiers.to_numpy(),
        "probability": probabilities,
        "prediction": (probabilities >= 0.5).astype(int),
    })
    if len(result) != len(raw):
        raise ValueError("Prediction export must preserve every input row")
    return result


def predict_new_data(pipeline, config):
    settings = config["prediction"]
    raw = load_data(settings["path"])
    result = predict(raw, pipeline, config)
    destination = Path(settings["output_path"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination, index=False)
    return result
