"""Reproduce the Week 12 Beijing PM2.5 time-dependence experiments."""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


HORIZON = 7
GAP = pd.Timedelta(days=HORIZON)
THRESHOLD = 150
NUMERIC = ["pm25", "dewp", "temp", "pres", "wind", "rain"]
WEATHER = NUMERIC[1:]
CATEGORICAL = ["wind_dir"]


def load_daily_data(path):
    hourly = pd.read_csv(path)
    hourly["date"] = pd.to_datetime(hourly[["year", "month", "day"]])
    by_day = hourly.groupby("date", sort=True)
    daily = by_day.agg(
        pm25=("pm2.5", "mean"),
        dewp=("DEWP", "mean"),
        temp=("TEMP", "mean"),
        pres=("PRES", "mean"),
        wind=("Iws", "mean"),
        rain=("Ir", "sum"),
        wind_dir=("cbwd", lambda values: values.mode().iloc[0]),
    ).asfreq("D")
    daily.loc[by_day["pm2.5"].count().reindex(daily.index, fill_value=0) < 18, "pm25"] = np.nan

    future = pd.concat([daily["pm25"].shift(-day) for day in range(1, HORIZON + 1)], axis=1)
    positive = future.gt(THRESHOLD).any(axis=1)
    # A single observed exceedance establishes a positive. A negative needs all seven days.
    known = positive | future.notna().all(axis=1)
    daily["target"] = positive.astype(int).where(known)
    return daily.iloc[:-HORIZON]


def date_splits(dates, gap=GAP, n_splits=5):
    """Split by calendar date, keeping observations from the same date together."""
    dates = pd.DatetimeIndex(dates).normalize()
    blocks = np.array_split(dates.unique().sort_values().to_numpy(), n_splits + 1)
    for block in blocks[1:]:
        start, end = pd.Timestamp(block[0]), pd.Timestamp(block[-1])
        train = np.flatnonzero(dates < start - gap)
        validation = np.flatnonzero((dates >= start) & (dates <= end))
        yield train, validation


def build_pipeline(numeric):
    preprocessor = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    )
    return make_pipeline(preprocessor, LogisticRegression(max_iter=1000))


def score(data, numeric, cv):
    return cross_val_score(
        build_pipeline(numeric), data[numeric + CATEGORICAL], data["target"],
        cv=cv, scoring="roc_auc", error_score="raise",
    ).mean()


def monthly_score(data, months, retrain):
    probabilities, targets = [], []
    features = NUMERIC + CATEGORICAL
    for i, month in enumerate(months):
        if i == 0 or retrain:
            train = data.loc[data.index < month.start_time - GAP]
            model = build_pipeline(NUMERIC).fit(train[features], train["target"])
        validation = data.loc[data.index.to_period("M") == month]
        probabilities.extend(model.predict_proba(validation[features])[:, 1])
        targets.extend(validation["target"])
    return roc_auc_score(targets, probabilities)


def main():
    daily = load_daily_data("data/beijing_pm25_hourly.csv")
    months = pd.period_range(end=daily.index[-1].to_period("M") - 1, periods=12, freq="M")
    history = daily.loc[daily.index < months[0].start_time].copy()
    pm25 = history["pm25"]
    history["ffill"] = pm25.ffill()
    history["expanding_median"] = pm25.fillna(pm25.shift(1).expanding().median())
    history["past_window"] = pm25.shift(1).rolling(7, min_periods=1).mean()
    # These two features are deliberately leaky controls for the comparison.
    history["interpolation"] = pm25.interpolate()
    history["centered_window"] = pm25.rolling(7, center=True, min_periods=1).mean()

    dev = history.loc[history.index < months[0].start_time - GAP].dropna(subset=["target"])
    cv = list(date_splits(dev.index))
    print(f"Development days: {len(dev)} | Daily rows with unknown target: {daily['target'].isna().sum()}")

    experiments = [
        ("Chronological baseline, 7-day gap", NUMERIC, cv),
        ("Shuffled (leaky)", NUMERIC, KFold(n_splits=5, shuffle=True, random_state=0)),
        ("Chronological, no gap (leaky)", NUMERIC, list(date_splits(dev.index, gap=pd.Timedelta(0)))),
        ("Forward fill", WEATHER + ["ffill"], cv),
        ("Expanding median", WEATHER + ["expanding_median"], cv),
        ("Interpolation (leaky)", WEATHER + ["interpolation"], cv),
        ("Past-only 7-day window", NUMERIC + ["past_window"], cv),
        ("Centered 7-day window (leaky)", NUMERIC + ["centered_window"], cv),
    ]
    for name, features, folds in experiments:
        print(f"{name}: {score(dev, features, folds):.4f}")

    labeled = daily.dropna(subset=["target"])
    print(f"Monthly evaluation ({months[0]} to {months[-1]})")
    print(f"Train once: {monthly_score(labeled, months, retrain=False):.4f}")
    print(f"Retrain monthly: {monthly_score(labeled, months, retrain=True):.4f}")


if __name__ == "__main__":
    main()
