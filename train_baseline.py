"""Reproducible chronological regression baseline for Seoul Bike Sharing data.

The original notebook is preserved. Supply a CSV using its original column names,
including Date and Rented Bike Count. The test partition contains later dates.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Rented Bike Count"


def prepare(frame):
    frame = frame.copy()
    frame.columns = frame.columns.str.strip()
    if TARGET not in frame or "Date" not in frame:
        raise ValueError("CSV must contain Date and Rented Bike Count.")
    frame["Date"] = pd.to_datetime(frame["Date"], dayfirst=True, errors="coerce")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    keep = frame["Date"].notna() & frame[TARGET].notna() & np.isfinite(frame[TARGET]) & (frame[TARGET] >= 0)
    frame = frame.loc[keep].sort_values("Date").reset_index(drop=True)
    if frame.empty:
        raise ValueError("No valid rows after date and target validation.")
    frame["Month"] = frame["Date"].dt.month
    frame["Weekday"] = frame["Date"].dt.dayofweek
    frame["Day"] = frame["Date"].dt.day
    return frame


def evaluate(frame, test_fraction=0.2):
    if not 0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be between 0 and 0.5.")
    frame = prepare(frame)
    dates = frame["Date"].drop_duplicates()
    if len(dates) < 5:
        raise ValueError("At least five different dates are needed.")
    cut = max(1, min(len(dates) - 1, int(len(dates) * (1 - test_fraction))))
    cutoff = dates.iloc[cut]
    train = frame[frame["Date"] < cutoff]
    test = frame[frame["Date"] >= cutoff]
    if len(test) < 2:
        raise ValueError("The chronological test partition needs at least two rows.")
    X_train = train.drop(columns=["Date", TARGET])
    X_test = test.drop(columns=["Date", TARGET])
    y_train, y_test = train[TARGET], test[TARGET]
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X_train.columns if c not in numeric]
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    ridge = Pipeline([("preprocess", pre), ("ridge", Ridge(alpha=1.0, solver="lsqr"))])
    dummy = DummyRegressor(strategy="mean")
    dummy.fit(X_train, y_train)
    ridge.fit(X_train, y_train)

    def scores(pred):
        return {
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2": float(r2_score(y_test, pred)),
        }

    return {"train_rows": len(train), "test_rows": len(test),
            "train_last_date": str(train["Date"].max().date()),
            "test_first_date": str(test["Date"].min().date()),
            "mean_baseline": scores(dummy.predict(X_test)),
            "ridge": scores(ridge.predict(X_test))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--encoding", default="latin1")
    parser.add_argument("--out", type=Path, default=Path("metrics.json"))
    args = parser.parse_args()
    try:
        frame = pd.read_csv(args.csv, encoding=args.encoding)
        result = evaluate(frame)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
