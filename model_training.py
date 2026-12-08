import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def train_model(df):

    print("\nStarting Model Training...")

    target = "FATALS"

    features = [
        "MONTH",
        "DAY",
        "HOUR",
        "DAY_WEEK",
        "VE_TOTAL",
        "PEDS",
        "PERMVIT",
        "PERNOTMVIT",
        "DRUNK_DR"
    ]

    available_features = [
        col for col in features
        if col in df.columns
    ]

    if target not in df.columns:

        print("Target column unavailable.")

        return None

    if len(available_features) < 2:

        print("Insufficient model features.")

        return None

    model_df = df[
        available_features + [target]
    ].copy()

    for col in model_df.columns:

        model_df[col] = pd.to_numeric(
            model_df[col],
            errors="coerce"
        )

    model_df = model_df.dropna()

    X = model_df[
        available_features
    ]

    y = model_df[target]

    if len(model_df) < 30:

        print("Insufficient training records.")

        return None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = mean_squared_error(
        y_test,
        predictions
    ) ** 0.5

    r2 = r2_score(
        y_test,
        predictions
    )

    joblib.dump(
        model,
        MODEL_DIR / "fatality_count_model.pkl"
    )

    print("\nModel Evaluation")

    print("MAE:", round(mae, 3))

    print("RMSE:", round(rmse, 3))

    print("R2 Score:", round(r2, 3))

    print("\nModel Saved Successfully!")

    return model