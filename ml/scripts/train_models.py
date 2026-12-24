
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

from ml.src.feature_engineering.feature_selector import (
    FeatureSelector
)


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "ml/data/processed/featured_aqi.csv"
ARTIFACTS = ROOT / "ml/artifacts"
REPORTS = ROOT / "ml/reports"


def evaluate(y_true, y_pred):

    y_pred = np.clip(y_pred, 0, 500)

    return {
        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),
        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),
        "R2": float(
            r2_score(y_true, y_pred)
        )
    }


def get_models():

    return {

        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),

        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=10.0))
        ]),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
    }


def main():

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("AQI INTELLIGENCE - MODEL TRAINING")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)

    df["DATE"] = pd.to_datetime(df["DATE"])

    df = df.sort_values("DATE").reset_index(drop=True)

    X, y, features = FeatureSelector.select_features(df)

    n = len(df)

    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_val = X.iloc[train_end:val_end]
    y_val = y.iloc[train_end:val_end]

    X_test = X.iloc[val_end:]
    y_test = y.iloc[val_end:]

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    models = get_models()
    results = []

    # Persistence baseline
    baseline_pred = X_val["AQI_LAG_1"].values

    baseline_metrics = evaluate(
        y_val,
        baseline_pred
    )

    results.append({
        "Model": "Persistence Baseline",
        **baseline_metrics
    })

    print("\nPersistence Baseline:", baseline_metrics)

    # Train candidate models
    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_val)

        metrics = evaluate(
            y_val,
            predictions
        )

        results.append({
            "Model": name,
            **metrics
        })

        print(metrics)

    # Compare validation performance
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "MAE"
    ).reset_index(drop=True)

    results_df.to_csv(
        REPORTS / "model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["Model"]

    print("\nSelected model:", best_name)

    # Refit selected model on train + validation
    X_train_final = X.iloc[:val_end]
    y_train_final = y.iloc[:val_end]

    if best_name == "Persistence Baseline":

        best_model = None

        test_predictions = X_test[
            "AQI_LAG_1"
        ].values

    else:

        best_model = clone(models[best_name])

        best_model.fit(
            X_train_final,
            y_train_final
        )

        test_predictions = best_model.predict(
            X_test
        )

    test_predictions = np.clip(
        test_predictions, 0, 500
    )

    test_metrics = evaluate(
        y_test,
        test_predictions
    )

    baseline_test_metrics = evaluate(
        y_test,
        X_test["AQI_LAG_1"].values
    )

    print("\nFINAL TEST PERFORMANCE")
    print(test_metrics)

    print("\nTEST BASELINE PERFORMANCE")
    print(baseline_test_metrics)

    # Save model and feature information
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "features": features,
        "forecast_horizon_days": 1
    }

    joblib.dump(
        bundle,
        ARTIFACTS / "best_model.joblib"
    )

    metadata = {
        "model_name": best_name,
        "feature_count": len(features),
        "features": features,
        "forecast_horizon_days": 1,
        "training_start": str(
            df["DATE"].iloc[0].date()
        ),
        "training_end": str(
            df["DATE"].iloc[val_end - 1].date()
        ),
        "test_metrics": test_metrics,
        "baseline_test_metrics": baseline_test_metrics
    }

    with open(
        ARTIFACTS / "model_metadata.json",
        "w"
    ) as f:

        json.dump(metadata, f, indent=4)

    predictions_df = pd.DataFrame({
        "DATE": df["DATE"].iloc[val_end:].values,
        "ACTUAL_AQI": y_test.values,
        "PREDICTED_AQI": test_predictions
    })

    predictions_df.to_csv(
        REPORTS / "test_predictions.csv",
        index=False
    )

    print("\nModel saved successfully!")
    print("Training pipeline completed.")


if __name__ == "__main__":
    main()
