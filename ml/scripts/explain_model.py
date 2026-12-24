
from pathlib import Path

import json
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS = ROOT / "ml/artifacts"
REPORTS = ROOT / "ml/reports"
FIGURES = REPORTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 60)
    print("AQI INTELLIGENCE - EXPLAINABLE AI")
    print("=" * 60)

    # Load trained model
    bundle = joblib.load(
        ARTIFACTS / "best_model.joblib"
    )

    model = bundle["model"]
    features = bundle["features"]
    model_name = bundle["model_name"]

    print("Model:", model_name)

    if model_name != "Random Forest":

        raise ValueError(
            "This script expects the Random Forest model"
        )

    # Load engineered dataset
    df = pd.read_csv(
        ROOT / "ml/data/processed/featured_aqi.csv"
    )

    df["DATE"] = pd.to_datetime(df["DATE"])

    df = df.sort_values("DATE").reset_index(drop=True)

    X = df[features]

    # Use the held-out test dataset
    test_start = int(len(df) * 0.85)

    X_test = X.iloc[test_start:]

    print("Test observations:", len(X_test))

    # Create SHAP explainer
    print("\nCreating TreeExplainer...")

    explainer = shap.TreeExplainer(model)

    # Calculate SHAP values
    print("Calculating SHAP values...")

    shap_values = explainer(X_test)

    # Global feature importance
    importance = pd.DataFrame({

        "feature": features,

        "importance": np.abs(
            shap_values.values
        ).mean(axis=0)

    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    importance.to_csv(
        REPORTS / "shap_feature_importance.csv",
        index=False
    )

    print("\nTOP 15 IMPORTANT FEATURES")

    print(
        importance.head(15).to_string(index=False)
    )

    # SHAP feature importance graph
    shap.plots.bar(
        shap_values,
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # SHAP beeswarm graph
    shap.plots.beeswarm(
        shap_values,
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "shap_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Explain the last test observation
    sample = X_test.iloc[[-1]]

    sample_shap = explainer(sample)

    raw_prediction = float(
        model.predict(sample)[0]
    )

    prediction = float(
        np.clip(raw_prediction, 0, 500)
    )

    actual = float(df.iloc[-1]["AQI"])

    base_value = float(
        np.asarray(
            sample_shap.base_values
        ).reshape(-1)[0]
    )

    contributions = []

    for feature, value, contribution in zip(
        features,
        sample.iloc[0].values,
        sample_shap.values[0]
    ):

        contributions.append({

            "feature": feature,

            "value": float(value),

            "contribution": float(contribution)

        })

    contributions.sort(
        key=lambda x: abs(x["contribution"]),
        reverse=True
    )

    explanation = {

        "date": str(df.iloc[-1]["DATE"].date()),

        "model": model_name,

        "actual_aqi": actual,

        "predicted_aqi": prediction,

        "raw_prediction": raw_prediction,

        "base_value": base_value,

        "top_contributions": contributions[:10],

        "all_contributions": contributions

    }

    with open(
        REPORTS / "sample_explanation.json",
        "w"
    ) as f:

        json.dump(explanation, f, indent=4)

    # Local prediction explanation
    shap.plots.waterfall(
        sample_shap[0],
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "shap_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSAMPLE PREDICTION")

    print("Date:", explanation["date"])

    print(f"Actual AQI: {actual:.2f}")

    print(f"Predicted AQI: {prediction:.2f}")

    print(f"Base AQI: {base_value:.2f}")

    print("\nTOP CONTRIBUTING FEATURES")

    for item in contributions[:10]:

        print(
            f"{item['feature']}: "
            f"{item['contribution']:+.2f}"
        )

    print("\nSHAP explanations generated successfully!")


if __name__ == "__main__":
    main()
