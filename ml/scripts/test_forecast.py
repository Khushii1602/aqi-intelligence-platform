
from pathlib import Path

import json
import pandas as pd

from ml.src.forecasting.forecast_engine import (
    ForecastEngine
)


ROOT = Path(__file__).resolve().parents[2]


def main():

    print("=" * 60)
    print("AQI INTELLIGENCE - FORECAST ENGINE")
    print("=" * 60)

    history = pd.read_csv(

        ROOT / "ml/data/processed/cleaned_aqi.csv"

    )

    history["DATE"] = pd.to_datetime(
        history["DATE"]
    )

    history = history.sort_values(
        "DATE"
    ).reset_index(drop=True)

    engine = ForecastEngine()

    # Verify inference against known test prediction
    historical_result = engine.predict(
        history.iloc[:-1],
        explain=False
    )

    expected = pd.read_csv(
        ROOT / "ml/reports/test_predictions.csv"
    ).iloc[-1]["PREDICTED_AQI"]

    assert abs(
        historical_result["predicted_aqi"]
        - expected
    ) < 0.02, "Training/inference mismatch"

    print("\nHistorical consistency test passed!")

    print(
        "Expected prediction:",
        round(expected, 2)
    )

    print(
        "Engine prediction:",
        historical_result["predicted_aqi"]
    )

    # Forecast the day after the dataset ends
    result = engine.predict(history)

    print("\nNEW FORECAST")

    print("Date:", result["forecast_date"])
    print("Model:", result["model"])
    print("Predicted AQI:", result["predicted_aqi"])
    print("Category:", result["category"])
    print("Features:", result["feature_count"])

    print("\nTOP CONTRIBUTING FEATURES")

    explanation = result.get("explanation")

    if explanation:

        for item in explanation["top_contributions"]:

            print(
                f"{item['feature']}: "
                f"{item['contribution']:+.2f}"
            )

    output_path = (
        ROOT / "ml/reports/latest_forecast.json"
    )

    with open(output_path, "w") as f:

        json.dump(result, f, indent=4)

    print("\nForecast saved successfully!")
    print("Forecast engine working successfully!")


if __name__ == "__main__":
    main()
