
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


ROOT = Path(__file__).resolve().parents[3]


class ForecastEngine:

    POLLUTANTS = [
        "PM2.5",
        "PM10",
        "NO2",
        "SO2",
        "CO",
        "O3",
        "AQI"
    ]

    def __init__(self):

        model_path = (
            ROOT / "ml/artifacts/best_model.joblib"
        )

        bundle = joblib.load(model_path)

        self.model = bundle["model"]
        self.model_name = bundle["model_name"]
        self.features = bundle["features"]

        self.explainer = None

        if self.model_name == "Random Forest":

            self.explainer = shap.TreeExplainer(
                self.model
            )

    @staticmethod
    def get_category(aqi):

        if aqi <= 50:
            return "Good"

        elif aqi <= 100:
            return "Satisfactory"

        elif aqi <= 200:
            return "Moderate"

        elif aqi <= 300:
            return "Poor"

        elif aqi <= 400:
            return "Very Poor"

        return "Severe"

    def prepare_features(self, history):

        history = history.copy()

        required = ["DATE"] + self.POLLUTANTS

        missing = [
            col for col in required
            if col not in history.columns
        ]

        if missing:

            raise ValueError(
                f"Missing columns: {missing}"
            )

        history["DATE"] = pd.to_datetime(
            history["DATE"],
            errors="raise"
        ).dt.normalize()

        history = history.sort_values(
            "DATE"
        ).reset_index(drop=True)

        if len(history) < 14:

            raise ValueError(
                "At least 14 days of history required"
            )

        history = history.tail(14).copy()

        gaps = history["DATE"].diff().dropna()

        if not gaps.eq(
            pd.Timedelta(days=1)
        ).all():

            raise ValueError(
                "Historical dates must be consecutive"
            )

        for pollutant in self.POLLUTANTS:

            history[pollutant] = pd.to_numeric(
                history[pollutant],
                errors="raise"
            )

        values = history[self.POLLUTANTS].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():

            raise ValueError(
                "Invalid or missing pollution readings"
            )

        if (values < 0).any():

            raise ValueError(
                "Negative pollution readings found"
            )

        if (history["AQI"] > 500).any():

            raise ValueError(
                "Historical AQI exceeds valid range"
            )

        target_date = (
            history["DATE"].iloc[-1]
            + pd.Timedelta(days=1)
        )

        features = {

            "MONTH": target_date.month,

            "DAY": target_date.day,

            "DAY_OF_WEEK": target_date.dayofweek,

            "DAY_OF_YEAR": target_date.dayofyear,

            "IS_WEEKEND": int(
                target_date.dayofweek >= 5
            ),

            "MONTH_SIN": np.sin(
                2 * np.pi * target_date.month / 12
            ),

            "MONTH_COS": np.cos(
                2 * np.pi * target_date.month / 12
            )
        }

        for pollutant in self.POLLUTANTS:

            series = history[pollutant]

            for lag in [1, 2, 3, 7, 14]:

                features[
                    f"{pollutant}_LAG_{lag}"
                ] = float(series.iloc[-lag])

            for window in [3, 7, 14]:

                features[
                    f"{pollutant}_ROLLING_{window}"
                ] = float(
                    series.tail(window).mean()
                )

            features[
                f"{pollutant}_STD_7"
            ] = float(
                series.tail(7).std()
            )

        X = pd.DataFrame(
            [features],
            columns=self.features
        )

        if not np.isfinite(
            X.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Invalid generated model features"
            )

        return X, target_date

    def explain(self, X):

        if self.explainer is None:
            return None

        explanation = self.explainer(X)

        base_value = float(
            np.asarray(
                explanation.base_values
            ).reshape(-1)[0]
        )

        contributions = []

        for feature, value, contribution in zip(

            self.features,

            X.iloc[0].values,

            explanation.values[0]

        ):

            contributions.append({

                "feature": feature,

                "value": round(float(value), 4),

                "contribution": round(
                    float(contribution), 4
                ),

                "direction": (
                    "increases"
                    if contribution > 0
                    else "decreases"
                    if contribution < 0
                    else "neutral"
                )
            })

        contributions.sort(

            key=lambda x: abs(
                x["contribution"]
            ),

            reverse=True
        )

        return {

            "base_value": round(base_value, 4),

            "top_contributions": contributions[:10],

            "all_contributions": contributions
        }

    def predict(self, history, explain=True):

        X, target_date = self.prepare_features(
            history
        )

        if self.model_name == "Persistence Baseline":

            raw_prediction = float(
                X["AQI_LAG_1"].iloc[0]
            )

        else:

            raw_prediction = float(
                self.model.predict(X)[0]
            )

        prediction = float(
            np.clip(raw_prediction, 0, 500)
        )

        result = {

            "forecast_date": str(target_date.date()),

            "history_end_date": str(
                (target_date - pd.Timedelta(days=1))
                .date()
            ),

            "forecast_horizon_days": 1,

            "model": self.model_name,

            "predicted_aqi": round(prediction, 2),

            "raw_prediction": round(
                raw_prediction, 4
            ),

            "category": self.get_category(
                prediction
            ),

            "feature_count": len(self.features)
        }

        if explain:

            result["explanation"] = self.explain(X)

        return result
