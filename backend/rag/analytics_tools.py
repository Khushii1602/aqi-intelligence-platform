
from pathlib import Path

import pandas as pd
import json


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "ml/data/processed/cleaned_aqi.csv"
)

REPORTS = ROOT / "ml/reports"

ARTIFACTS = ROOT / "ml/artifacts"


class AnalyticsTools:

    def __init__(self):

        self.df = pd.read_csv(
            DATA_PATH,
            parse_dates=["DATE"]
        )

        self.df = self.df.sort_values(
            "DATE"
        ).reset_index(drop=True)

        print(
            f"Analytics tools loaded: "
            f"{len(self.df)} records"
        )

    def dataset_summary(self):

        return {

            "total_records": len(self.df),

            "start_date": str(
                self.df["DATE"].min().date()
            ),

            "end_date": str(
                self.df["DATE"].max().date()
            ),

            "average_aqi": round(
                float(self.df["AQI"].mean()), 2
            ),

            "median_aqi": round(
                float(self.df["AQI"].median()), 2
            ),

            "maximum_aqi": float(
                self.df["AQI"].max()
            ),

            "minimum_aqi": float(
                self.df["AQI"].min()
            ),

            "standard_deviation": round(
                float(self.df["AQI"].std()), 2
            )

        }

    def yearly_statistics(self):

        data = self.df.copy()

        data["YEAR"] = data["DATE"].dt.year

        result = data.groupby("YEAR")["AQI"].agg(

            ["mean", "min", "max", "count"]

        ).round(2)

        return result.reset_index().to_dict(
            orient="records"
        )

    def monthly_statistics(self):

        data = self.df.copy()

        data["MONTH"] = (
            data["DATE"].dt.month
        )

        result = data.groupby("MONTH")["AQI"].agg(

            ["mean", "min", "max", "count"]

        ).round(2)

        result = result.reset_index()

        result["MONTH_NAME"] = pd.to_datetime(

            result["MONTH"],
            format="%m"

        ).dt.month_name()

        return result.to_dict(
            orient="records"
        )

    def most_polluted_month(self):

        monthly = self.monthly_statistics()

        return max(
            monthly,
            key=lambda row: row["mean"]
        )

    def least_polluted_month(self):

        monthly = self.monthly_statistics()

        return min(
            monthly,
            key=lambda row: row["mean"]
        )

    def extreme_pollution_days(self, limit=5):

        result = self.df.nlargest(
            limit,
            "AQI"
        )[["DATE", "AQI"]].copy()

        result["DATE"] = (
            result["DATE"].dt.strftime("%Y-%m-%d")
        )

        return result.to_dict(
            orient="records"
        )

    def category_distribution(self):

        categories = pd.cut(

            self.df["AQI"],

            bins=[
                -1, 50, 100, 200,
                300, 400, 500
            ],

            labels=[
                "Good",
                "Satisfactory",
                "Moderate",
                "Poor",
                "Very Poor",
                "Severe"
            ]

        )

        counts = categories.value_counts()

        return {

            str(category): int(count)

            for category, count in counts.items()

        }

    def pollutant_correlations(self):

        pollutants = [

            "PM2.5",
            "PM10",
            "NO2",
            "SO2",
            "CO",
            "O3"

        ]

        correlations = (

            self.df[pollutants + ["AQI"]]

            .corr()["AQI"]

            .drop("AQI")

            .sort_values(ascending=False)

        )

        return {

            pollutant: round(float(value), 4)

            for pollutant, value
            in correlations.items()

        }

    def get_model_performance(self):

        with open(

            ARTIFACTS / "model_metadata.json",

            encoding="utf-8"

        ) as file:

            return json.load(file)

    def get_feature_importance(self):

        data = pd.read_csv(

            REPORTS / "shap_feature_importance.csv"

        )

        return data.head(10).to_dict(
            orient="records"
        )

    def get_latest_forecast(self):

        with open(

            REPORTS / "latest_forecast.json",

            encoding="utf-8"

        ) as file:

            forecast = json.load(file)

        forecast["is_live"] = False

        forecast["notice"] = (
            "Forecast based on the latest available "
            "historical dataset, not current live data."
        )

        return forecast

    def get_aqi_by_date(self, date):

        target = pd.to_datetime(date).normalize()

        result = self.df[
            self.df["DATE"] == target
        ]

        if result.empty:

            return {

                "date": str(target.date()),

                "available": False,

                "message": (
                    "No historical observation "
                    "available for this date."
                )

            }

        row = result.iloc[0]

        return {

            "date": str(target.date()),

            "available": True,

            "AQI": float(row["AQI"]),

            "PM2.5": float(row["PM2.5"]),

            "PM10": float(row["PM10"]),

            "NO2": float(row["NO2"]),

            "SO2": float(row["SO2"]),

            "CO": float(row["CO"]),

            "O3": float(row["O3"])

        }
