
import pandas as pd
import numpy as np


class FeatureEngineer:

    POLLUTANTS = [
        "PM2.5", "PM10", "NO2",
        "SO2", "CO", "O3", "AQI"
    ]

    @staticmethod
    def create_time_features(df):

        df = df.copy()

        df["YEAR"] = df["DATE"].dt.year
        df["MONTH"] = df["DATE"].dt.month
        df["DAY"] = df["DATE"].dt.day
        df["DAY_OF_WEEK"] = df["DATE"].dt.dayofweek
        df["DAY_OF_YEAR"] = df["DATE"].dt.dayofyear

        df["IS_WEEKEND"] = (
            df["DAY_OF_WEEK"] >= 5
        ).astype(int)

        df["MONTH_SIN"] = np.sin(
            2 * np.pi * df["MONTH"] / 12
        )

        df["MONTH_COS"] = np.cos(
            2 * np.pi * df["MONTH"] / 12
        )

        return df

    @staticmethod
    def create_season(df):

        df = df.copy()

        def get_season(month):

            if month in [12, 1, 2]:
                return "Winter"

            elif month in [3, 4, 5]:
                return "Summer"

            elif month in [6, 7, 8, 9]:
                return "Monsoon"

            return "Post-Monsoon"

        df["SEASON"] = df["MONTH"].apply(get_season)

        return df

    @staticmethod
    def create_lag_features(df):

        features = {}

        for pollutant in FeatureEngineer.POLLUTANTS:

            for lag in [1, 2, 3, 7, 14]:

                features[f"{pollutant}_LAG_{lag}"] = (
                    df[pollutant].shift(lag)
                )

        return pd.concat(
            [df, pd.DataFrame(features, index=df.index)],
            axis=1
        )

    @staticmethod
    def rolling_features(df):

        features = {}

        for pollutant in FeatureEngineer.POLLUTANTS:

            past_values = df[pollutant].shift(1)

            for window in [3, 7, 14]:

                features[f"{pollutant}_ROLLING_{window}"] = (
                    past_values.rolling(window).mean()
                )

            features[f"{pollutant}_STD_7"] = (
                past_values.rolling(7).std()
            )

        return pd.concat(
            [df, pd.DataFrame(features, index=df.index)],
            axis=1
        )

    @staticmethod
    def create_aqi_category(df):

        df = df.copy()

        df["AQI_CATEGORY"] = pd.cut(
            df["AQI"],
            bins=[-1, 50, 100, 200, 300, 400, 500],
            labels=[
                "Good",
                "Satisfactory",
                "Moderate",
                "Poor",
                "Very Poor",
                "Severe"
            ]
        )

        return df

    @staticmethod
    def build(df):

        df = df.copy()

        df["DATE"] = pd.to_datetime(df["DATE"])

        df = df.sort_values("DATE").reset_index(drop=True)

        gaps = df["DATE"].diff().dropna()

        if not gaps.eq(pd.Timedelta(days=1)).all():
            raise ValueError(
                "Dataset contains missing or duplicate dates"
            )

        df = FeatureEngineer.create_time_features(df)
        df = FeatureEngineer.create_season(df)
        df = FeatureEngineer.create_lag_features(df)
        df = FeatureEngineer.rolling_features(df)
        df = FeatureEngineer.create_aqi_category(df)

        df = df.dropna().reset_index(drop=True)

        print(f"Engineered dataset: {df.shape}")

        return df
