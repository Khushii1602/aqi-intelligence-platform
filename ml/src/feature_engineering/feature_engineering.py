import pandas as pd


class FeatureEngineer:

    @staticmethod
    def create_time_features(df: pd.DataFrame):
        df = df.copy()

        df["DATE"] = pd.to_datetime(df["DATE"])
        df = df.copy()

        df["YEAR"] = df["DATE"].dt.year
        df["MONTH"] = df["DATE"].dt.month
        df["DAY"] = df["DATE"].dt.day
        df["DAY_OF_WEEK"] = df["DATE"].dt.dayofweek
        df["WEEK_OF_YEAR"] = df["DATE"].dt.isocalendar().week.astype(int)

        return df
            @staticmethod
    def create_season(df):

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

        pollutants = [
            "PM2.5",
            "PM10",
            "NO2",
            "SO2",
            "CO",
            "O3"
        ]

        for feature in pollutants:

            df[f"{feature}_LAG_1"] = df[feature].shift(1)

            df[f"{feature}_LAG_2"] = df[feature].shift(2)

            df[f"{feature}_LAG_3"] = df[feature].shift(3)

        return df
            @staticmethod
    def rolling_features(df):

        pollutants = [
            "PM2.5",
            "PM10",
            "NO2",
            "SO2",
            "CO",
            "O3"
        ]

        for feature in pollutants:

            df[f"{feature}_ROLLING_3"] = (
                df[feature]
                .rolling(3)
                .mean()
            )

            df[f"{feature}_ROLLING_7"] = (
                df[feature]
                .rolling(7)
                .mean()
            )

        return df
        @staticmethod
    def create_aqi_category(df):

        def category(aqi):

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

        df["AQI_CATEGORY"] = df["AQI"].apply(category)

        return df

    @staticmethod
    def build(df):

        df = FeatureEngineer.create_time_features(df)

        df = FeatureEngineer.create_season(df)

        df = FeatureEngineer.create_lag_features(df)

        df = FeatureEngineer.rolling_features(df)

        df = df.dropna()

        return df