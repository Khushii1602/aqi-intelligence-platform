
class FeatureSelector:

    TIME_FEATURES = [
        "MONTH",
        "DAY",
        "DAY_OF_WEEK",
        "DAY_OF_YEAR",
        "IS_WEEKEND",
        "MONTH_SIN",
        "MONTH_COS"
    ]

    @staticmethod
    def select_features(df):

        historical_features = [
            col for col in df.columns
            if "_LAG_" in col
            or "_ROLLING_" in col
            or col.endswith("_STD_7")
        ]

        features = (
            FeatureSelector.TIME_FEATURES
            + historical_features
        )

        X = df[features].copy()
        y = df["AQI"].copy()

        print(f"Selected features: {len(features)}")

        return X, y, features
