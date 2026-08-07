import pandas as pd


class FeatureSelector:

    @staticmethod
    def select(df, target, exclude):

        features = [
            col
            for col in df.columns
            if col not in exclude + [target]
        ]

        X = df[features]

        y = df[target]

        return X, y
        