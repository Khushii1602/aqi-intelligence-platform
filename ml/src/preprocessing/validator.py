import pandas as pd

from .config import REQUIRED_COLUMNS


class DataValidator:

    @staticmethod
    def validate_columns(df: pd.DataFrame):

        missing = [
            col
            for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

    @staticmethod
    def validate_empty(df: pd.DataFrame):

        if df.empty:
            raise ValueError(
                "Dataset is empty."
            )

    @staticmethod
    def summary(df: pd.DataFrame):

        return {

            "rows": len(df),

            "columns": len(df.columns),

            "missing_values": df.isnull().sum().to_dict(),

            "duplicates": int(df.duplicated().sum())
        }