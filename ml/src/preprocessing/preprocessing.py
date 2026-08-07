import pandas as pd


class DataPreprocessor:

    @staticmethod
    def clean(df: pd.DataFrame):

        df = df.copy()

        # Remove duplicates
        df = df.drop_duplicates()

        # Standardize column names
        df.columns = df.columns.str.upper().str.strip()

        # Convert DATE column
        if "DATE" in df.columns:

            df["DATE"] = pd.to_datetime(
                df["DATE"],
                errors="coerce"
            )

        # Remove invalid dates
        df = df.dropna(subset=["DATE"])

        return df