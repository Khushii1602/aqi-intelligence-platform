
import pandas as pd


class DataPreprocessor:

    @staticmethod
    def clean(df: pd.DataFrame):

        df = df.copy()

        # Standardize column names
        df.columns = df.columns.str.strip().str.upper()

        # Remove duplicate rows
        df = df.drop_duplicates()

        # Standardize pollutant names
        df = df.rename(columns={
            "OZONE": "O3"
        })

        # Convert separate date columns into datetime
        df["DATE"] = pd.to_datetime(
            {
                "year": df["YEAR"],
                "month": df["MONTH"],
                "day": df["DATE"]
            },
            errors="coerce"
        )

        pollutants = [
            "PM2.5",
            "PM10",
            "NO2",
            "SO2",
            "CO",
            "O3",
            "AQI"
        ]

        # Convert pollutants into numeric values
        for column in pollutants:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            ).astype(float)

            # Remove invalid negative values
            df.loc[df[column] < 0, column] = float("nan")

        # Validate AQI range
        df.loc[df["AQI"] > 500, "AQI"] = float("nan")

        # Remove invalid observations
        df = df.dropna(
            subset=["DATE"] + pollutants
        )

        # Sort chronologically
        df = df.sort_values("DATE")

        # Validate unique dates
        if df["DATE"].duplicated().any():
            raise ValueError("Duplicate dates found")

        df = df.reset_index(drop=True)

        print(f"Cleaned dataset: {df.shape}")

        return df
