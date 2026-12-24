
from pathlib import Path

from ml.src.preprocessing.data_loader import DataLoader

from ml.src.preprocessing.preprocessing import (
    DataPreprocessor
)

from ml.src.feature_engineering.feature_engineering import (
    FeatureEngineer
)


ROOT = Path(__file__).resolve().parents[2]

RAW_DATA = ROOT / "ml/data/raw/Cleaned_pollution_data.xlsx"

PROCESSED_DIR = ROOT / "ml/data/processed"


def main():

    print("=" * 50)
    print("AQI INTELLIGENCE - DATA PIPELINE")
    print("=" * 50)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load dataset
    df = DataLoader.load_data(RAW_DATA)

    # Clean dataset
    clean_df = DataPreprocessor.clean(df)

    clean_df.to_csv(
        PROCESSED_DIR / "cleaned_aqi.csv",
        index=False
    )

    # Feature engineering
    featured_df = FeatureEngineer.build(clean_df)

    featured_df.to_csv(
        PROCESSED_DIR / "featured_aqi.csv",
        index=False
    )

    print("\nDATASET SUMMARY")
    print("-" * 40)

    print("Start date:", clean_df["DATE"].min())
    print("End date:", clean_df["DATE"].max())

    print("Original records:", len(df))
    print("Cleaned records:", len(clean_df))
    print("Engineered records:", len(featured_df))

    print("Total columns:", len(featured_df.columns))

    print(
        "Missing values:",
        featured_df.isna().sum().sum()
    )

    print("\nAQI STATISTICS")
    print(clean_df["AQI"].describe())

    print("\nAQI CATEGORY DISTRIBUTION")
    print(clean_df.pipe(
        FeatureEngineer.create_aqi_category
    )["AQI_CATEGORY"].value_counts())

    print("\nData preparation completed successfully!")


if __name__ == "__main__":
    main()
