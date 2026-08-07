from pathlib import Path

from src.preprocessing.data_loader import DataLoader
from src.preprocessing.validator import DataValidator
from src.preprocessing.preprocessing import DataPreprocessor
from src.feature_engineering.feature_engineering import FeatureEngineer


DATASET = "data/raw/Cleaned_pollution_data.xlsx"


# Load dataset
df = DataLoader.load(DATASET)

# Validate dataset
DataValidator.validate_empty(df)
DataValidator.validate_columns(df)

# Preprocess dataset
df = DataPreprocessor.clean(df)

# Feature Engineering
df = FeatureEngineer.build(df)

# Display information
print(DataValidator.summary(df))
print(df.head())
print(df.columns)

# Save processed dataset
output_path = Path("data/processed/processed_data.csv")
df.to_csv(output_path, index=False)

print(f"Saved processed dataset to {output_path}")