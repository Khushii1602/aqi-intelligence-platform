from src.preprocessing.data_loader import DataLoader
from src.preprocessing.validator import DataValidator
from src.preprocessing.preprocessing import DataPreprocessor

DATASET = "data/raw/Cleaned_pollution_data.xlsx"

df = DataLoader.load(DATASET)

DataValidator.validate_empty(df)

DataValidator.validate_columns(df)

df = DataPreprocessor.clean(df)

print(DataValidator.summary(df))

print(df.head())