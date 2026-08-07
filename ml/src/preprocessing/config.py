from pathlib import Path

# Root directories
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "ml" / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

OUTPUT_DIR = PROJECT_ROOT / "ml" / "outputs"

# Supported file types
SUPPORTED_EXTENSIONS = [".csv", ".xlsx", ".xls"]

# Required columns
REQUIRED_COLUMNS = [
    "DATE",
    "PM2.5",
    "PM10",
    "NO2",
    "SO2",
    "CO",
    "O3"
]