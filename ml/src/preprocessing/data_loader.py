
from pathlib import Path
import pandas as pd


class DataLoader:

    @staticmethod
    def load_data(file_path):

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        if path.stat().st_size == 0:
            raise ValueError("Dataset is empty")

        if path.suffix.lower() == ".xlsx":
            df = pd.read_excel(path)

        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path)

        else:
            raise ValueError(
                "Unsupported file format"
            )

        print(f"Dataset loaded: {df.shape}")

        return df
