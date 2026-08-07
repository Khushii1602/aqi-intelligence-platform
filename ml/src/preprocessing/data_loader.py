from pathlib import Path
import pandas as pd

from .config import SUPPORTED_EXTENSIONS


class DataLoader:
    """
    Responsible for loading datasets.
    Supports CSV and Excel files.
    """

    @staticmethod
    def load(file_path: str) -> pd.DataFrame:

        file = Path(file_path)

        if not file.exists():
            raise FileNotFoundError(f"{file} not found.")

        if file.suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {file.suffix}"
            )

        if file.suffix == ".csv":
            df = pd.read_csv(file)

        else:
            df = pd.read_excel(file)

        return df