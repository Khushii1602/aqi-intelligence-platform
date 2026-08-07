from pathlib import Path
import pandas as pd


class Dataset:

    @staticmethod
    def load_processed(path: str):

        file = Path(path)

        if not file.exists():
            raise FileNotFoundError(file)

        return pd.read_csv(file)