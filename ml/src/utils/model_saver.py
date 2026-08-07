import joblib
from pathlib import Path


class ModelSaver:

    @staticmethod
    def save(model, path):

        Path(path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            model,
            path
        )