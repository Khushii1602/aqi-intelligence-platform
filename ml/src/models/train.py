from pathlib import Path

from src.utils.config_loader import ConfigLoader
from src.utils.dataset import Dataset

from src.models.model_factory import ModelFactory
from src.evaluation.evaluate import Evaluator

from src.utils.model_saver import ModelSaver
from src.evaluation.logger import MetricsLogger


def main():

    print("=" * 50)
    print("AQI Intelligence Platform")
    print("=" * 50)

    print("Loading configuration...")

    print("Loading dataset...")

    print("Preparing features...")

    print("Training model...")

    print("Evaluating model...")

    print("Saving model...")

    print("Done.")


if __name__ == "__main__":
    main()