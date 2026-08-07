from pathlib import Path
import yaml


class ConfigLoader:
    """
    Utility class for loading YAML configuration files.
    """

    @staticmethod
    def load(config_path: str) -> dict:
        config_file = Path(config_path)

        if not config_file.exists():
            raise FileNotFoundError(
                f"Config file not found: {config_file}"
            )

        with open(config_file, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)