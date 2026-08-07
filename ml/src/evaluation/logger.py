import json
from pathlib import Path


class MetricsLogger:

    @staticmethod
    def save(metrics, output_path):

        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(output_path, "w") as file:

            json.dump(
                metrics,
                file,
                indent=4
            )
            