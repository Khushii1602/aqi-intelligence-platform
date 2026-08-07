import pandas as pd
from pathlib import Path


class ReportGenerator:

    @staticmethod
    def save(results, output_file):

        df = pd.DataFrame(results)

        Path(output_file).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df.to_csv(
            output_file,
            index=False
        )
        