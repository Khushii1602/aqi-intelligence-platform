from sklearn.model_selection import TimeSeriesSplit


class TrainingUtils:

    @staticmethod
    def get_time_series_split(
        n_splits: int = 5
    ):
        return TimeSeriesSplit(
            n_splits=n_splits
        )