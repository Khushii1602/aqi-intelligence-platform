from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np

class Evaluator:

    @staticmethod
    def evaluate(y_true, y_pred):

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))

        return {
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": rmse,
            "R2": r2_score(y_true, y_pred)
        }
        