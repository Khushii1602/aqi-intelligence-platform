from .linear_regression_model import LinearRegressionModel
from .random_forest_model import RandomForestModel
from .xgboost_model import XGBoostModel

class ModelFactory:

    MODELS = {
        "linear_regression": LinearRegressionModel,
        "random_forest": RandomForestModel,
        "xgboost": XGBoostModel,
    }

    @classmethod
    def get_model(cls, model_name):

        if model_name not in cls.MODELS:
            raise ValueError(f"Unsupported model: {model_name}")

        return cls.MODELS[model_name]()