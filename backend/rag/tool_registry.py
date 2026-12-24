
from backend.rag.analytics_tools import AnalyticsTools


class ToolRegistry:

    DESCRIPTIONS = {
        "dataset_summary":
            "Overall dataset statistics, average AQI, "
            "minimum, maximum and record count.",

        "yearly_statistics":
            "Compare annual AQI statistics across years.",

        "monthly_statistics":
            "Calendar-month AQI averages across all years.",

        "most_polluted_month":
            "Calendar month with highest average AQI.",

        "least_polluted_month":
            "Calendar month with lowest average AQI.",

        "extreme_pollution_days":
            "Top five historical days with highest AQI.",

        "category_distribution":
            "Number of historical days in each AQI category.",

        "pollutant_correlations":
            "Correlation between pollutants and AQI.",

        "get_model_performance":
            "Machine learning model evaluation metrics.",

        "get_feature_importance":
            "Most influential features based on SHAP.",

        "get_latest_forecast":
            "Saved forecast for January 1, 2025. Not live.",

        "get_aqi_by_date":
            "Historical AQI and pollutant values for "
            "a specific date in YYYY-MM-DD format."
    }

    def __init__(self):

        self.analytics = AnalyticsTools()

        self.functions = {
            name: getattr(self.analytics, name)
            for name in self.DESCRIPTIONS
        }

    def execute(self, name, arguments=None):

        if name not in self.functions:
            raise ValueError(f"Unknown tool: {name}")

        arguments = arguments or {}

        if name == "get_aqi_by_date":

            from datetime import date

            if set(arguments) != {"date"}:
                raise ValueError("A date is required")

            date.fromisoformat(arguments["date"])

            return self.functions[name](
                date=arguments["date"]
            )

        if arguments:
            raise ValueError("Unexpected arguments")

        return self.functions[name]()

    def get_definitions(self):

        definitions = []

        for name, description in self.DESCRIPTIONS.items():

            properties = {}
            required = []

            if name == "get_aqi_by_date":

                properties = {
                    "date": {
                        "type": "string",
                        "description": "Date in YYYY-MM-DD format"
                    }
                }

                required = ["date"]

            definitions.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": False
                    }
                }
            })

        return definitions
