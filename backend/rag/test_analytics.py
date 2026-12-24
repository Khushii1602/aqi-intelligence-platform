
import json

from backend.rag.analytics_tools import AnalyticsTools


def main():

    tools = AnalyticsTools()

    tests = {

        "DATASET SUMMARY":
            tools.dataset_summary,

        "YEARLY STATISTICS":
            tools.yearly_statistics,

        "MONTHLY STATISTICS":
            tools.monthly_statistics,

        "MOST POLLUTED MONTH":
            tools.most_polluted_month,

        "LEAST POLLUTED MONTH":
            tools.least_polluted_month,

        "EXTREME POLLUTION DAYS":
            tools.extreme_pollution_days,

        "AQI CATEGORY DISTRIBUTION":
            tools.category_distribution,

        "POLLUTANT CORRELATIONS":
            tools.pollutant_correlations,

        "MODEL PERFORMANCE":
            tools.get_model_performance,

        "SHAP FEATURE IMPORTANCE":
            tools.get_feature_importance,

        "LATEST HISTORICAL FORECAST":
            tools.get_latest_forecast,

        "AQI ON DECEMBER 31, 2024":
            lambda: tools.get_aqi_by_date(
                "2024-12-31"
            ),

        "UNAVAILABLE DATE TEST":
            lambda: tools.get_aqi_by_date(
                "2026-12-23"
            )

    }

    passed = 0

    for name, function in tests.items():

        print("\n" + "=" * 60)

        print(name)

        print("=" * 60)

        try:

            result = function()

            print(

                json.dumps(
                    result,
                    indent=2,
                    default=str
                )

            )

            passed += 1

        except Exception as exc:

            print("FAILED:", exc)

    print("\n" + "=" * 60)

    print(
        f"Tools executed successfully: "
        f"{passed}/{len(tests)}"
    )


if __name__ == "__main__":

    main()
