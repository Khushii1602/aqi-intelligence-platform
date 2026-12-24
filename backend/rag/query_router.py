
import json
import re

from backend.rag.llm_service import LLMService
from backend.rag.tool_registry import ToolRegistry

class QueryRouter:

    SYSTEM_PROMPT = """
Select relevant analytics tools for the AQI platform.

Rules:
- Select at most three relevant tools.
- Select both highest and lowest month tools for comparisons.
- Use get_latest_forecast for saved forecast explanations.
- Use get_feature_importance for global SHAP importance.
- Use get_model_performance for evaluation metrics.
- Use get_aqi_by_date for specific historical observations.
- Use knowledge retrieval for conceptual questions.
- Never invent dates or arguments.
- Historical data ends on December 31, 2024.
- The saved forecast is for January 1, 2025.
- Live AQI is unavailable.
- Monthly statistics aggregate calendar months across years.
- Do not use aggregate statistics as year-specific statistics.
"""

    def __init__(self):

        self.llm = LLMService()
        self.registry = ToolRegistry()

        print("Optimized query router ready!")

    @staticmethod
    def knowledge_route(method="rule_based"):

        return {
            "route": "knowledge_rag",
            "routing_method": method,
            "results": []
        }

    def execute_tools(self, calls, method):

        results = []
        seen = set()

        for name, arguments in calls[:3]:

            signature = (
                name,
                json.dumps(arguments, sort_keys=True)
            )

            if signature in seen:
                continue

            seen.add(signature)

            try:

                data = self.registry.execute(
                    name,
                    arguments
                )

                results.append({
                    "tool": name,
                    "arguments": arguments,
                    "data": data
                })

            except (ValueError, TypeError, KeyError):

                results.append({
                    "tool": name,
                    "error": "Invalid tool request"
                })

        successful = any(
            "data" in result
            for result in results
        )

        return {
            "route": (
                "analytics"
                if successful
                else "knowledge_rag"
            ),
            "routing_method": method,
            "results": results
        }

    def rule_based_route(self, question):

        q = question.lower().strip()

        calls = []

        def add_tool(name, arguments=None):

            call = (name, arguments or {})

            if call not in calls:
                calls.append(call)

        # Live AQI queries

        live_intent = re.search(
            r"\b(today|tomorrow|right now|real.time|live|current)\b",
            q
        )

        direct_request = re.match(
            r"^(what|tell|show|give|predict|forecast|"
            r"how much|today|current|live|tomorrow)",
            q
        )

        conceptual = re.search(
            r"\b(can|cannot|why|how does|limitation|"
            r"support|capability|available)\b",
            q
        )

        compound = re.search(
            r"\b(and|also|compare|versus|but)\b",
            q
        )

        if (
            live_intent
            and direct_request
            and "aqi" in q
            and not conceptual
            and not compound
        ):

            return {
                "route": "knowledge_rag",
                "routing_method": "rule_based",
                "results": [],
                "direct_answer": (
                    "Live AQI measurements and current-date "
                    "forecasts are unavailable. The historical "
                    "dataset covers January 1, 2021 through "
                    "December 31, 2024. The saved forecast "
                    "is for January 1, 2025, not today. "
                    "New forecasts require recent compatible "
                    "pollution observations."
                )
            }

        # Monthly comparisons

        highest = any(
            word in q for word in [
                "most polluted",
                "highest",
                "worst"
            ]
        )

        lowest = any(
            word in q for word in [
                "least polluted",
                "lowest",
                "cleanest"
            ]
        )

        year_specific = re.search(
            r"\b20\d{2}\b",
            q
        )

        if "month" in q and not year_specific:

            if highest:
                add_tool("most_polluted_month")

            if lowest:
                add_tool("least_polluted_month")

            if not highest and not lowest:

                if any(word in q for word in [
                    "statistics",
                    "average",
                    "trend",
                    "compare"
                ]):
                    add_tool("monthly_statistics")

        # Saved forecast

        forecast_date = any(
            date in q for date in [
                "january 1, 2025",
                "january 1 2025",
                "1 january 2025",
                "jan 1, 2025",
                "2025-01-01"
            ]
        )

        forecast_intent = any(
            word in q for word in [
                "forecast",
                "prediction",
                "predicted",
                "shap"
            ]
        )

        if (
            forecast_date and forecast_intent
        ) or "saved forecast" in q:

            add_tool("get_latest_forecast")

        # Model performance

        if any(word in q for word in [
            "mae",
            "rmse",
            "r-squared",
            "r squared",
            "r2",
            "r²",
            "model performance",
            "model evaluation",
            "persistence baseline",
            "random forest selected",
            "random forest chosen",
            "best model"
        ]):

            add_tool("get_model_performance")

        # Global feature importance

        if any(word in q for word in [
            "feature importance",
            "most influential features",
            "global shap",
            "important features"
        ]):

            add_tool("get_feature_importance")

        # Dataset summary

        if not year_specific and "month" not in q:

            if any(word in q for word in [
                "average aqi",
                "median aqi",
                "maximum aqi",
                "minimum aqi",
                "dataset summary",
                "total records",
                "dataset size"
            ]):

                add_tool("dataset_summary")

        # Other analytics

        if any(word in q for word in [
            "category distribution",
            "aqi distribution"
        ]):

            add_tool("category_distribution")

        if "correlation" in q:

            add_tool("pollutant_correlations")

        if any(word in q for word in [
            "yearly statistics",
            "annual statistics",
            "compare years"
        ]):

            add_tool("yearly_statistics")

        if calls:

            return self.execute_tools(
                calls,
                "rule_based"
            )

        # Conceptual questions need no LLM routing

        if not compound and any(
            phrase in q for phrase in [
                "limitations of this project",
                "what is aqi",
                "what is shap",
                "what is pm2.5",
                "what is pm10",
                "how does shap work",
                "what is rag"
            ]
        ):

            return self.knowledge_route()

        return None

    def route(self, question):

        rule_result = self.rule_based_route(question)

        if rule_result is not None:
            return rule_result

        # LLM fallback for complex questions

        response = self.llm.client.chat.completions.create(

            model=self.llm.model,

            messages=[
                {
                    "role": "system",
                    "content": self.SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": question
                }
            ],

            tools=self.registry.get_definitions(),
            tool_choice="auto",
            temperature=0,
            max_completion_tokens=1024

        )

        message = response.choices[0].message

        tool_calls = message.tool_calls or []

        if not tool_calls:
            return self.knowledge_route("llm")

        calls = []

        for call in tool_calls[:3]:

            try:

                arguments = json.loads(
                    call.function.arguments or "{}"
                )

                if isinstance(arguments, dict):

                    calls.append((
                        call.function.name,
                        arguments
                    ))

            except (ValueError, TypeError):
                continue

        return self.execute_tools(
            calls,
            "llm"
        )