
from backend.rag.llm_service import LLMService


def main():

    llm = LLMService()

    context = """
[1]
AQI stands for Air Quality Index.
It communicates the level of air pollution.
"""

    answer = llm.generate(

        question="What is AQI?",

        context=context

    )

    print("\nResponse:", answer)

    print("\nGroq connection successful!")


if __name__ == "__main__":

    main()
