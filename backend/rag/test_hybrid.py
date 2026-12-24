
from backend.rag.hybrid_retriever import HybridRetriever


def main():

    retriever = HybridRetriever()

    questions = [

        "What are the limitations of this project?",

        "What are the MAE RMSE and R2 values?",

        "Which features have the highest SHAP importance?",

        "What is the forecast for January 1, 2025?",

        "How many historical observations are available?",

        "PM2.5_LAG_1",

        "Random Forest persistence baseline"

    ]

    for question in questions:

        print("\n" + "=" * 70)

        print("QUESTION:", question)

        results = retriever.search(
            question,
            top_k=3
        )

        for rank, result in enumerate(
            results,
            start=1
        ):

            print("\nRANK:", rank)

            print(
                "Chunk:",
                result["chunk_id"]
            )

            print(
                "Source:",
                result["source"]
            )

            print(
                "Semantic score:",
                result["similarity_score"]
            )

            print(
                "BM25 score:",
                result["bm25_score"]
            )

            print(
                "RRF score:",
                result["rrf_score"]
            )

            print(
                "Semantic rank:",
                result["semantic_rank"]
            )

            print(
                "Keyword rank:",
                result["keyword_rank"]
            )

            print(
                "Content:",
                result["text"][:350]
            )

    print("\nHybrid retrieval testing completed!")


if __name__ == "__main__":

    main()
