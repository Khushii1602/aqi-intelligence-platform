
from pathlib import Path
import json

import faiss

from backend.rag.embeddings import (
    EmbeddingEngine,
    MODEL_NAME
)


BASE_DIR = Path(__file__).resolve().parent

VECTOR_DIR = BASE_DIR / "vector_store"


class AQIRetriever:

    def __init__(self):

        print("Loading FAISS index...")

        self.index = faiss.read_index(

            str(VECTOR_DIR / "aqi_index.faiss")

        )

        with open(

            VECTOR_DIR / "chunks_metadata.json",

            encoding="utf-8"

        ) as file:

            self.chunks = json.load(file)

        with open(

            VECTOR_DIR / "index_config.json",

            encoding="utf-8"

        ) as file:

            config = json.load(file)

        if config["embedding_model"] != MODEL_NAME:

            raise ValueError(
                "Embedding model mismatch"
            )

        if self.index.ntotal != len(self.chunks):

            raise ValueError(
                "Vector and metadata count mismatch"
            )

        self.engine = EmbeddingEngine()

        print("Retriever ready!")

    def search(self, query, top_k=3):

        query = query.strip()

        if not query:

            raise ValueError(
                "Query cannot be empty"
            )

        if top_k < 1:

            raise ValueError(
                "top_k must be positive"
            )

        query_embedding = self.engine.encode(
            [query]
        )

        top_k = min(
            top_k,
            self.index.ntotal
        )

        if top_k == 0:

            return []

        scores, indices = self.index.search(

            query_embedding,

            top_k

        )

        results = []

        for score, index in zip(

            scores[0],

            indices[0]

        ):

            if index < 0:

                continue

            chunk = self.chunks[int(index)]

            results.append({

                "chunk_id": chunk["chunk_id"],

                "text": chunk["text"],

                "source": chunk["metadata"]["source"],

                "page": chunk["metadata"].get("page"),

                "similarity_score": round(
                    float(score), 4
                )

            })

        return results


def main():

    print("=" * 60)

    print("AQI RAG - SEMANTIC SEARCH")

    print("=" * 60)

    retriever = AQIRetriever()

    queries = [

        "Which machine learning model was selected?",

        "What is the test MAE and R squared?",

        "Which pollutant influences AQI prediction most?",

        "What is the forecast for January 1 2025?",

        "What are the limitations of the system?"

    ]

    for query in queries:

        print("\n" + "=" * 60)

        print("QUESTION:", query)

        results = retriever.search(
            query,
            top_k=2
        )

        for rank, result in enumerate(
            results,
            start=1
        ):

            print(f"\nRESULT {rank}")

            print(
                "Similarity:",
                result["similarity_score"]
            )

            print(
                "Source:",
                result["source"]
            )

            print(
                "Chunk:",
                result["chunk_id"]
            )

            print(result["text"])

    print("\nSemantic retrieval completed!")


if __name__ == "__main__":

    main()
