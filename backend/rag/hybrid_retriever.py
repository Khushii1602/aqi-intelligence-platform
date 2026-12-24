
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from backend.rag.retriever import AQIRetriever


ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    ROOT
    / "backend"
    / "rag"
    / "vector_store"
    / "chunks_metadata.json"
)


class HybridRetriever:

    def __init__(self, rrf_k=60):

        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        self.rrf_k = rrf_k

        print("Initializing hybrid retriever...")

        # Load existing semantic retrieval engine.

        self.semantic_retriever = AQIRetriever()

        # Load document chunks.

        with open(
            METADATA_PATH,
            encoding="utf-8"
        ) as file:

            self.chunks = json.load(file)

        if not self.chunks:
            raise ValueError("No document chunks found")

        self.chunk_lookup = {
            chunk["chunk_id"]: chunk
            for chunk in self.chunks
        }

        # Build BM25 keyword index.

        tokenized_corpus = [
            self.tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

        print(
            f"BM25 indexed {len(self.chunks)} chunks"
        )

        print("Hybrid retriever ready!")

    @staticmethod
    def tokenize(text):

        return re.findall(
            r"[a-z0-9]+(?:[._-][a-z0-9]+)*",
            text.lower()
        )

    def keyword_search(self, query, top_k=10):

        tokens = self.tokenize(query)

        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: (-scores[i], i)
        )

        results = []

        for index in ranked_indices:

            if scores[index] <= 0:
                continue

            chunk = self.chunks[index]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "bm25_score": float(scores[index])
            })

            if len(results) >= top_k:
                break

        return results

    def search(self, query, top_k=5):

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        if not 1 <= top_k <= 10:
            raise ValueError(
                "top_k must be between 1 and 10"
            )

        candidate_k = min(
            len(self.chunks),
            max(top_k * 2, 10)
        )

        # STEP 1: Semantic search.

        semantic_results = (
            self.semantic_retriever.search(
                query,
                top_k=candidate_k
            )
        )

        # STEP 2: Keyword search.

        keyword_results = self.keyword_search(
            query,
            top_k=candidate_k
        )

        # STEP 3: Reciprocal Rank Fusion.

        fusion_scores = {}

        semantic_scores = {}

        keyword_scores = {}

        semantic_ranks = {}

        keyword_ranks = {}

        for rank, result in enumerate(
            semantic_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            fusion_scores[chunk_id] = (
                fusion_scores.get(chunk_id, 0)
                + 1 / (self.rrf_k + rank)
            )

            semantic_scores[chunk_id] = (
                result["similarity_score"]
            )

            semantic_ranks[chunk_id] = rank

        for rank, result in enumerate(
            keyword_results,
            start=1
        ):

            chunk_id = result["chunk_id"]

            fusion_scores[chunk_id] = (
                fusion_scores.get(chunk_id, 0)
                + 1 / (self.rrf_k + rank)
            )

            keyword_scores[chunk_id] = (
                result["bm25_score"]
            )

            keyword_ranks[chunk_id] = rank

        # STEP 4: Sort fused results.

        ranked_chunks = sorted(
            fusion_scores,
            key=lambda chunk_id: (
                -fusion_scores[chunk_id],
                chunk_id
            )
        )[:top_k]

        # STEP 5: Return complete evidence.

        results = []

        for chunk_id in ranked_chunks:

            chunk = self.chunk_lookup[chunk_id]

            metadata = chunk.get("metadata", {})

            results.append({

                "chunk_id": chunk_id,

                "text": chunk["text"],

                "source": metadata.get(
                    "source",
                    chunk.get("source", "Unknown")
                ),

                "page": metadata.get(
                    "page",
                    chunk.get("page")
                ),

                "similarity_score":
                    semantic_scores.get(chunk_id),

                "bm25_score": round(
                    keyword_scores.get(chunk_id, 0),
                    4
                ),

                "rrf_score": round(
                    fusion_scores[chunk_id],
                    6
                ),

                "semantic_rank":
                    semantic_ranks.get(chunk_id),

                "keyword_rank":
                    keyword_ranks.get(chunk_id),

                "retrieval_method": "hybrid"

            })

        return results
