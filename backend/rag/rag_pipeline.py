
import json
import re
import time

from collections import OrderedDict
from copy import deepcopy
from threading import Lock

from backend.rag.hybrid_retriever import HybridRetriever
from backend.rag.llm_service import LLMService
from backend.rag.query_router import QueryRouter

class RAGPipeline:

    CACHE_SIZE = 128
    CACHE_TTL = 600

    def __init__(self):

        print("Initializing optimized RAG pipeline...")

        self.retriever = HybridRetriever()
        self.llm = LLMService()
        self.router = QueryRouter()

        self.cache = OrderedDict()
        self.cache_lock = Lock()

        print("Optimized RAG pipeline ready!")

    def get_cached_response(self, key):

        with self.cache_lock:

            if key not in self.cache:
                return None

            timestamp, response = self.cache[key]

            if time.monotonic() - timestamp > self.CACHE_TTL:

                del self.cache[key]

                return None

            self.cache.move_to_end(key)

            return deepcopy(response)

    def cache_response(self, key, response):

        with self.cache_lock:

            self.cache[key] = (
                time.monotonic(),
                deepcopy(response)
            )

            self.cache.move_to_end(key)

            while len(self.cache) > self.CACHE_SIZE:

                self.cache.popitem(last=False)

    @staticmethod
    def build_context(results):

        sections = []

        for i, result in enumerate(results, start=1):

            sections.append(
                f"[{i}]\n"
                f"Source: {result['source']}\n"
                f"Content:\n{result['text']}"
            )

        return "\n\n".join(sections)

    @staticmethod
    def prepare_tool_data(result):

        data = deepcopy(result["data"])

        if isinstance(data, dict):

            if result["tool"] == "get_model_performance":

                data.pop("features", None)

            if result["tool"] == "get_latest_forecast":

                explanation = data.get("explanation")

                if isinstance(explanation, dict):

                    explanation.pop(
                        "all_contributions",
                        None
                    )

        return data

    def ask(self, question, top_k=5):

        question = question.strip()

        if not question:
            raise ValueError(
                "Question cannot be empty"
            )

        if len(question) > 2000:
            raise ValueError(
                "Question is too long"
            )

        if not 1 <= top_k <= 10:
            raise ValueError(
                "top_k must be between 1 and 10"
            )

        start_time = time.perf_counter()

        cache_key = (
            question,
            top_k,
            self.llm.model
        )

        # STEP 1: Check cache

        cached = self.get_cached_response(
            cache_key
        )

        if cached is not None:

            cached["question"] = question
            cached["cache_hit"] = True

            cached["timing"] = {
                "routing_seconds": 0.0,
                "retrieval_seconds": 0.0,
                "generation_seconds": 0.0,
                "total_seconds": round(
                    time.perf_counter() - start_time,
                    6
                )
            }

            return cached

        # STEP 2: Intelligent routing

        routing = self.router.route(question)

        routing_time = time.perf_counter()

        # STEP 3: Direct response when appropriate

        if routing.get("direct_answer"):

            return {
                "question": question,
                "answer": routing["direct_answer"],
                "route": routing["route"],
                "routing_method": routing["routing_method"],
                "retrieval_method": "none",
                "tools_used": [],
                "sources": [],
                "invalid_citations": [],
                "model": self.llm.model,
                "cache_hit": False,
                "timing": {
                    "routing_seconds": round(
                        routing_time - start_time, 6
                    ),
                    "retrieval_seconds": 0.0,
                    "generation_seconds": 0.0,
                    "total_seconds": round(
                        time.perf_counter() - start_time,
                        6
                    )
                }
            }

        sources = []
        context_sections = []
        tools_used = []

        # STEP 4: Structured analytics evidence

        for result in routing["results"]:

            if "data" not in result:
                continue

            tool_name = result["tool"]

            data = self.prepare_tool_data(result)

            citation_id = len(sources) + 1

            context_sections.append(
                f"[{citation_id}]\n"
                f"Source: Analytics tool {tool_name}\n"
                f"Verified data:\n"
                f"{json.dumps(data, default=str)}"
            )

            sources.append({
                "citation_id": citation_id,
                "source": f"Analytics: {tool_name}",
                "source_type": "analytics",
                "page": None,
                "chunk_id": tool_name,
                "similarity_score": None,
                "bm25_score": None,
                "rrf_score": None,
                "semantic_rank": None,
                "keyword_rank": None,
                "retrieval_method": "tool_calling"
            })

            tools_used.append(tool_name)

        # STEP 5: Hybrid retrieval

        retrieval_k = (
            min(top_k, 3)
            if tools_used
            else top_k
        )

        documents = self.retriever.search(
            question,
            top_k=retrieval_k
        )

        for document in documents:

            citation_id = len(sources) + 1

            context_sections.append(
                f"[{citation_id}]\n"
                f"Source: {document['source']}\n"
                f"Content:\n{document['text']}"
            )

            sources.append({
                "citation_id": citation_id,
                "source": document["source"],
                "source_type": "document",
                "page": document.get("page"),
                "chunk_id": document["chunk_id"],
                "similarity_score":
                    document.get("similarity_score"),
                "bm25_score":
                    document.get("bm25_score"),
                "rrf_score":
                    document.get("rrf_score"),
                "semantic_rank":
                    document.get("semantic_rank"),
                "keyword_rank":
                    document.get("keyword_rank"),
                "retrieval_method": "hybrid"
            })

        retrieval_time = time.perf_counter()

        context = "\n\n".join(context_sections)

        # STEP 6: Generate answer

        if context:

            answer = self.llm.generate(
                question=question,
                context=context
            )

        else:

            answer = (
                "Insufficient evidence is available "
                "to answer this question."
            )

        generation_time = time.perf_counter()

        # STEP 7: Normalize citation formats

        answer = re.sub(
            r"\u3010\s*(\d+)\s*\u3011",
            r"[\1]",
            answer
        )

        citation_ids = {
            int(value)
            for value in re.findall(
                r"\[(\d+)\]",
                answer
            )
        }

        valid_ids = {
            source["citation_id"]
            for source in sources
        }

        invalid_citations = sorted(
            citation_ids - valid_ids
        )

        for source in sources:

            source["cited"] = (
                source["citation_id"] in citation_ids
            )

        # STEP 8: Prepare API response

        response = {
            "question": question,
            "answer": answer,
            "route": routing["route"],
            "routing_method": routing["routing_method"],
            "retrieval_method": "hybrid",
            "tools_used": tools_used,
            "sources": sources,
            "invalid_citations": invalid_citations,
            "model": self.llm.model,
            "cache_hit": False,
            "timing": {
                "routing_seconds": round(
                    routing_time - start_time, 6
                ),
                "retrieval_seconds": round(
                    retrieval_time - routing_time, 6
                ),
                "generation_seconds": round(
                    generation_time - retrieval_time, 6
                ),
                "total_seconds": round(
                    time.perf_counter() - start_time,
                    6
                )
            }
        }

        # Cache only responses with valid citation IDs
        # and at least one explicit citation.

        if (
            not invalid_citations
            and citation_ids
        ):

            self.cache_response(
                cache_key,
                response
            )

        return response