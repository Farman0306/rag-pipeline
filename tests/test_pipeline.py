"""End-to-end tests for the LangGraph RAG pipeline."""

import pytest
from unittest.mock import MagicMock, patch
from src.ingestion.document_loader import Document
from src.pipeline import RAGPipeline, RAGState


def _make_pipeline(use_reranker=False, use_hallucination_check=True):
    """Build a fully mocked RAGPipeline for testing."""
    mock_embed = MagicMock()
    mock_embed.provider = "huggingface"
    mock_embed.model_name = "all-MiniLM-L6-v2"
    mock_embed.dimension = 384
    mock_embed.embed_documents.return_value = [[0.1] * 384]
    mock_embed.embed_query.return_value = [0.1] * 384

    mock_store = MagicMock()
    mock_store.count.return_value = 10
    mock_store.add_documents.return_value = ["id-1"]
    mock_store.similarity_search.return_value = [
        (Document(
            page_content="RAG combines retrieval and generation. It retrieves relevant documents and uses them as context.",
            metadata={"source": "test.pdf", "page": 1}
        ), 0.91),
    ]

    mock_llm = MagicMock()
    mock_llm.provider = "ollama"
    mock_llm.model_name = "llama3.2"
    mock_llm.generate.return_value = {
        "answer": "RAG stands for Retrieval-Augmented Generation. It retrieves documents and uses them as context for the LLM.",
        "sources": ["test.pdf"],
        "model": "ollama/llama3.2",
        "num_context_docs": 1,
    }

    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        (Document(
            page_content="RAG combines retrieval and generation. It retrieves relevant documents and uses them as context.",
            metadata={"source": "test.pdf"}
        ), 0.91)
    ]
    mock_retriever.index_for_sparse = MagicMock()

    pipeline = RAGPipeline(
        embedding_model=mock_embed,
        vector_store=mock_store,
        llm_chain=mock_llm,
        retriever=mock_retriever,
        use_reranker=use_reranker,
        use_hallucination_check=use_hallucination_check,
    )
    return pipeline


class TestRAGPipelineGraph:

    def test_query_returns_answer(self):
        pipeline = _make_pipeline()
        result = pipeline.query("What is RAG?")
        assert "answer" in result
        assert len(result["answer"]) > 0

    def test_query_returns_sources(self):
        pipeline = _make_pipeline()
        result = pipeline.query("What is RAG?")
        assert "sources" in result
        assert isinstance(result["sources"], list)

    def test_query_returns_latency(self):
        pipeline = _make_pipeline()
        result = pipeline.query("What is RAG?")
        assert "latency_seconds" in result
        assert result["latency_seconds"] > 0
        assert "node_latencies" in result

    def test_query_with_context(self):
        pipeline = _make_pipeline()
        result = pipeline.query("What is RAG?", return_context=True)
        assert "context" in result
        assert isinstance(result["context"], list)
        assert "content" in result["context"][0]

    def test_hallucination_check_in_result(self):
        pipeline = _make_pipeline(use_hallucination_check=True)
        result = pipeline.query("What is RAG?")
        assert "hallucination_check" in result
        assert result["hallucination_check"] in ("grounded", "hallucinated", None)

    def test_ingest_returns_summary(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("This is a test document about RAG and LangGraph pipelines.")
        pipeline = _make_pipeline()
        summary = pipeline.ingest(str(f))
        assert "chunks" in summary
        assert "vectors_stored" in summary
        assert summary["elapsed_seconds"] >= 0

    def test_get_graph_diagram(self):
        pipeline = _make_pipeline()
        diagram = pipeline.get_graph_diagram()
        assert isinstance(diagram, str)

    def test_empty_retrieval_handled_gracefully(self):
        pipeline = _make_pipeline()
        pipeline.retriever.retrieve.return_value = []
        result = pipeline.query("Unknown topic not in any document")
        assert "answer" in result
        assert "don't have enough information" in result["answer"].lower() or len(result["answer"]) > 0


class TestRAGStateNodes:
    """Unit tests for individual LangGraph nodes."""

    def test_grade_documents_relevant(self):
        pipeline = _make_pipeline()
        state: RAGState = {
            "question": "What is retrieval augmented generation?",
            "rewritten_question": None,
            "retrieved_docs": [
                Document(page_content="Retrieval augmented generation is a technique.", metadata={})
            ],
            "reranked_docs": [],
            "generation": None,
            "sources": [],
            "retrieval_scores": [],
            "num_retries": 0,
            "generation_retries": 0,
            "grading_result": None,
            "hallucination_result": None,
            "latency": {},
            "error": None,
        }
        result = pipeline._node_grade_documents(state)
        assert result["grading_result"] == "relevant"

    def test_grade_documents_no_docs_irrelevant(self):
        pipeline = _make_pipeline()
        state: RAGState = {
            "question": "What is RAG?",
            "rewritten_question": None,
            "retrieved_docs": [],
            "reranked_docs": [],
            "generation": None,
            "sources": [],
            "retrieval_scores": [],
            "num_retries": 0,
            "generation_retries": 0,
            "grading_result": None,
            "hallucination_result": None,
            "latency": {},
            "error": None,
        }
        result = pipeline._node_grade_documents(state)
        assert result["grading_result"] == "irrelevant"

    def test_route_after_grading_relevant_no_reranker(self):
        pipeline = _make_pipeline(use_reranker=False)
        state = {"grading_result": "relevant", "num_retries": 0}
        assert pipeline._route_after_grading(state) == "generate"

    def test_route_after_grading_irrelevant_triggers_rewrite(self):
        pipeline = _make_pipeline()
        state = {"grading_result": "irrelevant", "num_retries": 0}
        assert pipeline._route_after_grading(state) == "rewrite_query"

    def test_route_after_grading_max_retries_reached(self):
        pipeline = _make_pipeline()
        state = {"grading_result": "irrelevant", "num_retries": RAGPipeline.MAX_RETRIEVAL_RETRIES}
        route = pipeline._route_after_grading(state)
        assert route in ("generate", "rerank")

    def test_route_after_hallucination_grounded(self):
        pipeline = _make_pipeline()
        state = {"hallucination_result": "grounded", "generation_retries": 0}
        assert pipeline._route_after_hallucination_check(state) == "end"

    def test_route_after_hallucination_retry(self):
        pipeline = _make_pipeline()
        state = {"hallucination_result": "hallucinated", "generation_retries": 0}
        assert pipeline._route_after_hallucination_check(state) == "regenerate"

    def test_route_after_hallucination_max_retries(self):
        pipeline = _make_pipeline()
        state = {"hallucination_result": "hallucinated", "generation_retries": RAGPipeline.MAX_GENERATION_RETRIES}
        assert pipeline._route_after_hallucination_check(state) == "end"
