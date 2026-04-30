"""
RAG Pipeline — LangGraph Orchestrator
======================================
Implements a stateful, multi-node RAG graph using LangGraph:

  ┌─────────────┐
  │   Retrieve   │
  └──────┬──────┘
         │
  ┌──────▼──────────┐
  │  Grade Documents │  ◄── checks if retrieved docs are relevant
  └──────┬──────────┘
         │
    relevant?
   ┌─────┴──────┐
   │            │
  YES           NO
   │            │
   ▼            ▼
 Rerank    Rewrite Query ──► Retrieve (loop, max 2 retries)
   │
   ▼
 Generate
   │
   ▼
 Hallucination Check  ◄── is answer grounded in context?
   │
  pass?
 ┌──┴──┐
YES    NO
 │      │
 ▼      └──► Generate (retry, max 1)
END
"""

import logging
import time
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Literal
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, END

from src.ingestion.document_loader import DocumentLoader, Document
from src.ingestion.text_splitter import TextSplitter
from src.ingestion.preprocessor import TextPreprocessor
from src.embeddings.embedding_model import EmbeddingModel
from src.vectorstore.vector_db import VectorStore
from src.retrieval.retriever import Retriever
from src.retrieval.reranker import Reranker
from src.generation.llm_chain import LLMChain

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Graph State Definition
# ─────────────────────────────────────────────

class RAGState(TypedDict):
    """Shared state passed between all nodes in the LangGraph pipeline."""
    question: str
    rewritten_question: Optional[str]
    retrieved_docs: List[Document]
    reranked_docs: List[Document]
    generation: Optional[str]
    sources: List[str]
    retrieval_scores: List[tuple]
    num_retries: int
    generation_retries: int
    grading_result: Optional[str]
    hallucination_result: Optional[str]
    latency: Dict[str, float]
    error: Optional[str]


# ─────────────────────────────────────────────
# RAG Pipeline Class
# ─────────────────────────────────────────────

class RAGPipeline:
    """
    Production RAG pipeline built on LangGraph.

    Features:
        - Stateful graph execution with full observability
        - Relevance grading with automatic query rewriting on failure
        - Optional cross-encoder reranking
        - Hallucination detection with generation retry
        - Hybrid retrieval (dense + BM25 RRF)
        - Supports OpenAI, Anthropic, and Ollama

    Usage:
        pipeline = RAGPipeline.from_config("configs/config.yaml")
        pipeline.ingest("./data/raw/")
        result = pipeline.query("What is RAG?")
        print(result["answer"])
    """

    MAX_RETRIEVAL_RETRIES = 2
    MAX_GENERATION_RETRIES = 1

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        llm_chain: LLMChain,
        text_splitter: Optional[TextSplitter] = None,
        preprocessor: Optional[TextPreprocessor] = None,
        retriever: Optional[Retriever] = None,
        reranker: Optional[Reranker] = None,
        use_reranker: bool = False,
        use_hallucination_check: bool = True,
    ):
        self.loader = DocumentLoader()
        self.splitter = text_splitter or TextSplitter(chunk_size=512, chunk_overlap=64)
        self.preprocessor = preprocessor or TextPreprocessor()
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.llm_chain = llm_chain
        self.use_reranker = use_reranker
        self.use_hallucination_check = use_hallucination_check

        self.retriever = retriever or Retriever(
            vector_store=vector_store,
            embedding_model=embedding_model,
            mode="hybrid",
            top_k=5,
        )
        self.reranker = reranker or (Reranker(top_n=3) if use_reranker else None)

        self._graph = self._build_graph()
        logger.info("RAGPipeline (LangGraph) initialized ✓")

    # ──────────────────────────────────────────
    # Graph Construction
    # ──────────────────────────────────────────

    def _build_graph(self) -> Any:
        """Assemble the LangGraph StateGraph."""
        graph = StateGraph(RAGState)

        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("grade_documents", self._node_grade_documents)
        graph.add_node("rewrite_query", self._node_rewrite_query)
        graph.add_node("rerank", self._node_rerank)
        graph.add_node("generate", self._node_generate)
        graph.add_node("check_hallucination", self._node_check_hallucination)

        graph.set_entry_point("retrieve")

        graph.add_edge("retrieve", "grade_documents")

        graph.add_conditional_edges(
            "grade_documents",
            self._route_after_grading,
            {
                "rerank": "rerank",
                "rewrite_query": "rewrite_query",
                "generate": "generate",
            },
        )

        graph.add_edge("rewrite_query", "retrieve")
        graph.add_edge("rerank", "generate")

        if self.use_hallucination_check:
            graph.add_edge("generate", "check_hallucination")
            graph.add_conditional_edges(
                "check_hallucination",
                self._route_after_hallucination_check,
                {
                    "end": END,
                    "regenerate": "generate",
                },
            )
        else:
            graph.add_edge("generate", END)

        return graph.compile()

    # ──────────────────────────────────────────
    # Graph Nodes
    # ──────────────────────────────────────────

    def _node_retrieve(self, state: RAGState) -> RAGState:
        """Node: Retrieve relevant documents from the vector store."""
        t0 = time.time()
        query = state.get("rewritten_question") or state["question"]
        logger.info(f"[retrieve] query={query!r}")
        try:
            results = self.retriever.retrieve(query, top_k=5)
            docs = [doc for doc, _ in results]
            scores = [(doc.metadata.get("source", "?"), round(score, 4)) for doc, score in results]
        except Exception as e:
            logger.error(f"[retrieve] error: {e}")
            docs, scores = [], []
        latency = state.get("latency", {})
        latency["retrieve"] = round(time.time() - t0, 3)
        return {**state, "retrieved_docs": docs, "retrieval_scores": scores, "latency": latency}

    def _node_grade_documents(self, state: RAGState) -> RAGState:
        """
        Node: Grade retrieved documents for relevance.
        Uses keyword-overlap heuristic (swap for LLM grader in production).
        """
        t0 = time.time()
        docs = state.get("retrieved_docs", [])
        question = state.get("rewritten_question") or state["question"]

        if not docs:
            logger.warning("[grade_documents] No documents retrieved.")
            return {**state, "grading_result": "irrelevant",
                    "latency": {**state.get("latency", {}), "grade": 0.0}}

        relevant_docs = []
        q_words = set(question.lower().split())
        for doc in docs:
            doc_words = set(doc.page_content.lower().split())
            overlap = len(q_words & doc_words) / max(len(q_words), 1)
            if overlap > 0.1:
                relevant_docs.append(doc)

        if not relevant_docs and docs:
            relevant_docs = docs

        grading_result = "relevant" if relevant_docs else "irrelevant"
        latency = {**state.get("latency", {}), "grade": round(time.time() - t0, 3)}
        logger.info(f"[grade_documents] {len(relevant_docs)}/{len(docs)} relevant → {grading_result}")
        return {**state, "retrieved_docs": relevant_docs, "grading_result": grading_result, "latency": latency}

    def _node_rewrite_query(self, state: RAGState) -> RAGState:
        """Node: Rewrite the user query to improve retrieval on retry."""
        t0 = time.time()
        question = state["question"]
        retries = state.get("num_retries", 0) + 1
        logger.info(f"[rewrite_query] Rewriting (attempt {retries}): {question!r}")

        rewrite_prompt = (
            f"Rewrite the following question to improve document search retrieval. "
            f"Make it more specific and keyword-rich. Return ONLY the rewritten question.\n\n"
            f"Question: {question}"
        )
        try:
            if self.llm_chain.provider == "ollama":
                rewritten = self.llm_chain._call_ollama(rewrite_prompt).strip().strip('"\'')
            else:
                rewritten = self.llm_chain.generate(rewrite_prompt, [])["answer"].strip().strip('"\'')
        except Exception as e:
            logger.warning(f"[rewrite_query] LLM rewrite failed: {e}. Using original.")
            rewritten = question

        latency = {**state.get("latency", {}), "rewrite": round(time.time() - t0, 3)}
        logger.info(f"[rewrite_query] → {rewritten!r}")
        return {**state, "rewritten_question": rewritten, "num_retries": retries, "latency": latency}

    def _node_rerank(self, state: RAGState) -> RAGState:
        """Node: Rerank retrieved documents using a cross-encoder."""
        t0 = time.time()
        docs = state.get("retrieved_docs", [])
        question = state.get("rewritten_question") or state["question"]

        if not docs or not self.reranker:
            return {**state, "reranked_docs": docs}

        try:
            pairs = [(doc, 1.0) for doc in docs]
            reranked = self.reranker.rerank(question, pairs)
            reranked_docs = [doc for doc, _ in reranked]
        except Exception as e:
            logger.warning(f"[rerank] Reranker failed: {e}. Using original order.")
            reranked_docs = docs

        latency = {**state.get("latency", {}), "rerank": round(time.time() - t0, 3)}
        logger.info(f"[rerank] {len(docs)} → top {len(reranked_docs)}")
        return {**state, "reranked_docs": reranked_docs, "latency": latency}

    def _node_generate(self, state: RAGState) -> RAGState:
        """Node: Generate an answer from context using the LLM."""
        t0 = time.time()
        question = state.get("rewritten_question") or state["question"]
        context_docs = state.get("reranked_docs") or state.get("retrieved_docs", [])
        gen_retries = state.get("generation_retries", 0)

        if not context_docs:
            answer = "I don't have enough information in the provided documents to answer this question."
            sources = []
        else:
            try:
                result = self.llm_chain.generate(question, context_docs)
                answer = result["answer"]
                sources = result["sources"]
            except Exception as e:
                logger.error(f"[generate] LLM error: {e}")
                answer = f"Generation failed: {str(e)}"
                sources = []

        latency = {**state.get("latency", {}), "generate": round(time.time() - t0, 3)}
        logger.info(f"[generate] {len(answer)} chars (gen_retry={gen_retries})")
        return {**state, "generation": answer, "sources": sources,
                "generation_retries": gen_retries, "latency": latency}

    def _node_check_hallucination(self, state: RAGState) -> RAGState:
        """
        Node: Check whether the answer is grounded in context.
        Uses word-overlap heuristic. Replace with an LLM grader for production.
        """
        t0 = time.time()
        answer = state.get("generation", "")
        context_docs = state.get("reranked_docs") or state.get("retrieved_docs", [])

        if not context_docs or not answer:
            result = "grounded"
        else:
            context_text = " ".join(doc.page_content for doc in context_docs).lower()
            answer_words = set(answer.lower().split())
            context_words = set(context_text.split())
            overlap = len(answer_words & context_words) / max(len(answer_words), 1)
            result = "grounded" if overlap > 0.25 else "hallucinated"

        latency = {**state.get("latency", {}), "hallucination_check": round(time.time() - t0, 3)}
        logger.info(f"[check_hallucination] → {result}")
        return {**state, "hallucination_result": result, "latency": latency}

    # ──────────────────────────────────────────
    # Conditional Routing Functions
    # ──────────────────────────────────────────

    def _route_after_grading(self, state: RAGState) -> Literal["rerank", "rewrite_query", "generate"]:
        grading = state.get("grading_result", "relevant")
        retries = state.get("num_retries", 0)
        if grading == "irrelevant" and retries < self.MAX_RETRIEVAL_RETRIES:
            logger.info(f"[route] Docs irrelevant → rewrite_query (retry {retries + 1})")
            return "rewrite_query"
        if self.use_reranker and self.reranker:
            return "rerank"
        return "generate"

    def _route_after_hallucination_check(self, state: RAGState) -> Literal["end", "regenerate"]:
        result = state.get("hallucination_result", "grounded")
        gen_retries = state.get("generation_retries", 0)
        if result == "hallucinated" and gen_retries < self.MAX_GENERATION_RETRIES:
            logger.warning(f"[route] Hallucination detected → regenerate")
            return "regenerate"
        return "end"

    # ──────────────────────────────────────────
    # Public Interface
    # ──────────────────────────────────────────

    def ingest(self, source: Union[str, Path], show_progress: bool = True) -> Dict[str, Any]:
        """
        Ingest documents into the vector store.
        Steps: load → preprocess → chunk → embed → store → index BM25.

        Args:
            source: File path, directory, or URL.

        Returns:
            Ingestion summary dict.
        """
        start = time.time()
        logger.info(f"[ingest] Starting: {source}")

        documents = self.loader.load(source)
        documents = self.preprocessor.process(documents)
        chunks = self.splitter.split_documents(documents)
        embeddings = self.embedding_model.embed_documents(chunks)
        ids = self.vector_store.add_documents(chunks, embeddings)
        self.retriever.index_for_sparse(chunks)

        elapsed = round(time.time() - start, 2)
        summary = {
            "source": str(source),
            "raw_documents": len(documents),
            "chunks": len(chunks),
            "vectors_stored": len(ids),
            "elapsed_seconds": elapsed,
        }
        logger.info(f"[ingest] Done in {elapsed}s → {summary}")
        return summary

    def query(
        self,
        question: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        return_context: bool = False,
    ) -> Dict[str, Any]:
        """
        Run a full RAG query through the LangGraph pipeline.

        Args:
            question:       The user's question.
            top_k:          Number of documents to retrieve.
            filters:        Optional metadata filters.
            return_context: Include retrieved context chunks in response.

        Returns:
            dict with answer, sources, model, latency, node_latencies, and optional context.
        """
        start = time.time()

        initial_state: RAGState = {
            "question": question,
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

        final_state: RAGState = self._graph.invoke(initial_state)

        result = {
            "answer": final_state.get("generation", "No answer generated."),
            "sources": final_state.get("sources", []),
            "model": f"{self.llm_chain.provider}/{self.llm_chain.model_name}",
            "num_context_docs": len(
                final_state.get("reranked_docs") or final_state.get("retrieved_docs", [])
            ),
            "latency_seconds": round(time.time() - start, 3),
            "node_latencies": final_state.get("latency", {}),
            "retrieval_scores": final_state.get("retrieval_scores", []),
            "query_rewritten": final_state.get("rewritten_question"),
            "hallucination_check": final_state.get("hallucination_result"),
        }

        if return_context:
            context_docs = final_state.get("reranked_docs") or final_state.get("retrieved_docs", [])
            result["context"] = [
                {"content": doc.page_content, "metadata": doc.metadata}
                for doc in context_docs
            ]

        logger.info(
            f"[query] Done in {result['latency_seconds']}s | "
            f"retries={final_state.get('num_retries', 0)} | "
            f"hallucination={result['hallucination_check']}"
        )
        return result

    def stream_query(self, question: str, top_k: int = 5):
        """Stream LLM tokens (bypasses LangGraph for streaming compatibility)."""
        results = self.retriever.retrieve(question, top_k=top_k)
        if self.use_reranker and self.reranker and results:
            results = self.reranker.rerank(question, results)
        context_docs = [doc for doc, _ in results]
        yield from self.llm_chain.stream(question, context_docs)

    def get_graph_diagram(self) -> str:
        """Return a Mermaid diagram string of the LangGraph pipeline."""
        try:
            return self._graph.get_graph().draw_mermaid()
        except Exception:
            return "Diagram unavailable. Install: pip install grandalf"

    # ──────────────────────────────────────────
    # Factory: Load from YAML Config
    # ──────────────────────────────────────────

    @classmethod
    def from_config(cls, config_path: str) -> "RAGPipeline":
        """Instantiate a RAGPipeline from a YAML config file."""
        import yaml
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

        emb_cfg = cfg.get("embedding", {})
        vs_cfg = cfg.get("vectorstore", {})
        llm_cfg = cfg.get("llm", {})
        split_cfg = cfg.get("splitter", {})
        ret_cfg = cfg.get("retrieval", {})

        embedding_model = EmbeddingModel(
            provider=emb_cfg.get("provider", "huggingface"),
            model_name=emb_cfg.get("model_name"),
            batch_size=emb_cfg.get("batch_size", 32),
        )
        vector_store = VectorStore(
            backend=vs_cfg.get("backend", "chroma"),
            collection_name=vs_cfg.get("collection_name", "rag_collection"),
            embedding_dim=embedding_model.dimension,
            persist_dir=vs_cfg.get("persist_dir", "./data/vectorstore"),
        )
        llm_chain = LLMChain(
            provider=llm_cfg.get("provider", "ollama"),
            model_name=llm_cfg.get("model_name"),
            temperature=llm_cfg.get("temperature", 0.2),
            max_tokens=llm_cfg.get("max_tokens", 1024),
        )
        splitter = TextSplitter(
            chunk_size=split_cfg.get("chunk_size", 512),
            chunk_overlap=split_cfg.get("chunk_overlap", 64),
            strategy=split_cfg.get("strategy", "recursive"),
        )
        retriever = Retriever(
            vector_store=vector_store,
            embedding_model=embedding_model,
            mode=ret_cfg.get("mode", "hybrid"),
            top_k=ret_cfg.get("top_k", 5),
        )

        use_reranker = ret_cfg.get("use_reranker", False)
        use_hallucination_check = cfg.get("pipeline", {}).get("hallucination_check", True)

        return cls(
            embedding_model=embedding_model,
            vector_store=vector_store,
            llm_chain=llm_chain,
            text_splitter=splitter,
            retriever=retriever,
            use_reranker=use_reranker,
            use_hallucination_check=use_hallucination_check,
        )
