# RAG Pipeline 🔍🤖

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-orange)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-blue)](tests/)

> A **production-grade Retrieval-Augmented Generation (RAG) pipeline** built from scratch using **LangGraph**, featuring hybrid retrieval, cross-encoder reranking, hallucination detection, and a FastAPI serving layer.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Configuration](#-configuration)
- [API Reference](#-api-reference)
- [Evaluation](#-evaluation)
- [Docker](#-docker)
- [Tech Stack](#-tech-stack)

---

## 🧠 Overview

This project implements a full RAG pipeline powered by **LangGraph's stateful graph execution**. Unlike simple chain-based approaches, this pipeline uses a multi-node graph with:

- **Automatic query rewriting** when retrieved documents are irrelevant
- **Hallucination detection** with generation retry
- **Hybrid retrieval** (dense vector search + BM25 sparse search fused via RRF)
- **Optional cross-encoder reranking** for precision improvement
- **Multi-provider LLM support** (OpenAI, Anthropic, Ollama)
- **Multi-format document ingestion** (PDF, DOCX, TXT, HTML, URLs)

---

## 🏗️ Architecture

The pipeline is modeled as a **LangGraph StateGraph** where each step is an independent node with shared typed state:

```
                        ┌─────────────┐
                        │   RETRIEVE   │  ← dense + BM25 hybrid search
                        └──────┬──────┘
                               │
                        ┌──────▼──────────┐
                        │ GRADE DOCUMENTS  │  ← relevance scoring
                        └──────┬──────────┘
                               │
                          relevant?
                         ┌─────┴──────┐
                        YES           NO
                         │             │
                         ▼             ▼
                       RERANK    REWRITE QUERY ──► RETRIEVE (max 2 retries)
                         │
                         ▼
                       GENERATE  ← LLM answer generation
                         │
                         ▼
                  HALLUCINATION CHECK
                         │
                      grounded?
                    ┌────┴────┐
                   YES        NO
                    │          │
                    ▼          └──► GENERATE (max 1 retry)
                   END
```

### Node Descriptions

| Node | Description |
|------|-------------|
| `retrieve` | Runs hybrid (dense + BM25 RRF) retrieval from vector store |
| `grade_documents` | Scores retrieved docs for relevance to the query |
| `rewrite_query` | Uses LLM to rephrase query for better retrieval |
| `rerank` | Cross-encoder reranking for precision (optional) |
| `generate` | Calls LLM with context to produce a grounded answer |
| `check_hallucination` | Verifies answer is grounded in retrieved context |

---

## ✨ Features

- 🔁 **Stateful graph execution** via LangGraph — each query is a full graph traversal
- 🔍 **Hybrid retrieval** — dense vector search + BM25 keyword search fused with Reciprocal Rank Fusion (RRF)
- 🔁 **Self-correcting loop** — auto rewrites query and retries if docs are irrelevant
- 🔁 **Hallucination guard** — re-generates if answer isn't grounded in context
- 📄 **Multi-format ingestion** — PDF, DOCX, TXT, CSV, HTML, web URLs
- 🧩 **Pluggable backends** — swap embeddings, vector store, or LLM via config
- 🚀 **FastAPI REST API** — with streaming, OpenAPI docs, and health checks
- 📊 **RAGAS evaluation** — faithfulness, relevancy, context precision, recall
- 🐳 **Docker + Compose** — one-command deployment with Qdrant

---

## 📁 Project Structure

```
rag-pipeline/
├── src/
│   ├── ingestion/
│   │   ├── document_loader.py    # Multi-format document loading
│   │   ├── text_splitter.py      # Recursive / sentence / token chunking
│   │   └── preprocessor.py       # Text cleaning and normalization
│   ├── embeddings/
│   │   └── embedding_model.py    # OpenAI / HuggingFace / Ollama embeddings
│   ├── vectorstore/
│   │   └── vector_db.py          # ChromaDB / Qdrant / FAISS backends
│   ├── retrieval/
│   │   ├── retriever.py          # Dense + sparse hybrid retriever (RRF)
│   │   └── reranker.py           # Cross-encoder / Cohere reranker
│   ├── generation/
│   │   └── llm_chain.py          # LLM generation (OpenAI / Anthropic / Ollama)
│   ├── evaluation/
│   │   └── ragas_eval.py         # RAGAS-based evaluation pipeline
│   └── pipeline.py               # ✨ LangGraph orchestrator (main pipeline)
├── api/
│   ├── main.py                   # FastAPI app + lifespan startup
│   ├── routes/
│   │   ├── ingest.py             # POST /ingest/
│   │   └── query.py              # POST /query/, POST /query/stream
│   └── models/
│       └── schemas.py            # Pydantic request/response models
├── tests/
│   ├── test_ingestion.py         # Unit tests for ingestion
│   ├── test_retrieval.py         # Unit tests for retrieval
│   └── test_pipeline.py          # End-to-end graph tests
├── notebooks/                    # Jupyter exploration notebooks
├── configs/
│   └── config.yaml               # Full pipeline configuration
├── data/
│   ├── raw/                      # Drop your documents here
│   └── processed/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/farman/rag-pipeline.git
cd rag-pipeline

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys (or just use Ollama — no key needed)
```

### 3. Configure the Pipeline

Edit `configs/config.yaml` to choose your providers:

```yaml
embedding:
  provider: huggingface          # Free, runs locally
  model_name: sentence-transformers/all-MiniLM-L6-v2

llm:
  provider: ollama               # Free, runs locally
  model_name: llama3.2

vectorstore:
  backend: chroma                # Local persistent store
```

### 4. Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

### 5. Ingest Documents

```bash
curl -X POST http://localhost:8000/ingest/ \
  -H "Content-Type: application/json" \
  -d '{"source": "./data/raw/your_document.pdf"}'
```

### 6. Query

```bash
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main topic of this document?", "top_k": 5}'
```

### 7. Use in Python

```python
from src.pipeline import RAGPipeline

# Load from config
pipeline = RAGPipeline.from_config("configs/config.yaml")

# Ingest documents
pipeline.ingest("./data/raw/")

# Query
result = pipeline.query("What is retrieval-augmented generation?", return_context=True)

print(result["answer"])
print("Sources:", result["sources"])
print("Node latencies:", result["node_latencies"])
print("Query rewritten:", result["query_rewritten"])
print("Hallucination check:", result["hallucination_check"])
```

---

## ⚙️ Configuration

All settings live in `configs/config.yaml`:

```yaml
pipeline:
  hallucination_check: true
  max_retrieval_retries: 2

embedding:
  provider: huggingface            # openai | huggingface | ollama
  model_name: sentence-transformers/all-MiniLM-L6-v2

vectorstore:
  backend: chroma                  # chroma | qdrant | faiss
  collection_name: rag_collection
  persist_dir: ./data/vectorstore

retrieval:
  mode: hybrid                     # dense | sparse | hybrid
  top_k: 5
  use_reranker: false

llm:
  provider: ollama                 # openai | anthropic | ollama
  model_name: llama3.2
  temperature: 0.2
  max_tokens: 1024
```

### Provider Combinations

| Embedding | Vector Store | LLM | Use Case |
|-----------|-------------|-----|----------|
| HuggingFace | ChromaDB | Ollama | 100% local, no API keys |
| OpenAI | Qdrant | GPT-4o | Production, best quality |
| HuggingFace | Qdrant | Ollama | Local + scalable store |
| OpenAI | FAISS | Anthropic | In-memory, fast prototyping |

---

## 📡 API Reference

### `POST /ingest/`
Ingest documents into the vector store.

```json
{
  "source": "./data/raw/document.pdf"
}
```

**Response:**
```json
{
  "source": "./data/raw/document.pdf",
  "raw_documents": 12,
  "chunks": 87,
  "vectors_stored": 87,
  "elapsed_seconds": 4.2,
  "status": "success"
}
```

---

### `POST /query/`
Run a RAG query.

```json
{
  "question": "What are the key findings?",
  "top_k": 5,
  "return_context": true
}
```

**Response:**
```json
{
  "answer": "The key findings show...",
  "sources": ["document.pdf"],
  "model": "ollama/llama3.2",
  "num_context_docs": 4,
  "latency_seconds": 2.13,
  "node_latencies": {
    "retrieve": 0.12,
    "grade": 0.01,
    "generate": 1.98,
    "hallucination_check": 0.01
  },
  "query_rewritten": null,
  "hallucination_check": "grounded"
}
```

---

### `POST /query/stream`
Stream answer tokens via Server-Sent Events.

```bash
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain the results"}'
```

---

### `GET /health`
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "vectorstore_count": 87,
  "embedding_provider": "huggingface",
  "llm_provider": "ollama"
}
```

---

## 📊 Evaluation

Run RAGAS evaluation on your pipeline:

```python
from src.evaluation.ragas_eval import RAGEvaluator, EvaluationSample

evaluator = RAGEvaluator()

samples = [
    EvaluationSample(
        question="What is RAG?",
        answer="RAG is a technique that retrieves documents and uses them as context...",
        contexts=["RAG stands for Retrieval-Augmented Generation..."],
        ground_truth="Retrieval-Augmented Generation combines retrieval and generation."
    )
]

report = evaluator.evaluate(samples)
print(report)
# ══════════════════════════════════════════
# RAG Evaluation Report
# ══════════════════════════════════════════
#   faithfulness             : 0.9125
#   answer_relevancy         : 0.8740
#   context_precision        : 0.8912
#   context_recall           : 0.8560
#   answer_correctness       : 0.8800
#   average_score            : 0.8834
# ══════════════════════════════════════════
```

---

## 🐳 Docker

### Run with Docker Compose (API + Qdrant)

```bash
docker-compose up --build
```

This starts:
- **RAG API** at `http://localhost:8000`
- **Qdrant** vector store at `http://localhost:6333`

### Run API only

```bash
docker build -t rag-pipeline .
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=sk-... \
  -v $(pwd)/data:/app/data \
  rag-pipeline
```

---

## 🧪 Tests

```bash
# Run all tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=html

# Run specific module
pytest tests/test_pipeline.py -v
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Graph Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| Embeddings | sentence-transformers / OpenAI / Ollama |
| Vector Store | ChromaDB / Qdrant / FAISS |
| Sparse Retrieval | BM25 (rank-bm25) |
| Reranking | Cross-Encoder / Cohere Rerank |
| LLM Generation | OpenAI GPT-4o / Anthropic Claude / Ollama |
| Evaluation | RAGAS |
| API | FastAPI + Uvicorn |
| Containerization | Docker + Docker Compose |
| Testing | pytest + pytest-cov |

---

## 📄 License

MIT License — feel free to use, modify, and distribute.

---

<p align="center">Built with ❤️ by <strong>Farman</strong></p>
