"""
LLM Generation Chain Module
Supports OpenAI, Anthropic, and Ollama for answer generation with context.
"""

import logging
import os
from typing import List, Optional, Generator
from src.ingestion.document_loader import Document

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question based ONLY on the provided context.
If the context does not contain enough information to answer the question, say:
"I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""

CHAT_SYSTEM_PROMPT = """You are a knowledgeable AI assistant. Use the provided context to answer questions accurately.
Be concise, factual, and cite relevant parts of the context when helpful.
If the answer is not in the context, clearly say so."""


class LLMChain:
    """
    Generates answers from retrieved context using an LLM.

    Providers:
        - openai:    GPT-4o, GPT-4-turbo, GPT-3.5-turbo
        - anthropic: Claude 3 Sonnet / Haiku / Opus
        - ollama:    Any local Ollama model (llama3, mistral, etc.)

    Example:
        chain = LLMChain(provider="openai", model_name="gpt-4o")
        answer = chain.generate(query, retrieved_docs)
    """

    def __init__(
        self,
        provider: str = "ollama",
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        prompt_template: Optional[str] = None,
    ):
        """
        Args:
            provider:        LLM provider: 'openai', 'anthropic', 'ollama'.
            model_name:      Model name. Defaults per provider if not set.
            api_key:         API key (for openai/anthropic).
            temperature:     Sampling temperature (0.0–1.0).
            max_tokens:      Max tokens in the generated response.
            prompt_template: Custom prompt template with {context} and {question} placeholders.
        """
        self.provider = provider.lower()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompt_template = prompt_template or PROMPT_TEMPLATE
        self.api_key = api_key

        _defaults = {
            "openai": "gpt-4o",
            "anthropic": "claude-3-5-sonnet-20241022",
            "ollama": "llama3.2",
        }
        self.model_name = model_name or _defaults.get(self.provider, "llama3.2")
        self._client = None
        self._init_client()

    def _init_client(self):
        if self.provider == "openai":
            try:
                from openai import OpenAI
                key = self.api_key or os.getenv("OPENAI_API_KEY")
                if not key:
                    raise ValueError("OPENAI_API_KEY is not set.")
                self._client = OpenAI(api_key=key)
                logger.info(f"OpenAI client initialized: {self.model_name}")
            except ImportError:
                raise ImportError("openai required. Run: pip install openai")

        elif self.provider == "anthropic":
            try:
                import anthropic
                key = self.api_key or os.getenv("ANTHROPIC_API_KEY")
                if not key:
                    raise ValueError("ANTHROPIC_API_KEY is not set.")
                self._client = anthropic.Anthropic(api_key=key)
                logger.info(f"Anthropic client initialized: {self.model_name}")
            except ImportError:
                raise ImportError("anthropic required. Run: pip install anthropic")

        elif self.provider == "ollama":
            logger.info(f"Using Ollama model: {self.model_name} (ensure Ollama is running)")
        else:
            raise ValueError(f"Unknown provider: {self.provider}. Choose: openai, anthropic, ollama")

    def generate(self, query: str, context_docs: List[Document]) -> dict:
        """
        Generate an answer from the query and retrieved context.

        Args:
            query:        User's question.
            context_docs: List of retrieved Document objects.

        Returns:
            dict with keys: 'answer', 'sources', 'model', 'num_context_docs'
        """
        context = self._format_context(context_docs)
        prompt = self.prompt_template.format(context=context, question=query)

        if self.provider == "openai":
            answer = self._call_openai(prompt)
        elif self.provider == "anthropic":
            answer = self._call_anthropic(prompt)
        elif self.provider == "ollama":
            answer = self._call_ollama(prompt)
        else:
            answer = "Provider not configured."

        sources = list({doc.metadata.get("source", "unknown") for doc in context_docs})
        return {
            "answer": answer,
            "sources": sources,
            "model": f"{self.provider}/{self.model_name}",
            "num_context_docs": len(context_docs),
        }

    def _format_context(self, docs: List[Document]) -> str:
        parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "")
            page_str = f" (page {page})" if page else ""
            parts.append(f"[{i}] Source: {source}{page_str}\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    def _call_openai(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()

    def _call_anthropic(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            system=CHAT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()

    def _call_ollama(self, prompt: str) -> str:
        import requests
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=120)
        response.raise_for_status()
        return response.json().get("response", "").strip()

    def stream(self, query: str, context_docs: List[Document]) -> Generator[str, None, None]:
        """Stream tokens for real-time output (OpenAI and Ollama only)."""
        context = self._format_context(context_docs)
        prompt = self.prompt_template.format(context=context, question=query)

        if self.provider == "openai":
            stream = self._client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

        elif self.provider == "ollama":
            import requests, json
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": True,
                "options": {"temperature": self.temperature},
            }
            with requests.post("http://localhost:11434/api/generate", json=payload, stream=True, timeout=120) as r:
                for line in r.iter_lines():
                    if line:
                        data = json.loads(line)
                        yield data.get("response", "")
        else:
            yield self.generate(query, context_docs)["answer"]
