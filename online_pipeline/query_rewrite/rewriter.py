"""Query rewriter: rewrites or expands user queries before embedding.

Uses an LLM to produce a more retrieval-friendly version of the
original query (e.g. HyDE, step-back prompting, or simple expansion).
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a search query optimiser. "
    "Rewrite the user's question as a single, concise, self-contained "
    "search query that will retrieve the most relevant documents. "
    "Return only the rewritten query, nothing else."
)


class QueryRewriter:
    """Rewrite a raw user query into a retrieval-optimised query.

    Falls back to the original query when the LLM call fails or when
    no API key is configured.
    """

    def __init__(self, provider: str = "groq", model: str = "openai/gpt-oss-20b") -> None:
        self.provider = provider
        self.model = model

    def rewrite(self, query: str) -> str:
        """Return a rewritten version of *query*.

        Args:
            query: Raw user input query.

        Returns:
            Rewritten query string (or the original on failure).
        """
        try:
            rewritten = self._call_llm(query).strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Query rewrite failed (%s); using original.", exc)
            return query
        if not rewritten:
            logger.warning("Query rewrite returned nothing; using original.")
            return query
        return rewritten

    def _call_llm(self, query: str) -> str:
        from online_pipeline.llm.llm_client import LLMClient

        client = LLMClient(
            provider=self.provider,
            model=self.model,
            temperature=0.0,
            # Reasoning models (gpt-oss, Gemini 3) spend output tokens thinking first;
            # a tight cap leaves an empty reply.
            max_tokens=1024,
        )
        return client.complete(_SYSTEM_PROMPT, query)
