"""Embedding model wrappers for the S1 document graph pipeline.

Supported backends:
  - LocalEmbedder  — local sentence-transformers model (default: BGE-large-en-v1.5)
  - OpenAIEmbedder — OpenAI embeddings API (text-embedding-3-small / text-embedding-3-large)

Use make_embedder() to select a backend at runtime.
"""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# Default local model path relative to project root
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "embedding" / "bge-large-en-v1.5"

# BGE models recommend this prefix for retrieval tasks
BGE_QUERY_PREFIX = "Represent this sentence: "

# OpenAI model → native embedding dimension
_OPENAI_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
DEFAULT_OPENAI_MODEL = "text-embedding-3-small"


class LocalEmbedder:
    """Wrapper around a local sentence-transformers model."""

    def __init__(self, model_path: Path | str | None = None):
        from sentence_transformers import SentenceTransformer

        path = str(model_path or DEFAULT_MODEL_PATH)
        logger.info("Loading embedding model from %s", path)
        self.model = SentenceTransformer(path)
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info("Model loaded — dimension: %d", self.dimension)

    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Embed a batch of texts. Returns list of float vectors."""
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_single(self, text: str) -> list[float]:
        """Embed a single text string."""
        return self.embed([text])[0]


class OpenAIEmbedder:
    """Embedding via the OpenAI embeddings API.

    Supported models:
      text-embedding-3-small  — 1536-d, low cost (default)
      text-embedding-3-large  — 3072-d, highest quality
      text-embedding-ada-002  — 1536-d, legacy

    The API key is read from the OPENAI_API_KEY environment variable when
    not supplied explicitly.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_OPENAI_MODEL,
    ):
        from openai import OpenAI

        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "OpenAI API key required — pass api_key= or set OPENAI_API_KEY env var"
            )
        self.client = OpenAI(api_key=key)
        self.model = model
        self.dimension = _OPENAI_DIMENSIONS.get(model, 1536)
        logger.info(
            "OpenAI embedder initialised — model: %s, dimension: %d",
            model,
            self.dimension,
        )

    def embed(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
        """Embed a batch of texts, paging through the API in batches.

        The API returns results keyed by index, so we sort before collecting
        to guarantee the output order matches the input order.
        """
        if not texts:
            return []
        results: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.embeddings.create(input=batch, model=self.model)
            batch_results = sorted(response.data, key=lambda x: x.index)
            results.extend(item.embedding for item in batch_results)
        return results

    def embed_single(self, text: str) -> list[float]:
        """Embed a single text string."""
        return self.embed([text])[0]


def make_embedder(
    model: str = "local",
    model_path: str | None = None,
    openai_api_key: str | None = None,
    openai_model: str = DEFAULT_OPENAI_MODEL,
) -> "LocalEmbedder | OpenAIEmbedder":
    """Return the appropriate embedder based on model selection.

    Args:
        model: 'local' for sentence-transformers BGE model, 'openai' for the
               OpenAI embeddings API.
        model_path: Path to local model directory (local backend only).
        openai_api_key: OpenAI API key (openai backend only; falls back to
                        the OPENAI_API_KEY environment variable).
        openai_model: OpenAI model name (openai backend only).

    Returns:
        Configured LocalEmbedder or OpenAIEmbedder instance.
    """
    if model == "openai":
        return OpenAIEmbedder(api_key=openai_api_key, model=openai_model)
    return LocalEmbedder(model_path)
