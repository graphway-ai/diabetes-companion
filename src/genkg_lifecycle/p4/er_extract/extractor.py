"""Schema-constrained entity extraction using an OpenAI-compatible API.

Supports two modes:
  - Batched (default): all 12 categories × N chunks per API call.
    Batch size is computed from model's max context window.
  - Unbatched: 1 category × 1 chunk per call (for debugging).

Token budget calculation:
  input_budget  = max_context × (1 - output_ratio)
  output_budget = max_context × output_ratio
  batch_size    = (input_budget - fixed_prompt_tokens) / avg_chunk_tokens
"""

import json
import logging
import time
from datetime import datetime, timezone

from openai import OpenAI

from prompts import (
    build_batch_messages,
    build_extraction_messages,
    compute_batch_size,
    estimate_batch_input_tokens,
)
from schemas import CATEGORIES

logger = logging.getLogger(__name__)


class ChunkExtractor:
    """Extract structured claims from chunk text via LLM."""

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "not-needed",
        model: str = "gpt-4o",
        max_context: int = 128_000,
        output_ratio: float = 0.4,
        rate_limit_delay: float = 0.1,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.max_context = max_context
        self.output_ratio = output_ratio
        self.delay = rate_limit_delay

    def extract_batch(self, chunks: list[dict]) -> list[dict]:
        """Extract all 12 categories from multiple chunks in batched API calls.

        Computes batch size from max_context, capped at MAX_BATCH_CHUNKS to
        prevent output truncation (each chunk produces 12 categories of output).

        Args:
            chunks: List of dicts with "chunk_id" and "text" keys.

        Returns:
            List of per-chunk result dicts.
        """
        if not chunks:
            return []

        # Cap batch size to prevent output token overflow
        MAX_BATCH_CHUNKS = 20
        batch_size = min(
            compute_batch_size(chunks, self.max_context, self.output_ratio),
            MAX_BATCH_CHUNKS,
        )
        n_calls = (len(chunks) + batch_size - 1) // batch_size
        logger.info(
            "Batch extraction: %d chunks, batch_size=%d (cap=%d), estimated %d API call(s) "
            "(max_context=%d, output_ratio=%.1f)",
            len(chunks), batch_size, MAX_BATCH_CHUNKS, n_calls,
            self.max_context, self.output_ratio,
        )

        all_results = []
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            batch_num = (i // batch_size) + 1
            input_tokens = estimate_batch_input_tokens(batch)
            logger.info(
                "  Batch %d/%d: %d chunk(s), ~%d input tokens",
                batch_num, n_calls, len(batch), input_tokens,
            )

            messages = build_batch_messages(batch)
            raw = self._call_llm(messages)

            if raw is None:
                # Fallback: process each chunk individually
                logger.warning("Batch call failed, falling back to per-chunk extraction")
                for c in batch:
                    result = self.extract_chunk(c["chunk_id"], c["text"])
                    all_results.append(result)
                continue

            parsed = self._parse_batch_response(raw, batch)
            all_results.extend(parsed)

        return all_results

    def extract_chunk(
        self,
        chunk_id: str,
        chunk_text: str,
        categories: list[str] | None = None,
    ) -> dict:
        """Extract categories from a single chunk (unbatched, one call per category).

        Used as fallback or when --no-batch is set.
        """
        if categories is None:
            categories = CATEGORIES

        extractions: dict[str, list[dict]] = {}
        matched_categories: list[str] = []

        for category in categories:
            items = self._extract_category(chunk_text, category)
            if items:
                extractions[category] = items
                matched_categories.append(category)

        return {
            "chunk_id": chunk_id,
            "classifications": matched_categories,
            "extractions": extractions,
            "model": self.model,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _extract_category(self, chunk_text: str, category: str) -> list[dict]:
        """Extract items for a single category. Returns [] if nothing found."""
        messages = build_extraction_messages(category, chunk_text)
        raw = self._call_llm(messages)
        if raw is None:
            return []
        return self._parse_items(raw, category)

    def _call_llm(self, messages: list[dict], retries: int = 3) -> str | None:
        """Make a single LLM API call with retry and rate limiting."""
        for attempt in range(retries):
            try:
                time.sleep(self.delay)
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0.0,
                )
                content = response.choices[0].message.content
                usage = response.usage
                if usage:
                    logger.debug(
                        "  API usage: %d prompt + %d completion = %d total tokens",
                        usage.prompt_tokens, usage.completion_tokens, usage.total_tokens,
                    )
                return content
            except Exception as e:
                wait = 2 ** attempt
                logger.warning(
                    "API call failed (attempt %d/%d): %s — retrying in %ds",
                    attempt + 1, retries, e, wait,
                )
                time.sleep(wait)
        logger.error("API call failed after %d retries", retries)
        return None

    def _parse_batch_response(
        self, raw: str, batch: list[dict]
    ) -> list[dict]:
        """Parse a batched response keyed by chunk_id."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Invalid JSON from batch response: %.200s", raw)
            # Fallback to per-chunk
            results = []
            for c in batch:
                results.append(self.extract_chunk(c["chunk_id"], c["text"]))
            return results

        if not isinstance(data, dict):
            logger.warning("Batch response is not a dict, falling back")
            return [self.extract_chunk(c["chunk_id"], c["text"]) for c in batch]

        results = []
        for chunk in batch:
            cid = chunk["chunk_id"]
            chunk_data = data.get(cid, {})

            if not isinstance(chunk_data, dict):
                # Try without quotes or with partial match
                chunk_data = {}
                for key in data:
                    if cid in key:
                        chunk_data = data[key]
                        break

            extractions: dict[str, list[dict]] = {}
            matched: list[str] = []

            for category in CATEGORIES:
                items_raw = chunk_data.get(category, [])
                if not isinstance(items_raw, list):
                    continue
                valid_items = self._validate_items(items_raw, category)
                if valid_items:
                    extractions[category] = valid_items
                    matched.append(category)

            results.append({
                "chunk_id": cid,
                "classifications": matched,
                "extractions": extractions,
                "model": self.model,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        return results

    def _parse_items(self, raw: str, category: str) -> list[dict]:
        """Parse JSON response for a single-category call."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Invalid JSON from LLM for %s: %.100s", category, raw)
            return []

        if isinstance(data, dict):
            items = data.get("items", data.get("results", []))
        elif isinstance(data, list):
            items = data
        else:
            return []

        if not isinstance(items, list):
            return []

        return self._validate_items(items, category)

    def _validate_items(self, items: list, category: str) -> list[dict]:
        """Validate extracted items — each must have verbatim_text."""
        valid = []
        for item in items:
            if not isinstance(item, dict):
                continue
            if not item.get("verbatim_text"):
                logger.debug(
                    "Skipping %s item without verbatim_text: %s",
                    category, str(item)[:100],
                )
                continue
            valid.append(item)
        return valid
