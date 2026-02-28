"""LLM prompt templates for schema-constrained entity extraction.

Supports two modes:
  - Single-category per call (original, for debugging)
  - Batched: all 12 categories × N chunks in one call (default, optimised)

The LLM returns a JSON object keyed by chunk_id, each value keyed by category.
"""

from schemas import CATEGORIES, EXTRACTION_SCHEMAS


EXTRACTION_SYSTEM_PROMPT = """\
You are a precise medical information extraction system. Your task is to \
extract structured data from diabetes health education text.

Rules:
1. Only extract information that is EXPLICITLY stated in the text.
2. Do NOT infer, assume, or add information not present in the source.
3. The "verbatim_text" field MUST contain the exact sentence(s) from the \
source text that support the extraction. Copy the text exactly — do not \
paraphrase.
4. If a field value is not explicitly stated, set it to null.
5. Preserve original units, numbers, and formatting exactly as written.
6. If the text contains NO information matching a category, return an \
empty array [] for that category.
7. One chunk may contain multiple items of the same category — extract all \
of them as separate objects in that category's array.

You MUST respond with valid JSON only. No markdown, no explanation."""


def _render_schema_fields(category: str) -> str:
    """Render the schema fields as a JSON template string for the prompt."""
    schema = EXTRACTION_SCHEMAS[category]
    lines = []
    for field_name, field_def in schema["fields"].items():
        ftype = field_def["type"]
        desc = field_def["description"]
        req = " (REQUIRED)" if field_def.get("required") else ""
        lines.append(f'    "{field_name}": "<{ftype}>{req} — {desc}"')
    return "{\n" + ",\n".join(lines) + "\n  }"


def _render_all_schemas() -> str:
    """Render all 12 category schemas as a compact reference block."""
    parts = []
    for cat in CATEGORIES:
        schema = EXTRACTION_SCHEMAS[cat]
        fields = schema["fields"]
        field_strs = []
        for fname, fdef in fields.items():
            req = "*" if fdef.get("required") else ""
            field_strs.append(f"{fname}{req}: {fdef['type']}")
        parts.append(f"  {cat} — {schema['description']}\n    Fields: {', '.join(field_strs)}")
    return "\n".join(parts)


ALL_SCHEMAS_BLOCK = _render_all_schemas()

# Token estimate for the fixed parts (system prompt + schema block)
# ~4 chars per token heuristic
_FIXED_PROMPT_CHARS = len(EXTRACTION_SYSTEM_PROMPT) + len(ALL_SCHEMAS_BLOCK) + 500  # overhead
FIXED_PROMPT_TOKENS = _FIXED_PROMPT_CHARS // 4


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token."""
    return max(1, len(text) // 4)


def build_extraction_messages(
    category: str, chunk_text: str
) -> list[dict]:
    """Build messages for a single category extraction call (unbatched)."""
    schema = EXTRACTION_SCHEMAS[category]
    schema_template = _render_schema_fields(category)

    user_prompt = f"""\
Category: {category}
Description: {schema["description"]}

Extract all instances of "{category}" from the text below. Return a JSON \
object with an "items" array. Each item must match this schema:

  {schema_template}

If no {category} information is found, return: {{"items": []}}

--- SOURCE TEXT ---
{chunk_text}
--- END TEXT ---"""

    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_batch_messages(
    chunks: list[dict],
) -> list[dict]:
    """Build messages for extracting all 12 categories from multiple chunks.

    Args:
        chunks: List of dicts with "chunk_id" and "text" keys.

    Returns:
        Messages list for a single API call.

    Expected response shape:
        {
          "<chunk_id_1>": {
            "ReferenceRange": [...],
            "DosageInstruction": [],
            ...
          },
          "<chunk_id_2>": { ... }
        }
    """
    chunk_blocks = []
    for c in chunks:
        chunk_blocks.append(f'[CHUNK id="{c["chunk_id"]}"]\n{c["text"]}\n[/CHUNK]')
    chunks_text = "\n\n".join(chunk_blocks)

    user_prompt = f"""\
Extract structured information from the chunks below across ALL of these \
categories. For each chunk, return a JSON object keyed by category name, \
where each value is an array of extracted items (or [] if none found).

CATEGORIES AND SCHEMAS:
{ALL_SCHEMAS_BLOCK}

Each extracted item MUST include a "verbatim_text" field with the exact \
sentence(s) from the source chunk.

Return a JSON object keyed by chunk_id:
{{
  "<chunk_id>": {{
    "ReferenceRange": [{{...}}],
    "DosageInstruction": [],
    ...all 12 categories...
  }}
}}

--- CHUNKS ---
{chunks_text}
--- END CHUNKS ---"""

    return [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def estimate_batch_input_tokens(chunks: list[dict]) -> int:
    """Estimate total input tokens for a batch of chunks."""
    chunk_text_chars = sum(len(c.get("text", "")) + 40 for c in chunks)  # +40 for CHUNK tags
    return FIXED_PROMPT_TOKENS + (chunk_text_chars // 4)


def compute_batch_size(
    chunks: list[dict],
    max_context: int,
    output_ratio: float = 0.4,
) -> int:
    """Compute optimal batch size given model context window.

    Reserves `output_ratio` of max_context for output tokens.
    Fills remaining budget with as many chunks as fit.

    Args:
        chunks: All chunks to process (used for average size estimation).
        max_context: Model's max context window in tokens.
        output_ratio: Fraction of context reserved for output (default 0.4).

    Returns:
        Optimal number of chunks per batch (minimum 1).
    """
    input_budget = int(max_context * (1.0 - output_ratio))
    fixed = FIXED_PROMPT_TOKENS

    if not chunks:
        return 1

    # Average chunk token size
    avg_chunk_tokens = sum(estimate_tokens(c.get("text", "")) + 10 for c in chunks) / len(chunks)
    # +10 for CHUNK tags and id

    available = input_budget - fixed
    if available <= 0:
        return 1

    batch_size = max(1, int(available / avg_chunk_tokens))

    return batch_size
