"""Generate Cypher statements for the S2 Entity Graph (Claim nodes).

Aligned with tool_queries.cypher templates 8a and 8b:
  (:Claim {id, verbatim_text, content_types, extracted_metadata,
           confidence, extraction_model, extraction_method, created_at})
  (Claim)-[:EXTRACTED_FROM]->(Chunk)
"""

import hashlib
import json
import logging

logger = logging.getLogger(__name__)


def _param_value(val):
    """Format a value for Cypher parameter representation."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        return json.dumps(val)
    # String — escape quotes
    escaped = str(val).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def claim_id(chunk_id: str, category: str, ordinal: int) -> str:
    """Deterministic claim ID from chunk_id + category + ordinal."""
    raw = f"{chunk_id}:{category}:{ordinal}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def plain_claim_id(chunk_id: str) -> str:
    """Deterministic claim ID for a passthrough (unclassified) chunk."""
    raw = f"{chunk_id}:passthrough:0"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def gen_claim_cypher(
    cid: str,
    chunk_id: str,
    verbatim_text: str,
    content_types: list[str],
    extracted_metadata: dict,
    confidence: float,
    extraction_model: str,
) -> str:
    """Generate MERGE for a classified Claim node + EXTRACTED_FROM relationship.

    Matches tool_queries.cypher template 8a.
    """
    metadata_json = json.dumps(extracted_metadata, ensure_ascii=False)
    lines = [
        f"MERGE (cl:Claim {{id: {_param_value(cid)}}})",
        f"SET cl.verbatim_text = {_param_value(verbatim_text)},",
        f"    cl.content_types = {_param_value(content_types)},",
        f"    cl.extracted_metadata = {_param_value(metadata_json)},",
        f"    cl.confidence = {confidence},",
        f"    cl.extraction_model = {_param_value(extraction_model)},",
        f"    cl.extraction_method = 'llm_structured',",
        f"    cl.created_at = datetime()",
        f"WITH cl",
        f"MATCH (src:Chunk {{id: {_param_value(chunk_id)}}})",
        f"MERGE (cl)-[:EXTRACTED_FROM]->(src);",
    ]
    return "\n".join(lines)


def gen_plain_claim_cypher(
    cid: str,
    chunk_id: str,
    text: str,
) -> str:
    """Generate MERGE for a passthrough Claim node (no classification).

    Matches tool_queries.cypher template 8b.
    """
    lines = [
        f"MERGE (cl:Claim {{id: {_param_value(cid)}}})",
        f"SET cl.verbatim_text = {_param_value(text)},",
        f"    cl.content_types = [],",
        f"    cl.confidence = 1.0,",
        f"    cl.extraction_method = 'passthrough',",
        f"    cl.created_at = datetime()",
        f"WITH cl",
        f"MATCH (src:Chunk {{id: {_param_value(chunk_id)}}})",
        f"MERGE (cl)-[:EXTRACTED_FROM]->(src);",
    ]
    return "\n".join(lines)


def gen_constraint_cypher() -> list[str]:
    """S2 constraint statements."""
    return [
        "CREATE CONSTRAINT claim_id IF NOT EXISTS FOR (cl:Claim) REQUIRE cl.id IS UNIQUE;",
    ]


def gen_fulltext_index_cypher() -> list[str]:
    """Fulltext index for Claim verbatim_text search."""
    return [
        (
            "CREATE FULLTEXT INDEX claim_fulltext_index IF NOT EXISTS\n"
            "FOR (cl:Claim)\n"
            "ON EACH [cl.verbatim_text];"
        ),
    ]
