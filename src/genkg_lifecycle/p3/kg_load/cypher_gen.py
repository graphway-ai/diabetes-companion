"""Generate Cypher statements for the S1 Document Graph.

Graph Schema (aligned with tool_queries.cypher):
  (:Document {id, uri, content_type, title, extracted_at,
              extractor, page_count, word_count, checksum})
  (:Section  {id, title, heading_level, document_id, ordinal, embedding})
  (:Chunk    {id, type, text, list_type, page, block_index,
              document_id, ordinal, embedding})

  (Document)-[:CONTAINS]->(Section)
  (Section)-[:CONTAINS]->(Chunk)
  (Section)-[:NEXT_SECTION]->(Section)  -- reading order within document
  (Chunk)-[:NEXT_CHUNK]->(Chunk)        -- reading order within section
"""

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
        # For embeddings (list of floats) or string lists
        return json.dumps(val)
    # String — escape quotes
    escaped = str(val).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def gen_document_cypher(content: dict) -> str:
    """Generate MERGE statement for a Document node."""
    meta = content.get("metadata", {})
    return (
        f"MERGE (d:Document {{id: {_param_value(content['source_id'])}}})\n"
        f"SET d.uri = {_param_value(content['source_url'])},\n"
        f"    d.content_type = {_param_value(content['content_type'])},\n"
        f"    d.title = {_param_value(content['title'])},\n"
        f"    d.extracted_at = {_param_value(content['extracted_at'])},\n"
        f"    d.extractor = {_param_value(content['extractor'])},\n"
        f"    d.page_count = {_param_value(meta.get('page_count'))},\n"
        f"    d.word_count = {_param_value(meta.get('word_count'))},\n"
        f"    d.checksum = {_param_value(meta.get('checksum'))};"
    )


def gen_section_cypher(
    document_id: str,
    section_id: str,
    title: str,
    heading_level: int,
    ordinal: int,
    embedding: list[float],
) -> str:
    """Generate MERGE for a Section node + CONTAINS relationship."""
    lines = [
        f"MERGE (s:Section {{id: {_param_value(section_id)}}})",
        f"SET s.title = {_param_value(title)},",
        f"    s.heading_level = {heading_level},",
        f"    s.document_id = {_param_value(document_id)},",
        f"    s.ordinal = {ordinal},",
        f"    s.embedding = {_param_value(embedding)}",
        f"WITH s",
        f"MATCH (d:Document {{id: {_param_value(document_id)}}})",
        f"MERGE (d)-[:CONTAINS]->(s);",
    ]
    return "\n".join(lines)


def gen_chunk_cypher(
    document_id: str,
    section_id: str,
    chunk_id: str,
    block: dict,
    ordinal: int,
    embedding: list[float],
) -> str:
    """Generate MERGE for a Chunk node + CONTAINS relationship."""
    block_type = block.get("type", "paragraph")

    # Build text representation for the chunk
    if block_type in ("paragraph", "blockquote"):
        text = block.get("text", "")
    elif block_type == "list":
        text = "; ".join(block.get("items", []))
    elif block_type == "table":
        text = block.get("html", "")
    else:
        text = block.get("text", "")

    lines = [
        f"MERGE (c:Chunk {{id: {_param_value(chunk_id)}}})",
        f"SET c.type = {_param_value(block_type)},",
        f"    c.text = {_param_value(text)},",
    ]

    if block_type == "list":
        lines.append(f"    c.list_type = {_param_value(block.get('list_type'))},")
        lines.append(f"    c.items = {_param_value(block.get('items', []))},")

    if block_type == "table":
        lines.append(f"    c.headers = {_param_value(block.get('headers', []))},")
        lines.append(f"    c.html = {_param_value(block.get('html', ''))},")

    lines.extend([
        f"    c.page = {_param_value(block.get('page'))},",
        f"    c.block_index = {_param_value(block.get('block_index'))},",
        f"    c.document_id = {_param_value(document_id)},",
        f"    c.ordinal = {ordinal},",
        f"    c.embedding = {_param_value(embedding)}",
        f"WITH c",
        f"MATCH (s:Section {{id: {_param_value(section_id)}}})",
        f"MERGE (s)-[:CONTAINS]->(c);",
    ])
    return "\n".join(lines)


def gen_next_section_cypher(prev_section_id: str, next_section_id: str) -> str:
    """Generate NEXT_SECTION relationship between consecutive sections."""
    return (
        f"MATCH (s1:Section {{id: {_param_value(prev_section_id)}}})\n"
        f"MATCH (s2:Section {{id: {_param_value(next_section_id)}}})\n"
        f"MERGE (s1)-[:NEXT_SECTION]->(s2);"
    )


def gen_next_chunk_cypher(prev_chunk_id: str, next_chunk_id: str) -> str:
    """Generate NEXT_CHUNK relationship between consecutive chunks."""
    return (
        f"MATCH (c1:Chunk {{id: {_param_value(prev_chunk_id)}}})\n"
        f"MATCH (c2:Chunk {{id: {_param_value(next_chunk_id)}}})\n"
        f"MERGE (c1)-[:NEXT_CHUNK]->(c2);"
    )


def gen_constraint_cypher() -> list[str]:
    """Generate uniqueness constraints matching tool_queries.cypher Section 0."""
    return [
        "CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE;",
        "CREATE CONSTRAINT section_id IF NOT EXISTS FOR (s:Section) REQUIRE s.id IS UNIQUE;",
        "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE;",
    ]


def gen_vector_index_cypher(dimension: int) -> list[str]:
    """Generate vector index creation statements matching tool_queries.cypher naming."""
    return [
        (
            f"CREATE VECTOR INDEX section_embedding_index IF NOT EXISTS\n"
            f"FOR (s:Section) ON (s.embedding)\n"
            f"OPTIONS {{indexConfig: {{\n"
            f"  `vector.dimensions`: {dimension},\n"
            f"  `vector.similarity_function`: 'cosine'\n"
            f"}}}};"
        ),
        (
            f"CREATE VECTOR INDEX chunk_embedding_index IF NOT EXISTS\n"
            f"FOR (c:Chunk) ON (c.embedding)\n"
            f"OPTIONS {{indexConfig: {{\n"
            f"  `vector.dimensions`: {dimension},\n"
            f"  `vector.similarity_function`: 'cosine'\n"
            f"}}}};"
        ),
    ]


def get_chunk_text(block: dict) -> str:
    """Extract embeddable text from a content block."""
    block_type = block.get("type", "paragraph")
    if block_type in ("paragraph", "blockquote"):
        return block.get("text", "")
    elif block_type == "list":
        items = block.get("items", [])
        return "; ".join(items)
    elif block_type == "table":
        headers = block.get("headers", [])
        rows = block.get("rows", [])
        parts = []
        if headers:
            parts.append(" | ".join(headers))
        for row in rows[:5]:  # limit rows for embedding
            parts.append(" | ".join(row))
        return "\n".join(parts)
    return block.get("text", "")
