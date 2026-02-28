"""Load extracted content into Neo4j as a Stage 1 (Document) knowledge graph.

Reads content.json files produced by the P3 scraper, generates embeddings
using a local BGE model, builds Cypher statements to create the document
graph, and commits them to Neo4j.

Graph Schema (aligned with tool_queries.cypher):
  (:Document)-[:CONTAINS]->(:Section)-[:CONTAINS]->(:Chunk)
  (:Section)-[:NEXT_SECTION]->(:Section)
  (:Chunk)-[:NEXT_CHUNK]->(:Chunk)

Usage:
    python -m src.genkg_lifecycle.p3.kg_load.loader

    # Single source
    python -m src.genkg_lifecycle.p3.kg_load.loader --source-id 0cf9e78098e7b740

    # Dry-run (generate Cypher only, no Neo4j connection)
    python -m src.genkg_lifecycle.p3.kg_load.loader --dry-run
"""

import argparse
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from neo4j import GraphDatabase

from cypher_gen import (
    gen_chunk_cypher,
    gen_constraint_cypher,
    gen_document_cypher,
    gen_next_chunk_cypher,
    gen_next_section_cypher,
    gen_section_cypher,
    gen_vector_index_cypher,
    get_chunk_text,
)
from embedder import DEFAULT_MODEL_PATH, LocalEmbedder, OpenAIEmbedder, make_embedder

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = PROJECT_ROOT / "data" / "genkg_lifecycle" / "p3"
OUTPUT_DIR = PROJECT_ROOT / "data" / "genkg_lifecycle" / "p4" / "s1-neo4j"
JOURNAL_PATH = OUTPUT_DIR / "ingestion_journal.json"


def _section_id(source_id: str, ordinal: int) -> str:
    """Deterministic section ID from source + ordinal."""
    raw = f"{source_id}:section:{ordinal}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _chunk_id(source_id: str, section_ordinal: int, chunk_ordinal: int) -> str:
    """Deterministic chunk ID from source + section + chunk ordinal."""
    raw = f"{source_id}:chunk:{section_ordinal}:{chunk_ordinal}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _find_content_files(data_dir: Path, source_id: str | None = None) -> list[Path]:
    """Find all content.json files, optionally filtered by source_id."""
    if source_id:
        path = data_dir / source_id / "processed" / "content.json"
        return [path] if path.exists() else []

    files = sorted(data_dir.glob("*/processed/content.json"))
    return files


def load_document(
    content: dict,
    embedder: "LocalEmbedder | OpenAIEmbedder",
    driver=None,
    database: str | None = None,
    cypher_log: list[str] | None = None,
) -> dict:
    """Load a single document into the graph.

    Args:
        content: Parsed content.json dict.
        embedder: LocalEmbedder instance.
        driver: Neo4j driver (None for dry-run).
        database: Neo4j database name.
        cypher_log: List to append generated Cypher statements to.

    Returns:
        Summary dict with counts.
    """
    source_id = content["source_id"]
    sections = content.get("sections", [])
    stmts = cypher_log if cypher_log is not None else []
    db_kwargs = {"database": database} if database else {}

    # 1. Document node
    doc_cypher = gen_document_cypher(content)
    stmts.append(doc_cypher)
    if driver:
        with driver.session(**db_kwargs) as session:
            session.run(doc_cypher)

    # 2. Collect all texts for batch embedding.
    # For 'list' and 'table' blocks the embedding text is enriched with the
    # nearest preceding and following non-empty block within the same section
    # so that structural context (headings, surrounding prose) is preserved.
    heading_texts = [sec.get("heading", sec.get("title", "")) for sec in sections]
    chunk_texts = []
    chunk_map = []  # (section_ordinal, chunk_ordinal, block)
    for sec_idx, sec in enumerate(sections):
        blocks = sec.get("content_blocks", [])
        block_texts = [get_chunk_text(b) for b in blocks]
        for chunk_idx, block in enumerate(blocks):
            text = block_texts[chunk_idx]
            if not text.strip():
                continue

            block_type = block.get("type", "paragraph")
            if block_type in ("list", "table"):
                prev_text = next(
                    (block_texts[i] for i in range(chunk_idx - 1, -1, -1)
                     if block_texts[i].strip()),
                    "",
                )
                next_text = next(
                    (block_texts[i] for i in range(chunk_idx + 1, len(blocks))
                     if block_texts[i].strip()),
                    "",
                )
                parts = [p for p in (prev_text, text, next_text) if p.strip()]
                embed_text = "\n".join(parts)
                logger.debug(
                    "Chunk %d/%d (%s): enriched with %s%s context",
                    sec_idx, chunk_idx, block_type,
                    "prev " if prev_text else "",
                    "next" if next_text else "",
                )
            else:
                embed_text = text

            chunk_texts.append(embed_text)
            chunk_map.append((sec_idx, chunk_idx, block))

    # 3. Batch embed all texts
    logger.info(
        "Embedding %d headings + %d chunks for %s",
        len(heading_texts), len(chunk_texts), source_id,
    )
    all_texts = heading_texts + chunk_texts
    all_embeddings = embedder.embed(all_texts) if all_texts else []
    heading_embeddings = all_embeddings[:len(heading_texts)]
    chunk_embeddings = all_embeddings[len(heading_texts):]

    # 4. Create Section nodes
    section_ids = []
    for sec_idx, sec in enumerate(sections):
        sid = _section_id(source_id, sec_idx)
        section_ids.append(sid)
        sec_cypher = gen_section_cypher(
            document_id=source_id,
            section_id=sid,
            title=sec.get("heading", sec.get("title", "")),
            heading_level=sec.get("heading_level", 0),
            ordinal=sec_idx,
            embedding=heading_embeddings[sec_idx] if sec_idx < len(heading_embeddings) else [],
        )
        stmts.append(sec_cypher)
        if driver:
            with driver.session(**db_kwargs) as session:
                session.run(sec_cypher)

    # 5. NEXT_SECTION chain
    for i in range(len(section_ids) - 1):
        ns_cypher = gen_next_section_cypher(section_ids[i], section_ids[i + 1])
        stmts.append(ns_cypher)
        if driver:
            with driver.session(**db_kwargs) as session:
                session.run(ns_cypher)

    # 6. Create Chunk nodes per section
    chunk_embed_idx = 0
    total_chunks = 0
    for sec_idx, sec in enumerate(sections):
        sid = section_ids[sec_idx]
        prev_chunk_id = None
        blocks = sec.get("content_blocks", [])

        for chunk_idx, block in enumerate(blocks):
            text = get_chunk_text(block)
            if not text.strip():
                continue

            cid = _chunk_id(source_id, sec_idx, chunk_idx)
            embedding = chunk_embeddings[chunk_embed_idx] if chunk_embed_idx < len(chunk_embeddings) else []
            chunk_embed_idx += 1

            c_cypher = gen_chunk_cypher(
                document_id=source_id,
                section_id=sid,
                chunk_id=cid,
                block=block,
                ordinal=chunk_idx,
                embedding=embedding,
            )
            stmts.append(c_cypher)
            if driver:
                with driver.session(**db_kwargs) as session:
                    session.run(c_cypher)

            # NEXT_CHUNK chain within section
            if prev_chunk_id:
                nc_cypher = gen_next_chunk_cypher(prev_chunk_id, cid)
                stmts.append(nc_cypher)
                if driver:
                    with driver.session(**db_kwargs) as session:
                        session.run(nc_cypher)

            prev_chunk_id = cid
            total_chunks += 1

    logger.info(
        "Loaded %s: %d sections, %d chunks, %d Cypher statements",
        source_id, len(sections), total_chunks, len(stmts),
    )
    return {
        "source_id": source_id,
        "title": content.get("title", ""),
        "sections": len(sections),
        "chunks": total_chunks,
        "cypher_statements": len(stmts),
    }


def ensure_schema(driver=None, database: str | None = None, dimension: int = 1024, cypher_log: list[str] | None = None):
    """Create constraints and vector indexes."""
    stmts = cypher_log if cypher_log is not None else []
    db_kwargs = {"database": database} if database else {}

    for stmt in gen_constraint_cypher():
        stmts.append(stmt)
        if driver:
            with driver.session(**db_kwargs) as session:
                session.run(stmt)

    for stmt in gen_vector_index_cypher(dimension):
        stmts.append(stmt)
        if driver:
            with driver.session(**db_kwargs) as session:
                session.run(stmt)

    logger.info("Schema constraints and indexes ensured")


def load_all(
    data_dir: Path | None = None,
    source_id: str | None = None,
    neo4j_uri: str = "bolt://localhost:7687",
    neo4j_user: str = "neo4j",
    neo4j_password: str = "Neo4j123",
    neo4j_database: str = "diabetes",
    model: str = "local",
    model_path: str | None = None,
    openai_api_key: str | None = None,
    openai_model: str = "text-embedding-3-small",
    dry_run: bool = False,
) -> dict:
    """Load all (or one) extracted content files into Neo4j.

    Args:
        data_dir: Directory containing source_id subdirectories.
        source_id: Optional single source to load.
        neo4j_uri: Neo4j connection URI.
        neo4j_user: Neo4j username.
        neo4j_password: Neo4j password.
        neo4j_database: Neo4j database name.
        model_path: Path to local embedding model.
        dry_run: If True, generate Cypher but don't connect to Neo4j.

    Returns:
        Summary dict.
    """
    if data_dir is None:
        data_dir = DATA_DIR

    # Find content files
    content_files = _find_content_files(data_dir, source_id)
    if not content_files:
        logger.error("No content.json files found in %s", data_dir)
        return {"status": "error", "message": "No content files found"}

    logger.info("Found %d content file(s) to load", len(content_files))

    # Load embedding model
    embedder = make_embedder(
        model=model,
        model_path=model_path,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
    )

    # Connect to Neo4j (unless dry-run)
    driver = None
    if not dry_run:
        logger.info("Connecting to Neo4j at %s", neo4j_uri)
        driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        driver.verify_connectivity()
        logger.info("Neo4j connection verified")

    # Cypher log
    cypher_log: list[str] = []

    # Ensure schema
    ensure_schema(driver, database=neo4j_database, dimension=embedder.dimension, cypher_log=cypher_log)

    # Load each document
    results = []
    for content_path in content_files:
        content = json.loads(content_path.read_text(encoding="utf-8"))
        result = load_document(content, embedder, driver, database=neo4j_database, cypher_log=cypher_log)
        results.append(result)

    if driver:
        driver.close()

    # Save Cypher log and ingestion journal
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = OUTPUT_DIR / f"cypher_log_{timestamp}.cypher"
    log_path.write_text("\n\n".join(cypher_log), encoding="utf-8")
    logger.info("Cypher log saved to %s (%d statements)", log_path, len(cypher_log))

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "neo4j_database": neo4j_database,
        "documents_loaded": len(results),
        "total_sections": sum(r["sections"] for r in results),
        "total_chunks": sum(r["chunks"] for r in results),
        "total_cypher_statements": len(cypher_log),
        "cypher_log_path": str(log_path),
        "details": results,
    }

    # Append to ingestion journal (append-only log across runs)
    journal = []
    if JOURNAL_PATH.exists():
        journal = json.loads(JOURNAL_PATH.read_text(encoding="utf-8"))
    journal.append(summary)
    JOURNAL_PATH.write_text(json.dumps(journal, indent=2, ensure_ascii=False))
    logger.info("Ingestion journal updated: %s (%d entries)", JOURNAL_PATH, len(journal))

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="GenKM S1 — Load document graph into Neo4j"
    )
    parser.add_argument(
        "--source-id",
        type=str,
        help="Load a single source by its ID",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help=f"Base data directory (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--neo4j-uri",
        type=str,
        default="bolt://localhost:7687",
        help="Neo4j connection URI",
    )
    parser.add_argument(
        "--neo4j-user",
        type=str,
        default="neo4j",
        help="Neo4j username",
    )
    parser.add_argument(
        "--neo4j-password",
        type=str,
        default="Neo4j123",
        help="Neo4j password",
    )
    parser.add_argument(
        "--neo4j-database",
        type=str,
        default="diabetes",
        help="Neo4j database for knowledge graph",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["local", "openai"],
        default="openai",
        help="Embedding backend: 'local' (BGE sentence-transformers) or 'openai' (OpenAI API)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help=f"Path to local embedding model directory (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--openai-api-key",
        type=str,
        default=os.environ.get("OPENAI_API_KEY"),
        help="OpenAI API key (openai backend only; defaults to OPENAI_API_KEY env var)",
    )
    parser.add_argument(
        "--openai-model",
        type=str,
        default="text-embedding-3-small",
        help="OpenAI embedding model name (default: text-embedding-3-small)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate Cypher statements without connecting to Neo4j",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    data_dir = Path(args.data_dir) if args.data_dir else None

    summary = load_all(
        data_dir=data_dir,
        source_id=args.source_id,
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        neo4j_database=args.neo4j_database,
        model=args.model,
        model_path=args.model_path,
        openai_api_key=args.openai_api_key,
        openai_model=args.openai_model,
        dry_run=args.dry_run,
    )

    print(f"\nLoad complete:")
    print(f"  Documents: {summary['documents_loaded']}")
    print(f"  Sections:  {summary['total_sections']}")
    print(f"  Chunks:    {summary['total_chunks']}")
    print(f"  Cypher:    {summary['total_cypher_statements']} statements")
    print(f"  Log:       {summary['cypher_log_path']}")

    if summary.get("status") == "error":
        sys.exit(1)


if __name__ == "__main__":
    main()
