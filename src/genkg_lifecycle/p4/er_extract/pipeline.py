"""S2 Entity Graph extraction pipeline.

Reads S1 Chunk nodes from Neo4j, extracts structured Claims via LLM,
generates Cypher statements, and optionally loads them into Neo4j.

Usage:
    python -m src.genkg_lifecycle.p4.er_extract

    # Single source
    python -m src.genkg_lifecycle.p4.er_extract --source-id 530bb4edba59d608

    # Dry-run (generate Cypher only)
    python -m src.genkg_lifecycle.p4.er_extract --dry-run

    # Local Ollama endpoint
    python -m src.genkg_lifecycle.p4.er_extract --api-base-url http://localhost:11434/v1 --model llama3
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from neo4j import GraphDatabase

from cypher_gen import (
    claim_id,
    gen_claim_cypher,
    gen_constraint_cypher,
    gen_fulltext_index_cypher,
    gen_plain_claim_cypher,
    plain_claim_id,
)
from entity_gen import (
    collect_unique_entities,
    extract_entities_from_result,
    gen_entity_constraint_cypher,
    gen_entity_cypher,
    gen_mentions_cypher,
)
from extractor import ChunkExtractor

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
OUTPUT_DIR = PROJECT_ROOT / "data" / "genkg_lifecycle" / "p4" / "s2-neo4j"
RESULTS_DIR = OUTPUT_DIR / "extraction_results"
JOURNAL_PATH = OUTPUT_DIR / "extraction_journal.json"

FETCH_CHUNKS_QUERY = """\
MATCH (c:Chunk)<-[:CONTAINS]-(s:Section)<-[:CONTAINS]-(d:Document)
WHERE c.type <> 'table'
RETURN c.id AS chunk_id, c.text AS text, c.type AS type,
       s.id AS section_id, s.title AS section_title,
       d.id AS document_id, d.title AS document_title
ORDER BY d.id, s.ordinal, c.ordinal
"""

FETCH_CHUNKS_BY_SOURCE_QUERY = """\
MATCH (c:Chunk)<-[:CONTAINS]-(s:Section)<-[:CONTAINS]-(d:Document {id: $source_id})
WHERE c.type <> 'table'
RETURN c.id AS chunk_id, c.text AS text, c.type AS type,
       s.id AS section_id, s.title AS section_title,
       d.id AS document_id, d.title AS document_title
ORDER BY s.ordinal, c.ordinal
"""


def _load_processed_chunks(results_dir: Path) -> set[str]:
    """Return set of chunk_ids that already have valid result JSON files."""
    processed = set()
    if not results_dir.exists():
        return processed
    for f in results_dir.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if "chunk_id" in data:
                processed.add(data["chunk_id"])
        except (json.JSONDecodeError, KeyError):
            continue
    return processed


def _confidence_for(verbatim_text: str, chunk_text: str) -> float:
    """Determine confidence based on whether verbatim_text is an exact substring."""
    if verbatim_text in chunk_text:
        return 0.90
    return 0.70


def _generate_cypher_for_chunk(
    result: dict,
    chunk_text: str,
    extraction_model: str,
) -> list[str]:
    """Generate Cypher statements for a single chunk's extraction results."""
    stmts = []
    chunk_id_val = result["chunk_id"]
    extractions = result.get("extractions", {})

    total_items = sum(len(items) for items in extractions.values())

    if total_items == 0:
        # No structured extractions — create passthrough claim
        cid = plain_claim_id(chunk_id_val)
        stmts.append(gen_plain_claim_cypher(cid, chunk_id_val, chunk_text))
    else:
        # One Claim per extracted item
        for category, items in extractions.items():
            for ordinal, item in enumerate(items):
                cid = claim_id(chunk_id_val, category, ordinal)
                verbatim = item.get("verbatim_text", "")
                confidence = _confidence_for(verbatim, chunk_text)

                # Build metadata (all fields except verbatim_text)
                metadata = {k: v for k, v in item.items() if k != "verbatim_text"}

                stmts.append(gen_claim_cypher(
                    cid=cid,
                    chunk_id=chunk_id_val,
                    verbatim_text=verbatim,
                    content_types=[category],
                    extracted_metadata=metadata,
                    confidence=confidence,
                    extraction_model=extraction_model,
                ))

    return stmts


def ensure_schema(
    driver=None,
    database: str | None = None,
    cypher_log: list[str] | None = None,
):
    """Create S2 constraints and indexes (Claims + Entities)."""
    stmts = cypher_log if cypher_log is not None else []
    db_kwargs = {"database": database} if database else {}

    all_schema_stmts = (
        gen_constraint_cypher()
        + gen_fulltext_index_cypher()
        + gen_entity_constraint_cypher()
    )

    for stmt in all_schema_stmts:
        stmts.append(stmt)
        if driver:
            with driver.session(**db_kwargs) as session:
                session.run(stmt)

    logger.info("S2 schema constraints and indexes ensured")


def extract_all(
    neo4j_uri: str = "bolt://localhost:7687",
    neo4j_user: str = "neo4j",
    neo4j_password: str = "Neo4j123",
    neo4j_database: str = "diabetes",
    api_base_url: str = "https://api.openai.com/v1",
    api_key: str = "not-needed",
    model: str = "gpt-4o",
    source_id: str | None = None,
    max_context: int = 128_000,
    output_ratio: float = 0.4,
    rate_limit_delay: float = 0.1,
    no_batch: bool = False,
    dry_run: bool = False,
    force: bool = False,
) -> dict:
    """Run the full S2 extraction pipeline.

    Args:
        neo4j_uri: Neo4j connection URI.
        neo4j_user: Neo4j username.
        neo4j_password: Neo4j password.
        neo4j_database: Neo4j database name.
        api_base_url: OpenAI-compatible API base URL.
        api_key: API key.
        model: LLM model name for extraction.
        source_id: Optional single document to process.
        rate_limit_delay: Seconds between API calls.
        max_context: Model's max context window in tokens.
        output_ratio: Fraction of context reserved for output.
        no_batch: If True, use per-chunk per-category calls instead of batching.
        dry_run: If True, generate Cypher but don't write to Neo4j.
        force: If True, reprocess chunks with existing results.

    Returns:
        Summary dict.
    """
    # 1. Connect to Neo4j and fetch chunks
    logger.info("Connecting to Neo4j at %s", neo4j_uri)
    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    driver.verify_connectivity()
    logger.info("Neo4j connection verified")

    db_kwargs = {"database": neo4j_database} if neo4j_database else {}
    with driver.session(**db_kwargs) as session:
        if source_id:
            result = session.run(FETCH_CHUNKS_BY_SOURCE_QUERY, source_id=source_id)
        else:
            result = session.run(FETCH_CHUNKS_QUERY)
        chunks = [dict(record) for record in result]

    logger.info("Fetched %d non-table chunks from Neo4j", len(chunks))

    if not chunks:
        logger.error("No chunks found")
        driver.close()
        return {"status": "error", "message": "No chunks found"}

    # 2. Check resumability
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    processed = set() if force else _load_processed_chunks(RESULTS_DIR)
    to_process = [c for c in chunks if c["chunk_id"] not in processed]
    logger.info(
        "%d chunks to process (%d already done, force=%s)",
        len(to_process), len(processed), force,
    )

    # 3. Extract
    extractor = ChunkExtractor(
        base_url=api_base_url,
        api_key=api_key,
        model=model,
        max_context=max_context,
        output_ratio=output_ratio,
        rate_limit_delay=rate_limit_delay,
    )

    # Build chunk dicts for extraction (ensure text is not None)
    extract_inputs = [
        {"chunk_id": c["chunk_id"], "text": c["text"] or "", "document_id": c["document_id"]}
        for c in to_process
    ]
    # Keep original chunk metadata for later enrichment
    chunk_meta = {c["chunk_id"]: c for c in to_process}

    all_results = []
    if no_batch:
        # Unbatched: 12 API calls per chunk
        for i, inp in enumerate(extract_inputs):
            logger.info(
                "[%d/%d] Extracting %s (unbatched)",
                i + 1, len(extract_inputs), inp["chunk_id"],
            )
            result = extractor.extract_chunk(inp["chunk_id"], inp["text"])
            all_results.append(result)
    else:
        # Batched by document: one batch call per document
        from collections import OrderedDict
        docs: dict[str, list[dict]] = OrderedDict()
        for inp in extract_inputs:
            docs.setdefault(inp["document_id"], []).append(inp)

        for doc_idx, (doc_id, doc_chunks) in enumerate(docs.items(), 1):
            doc_title = chunk_meta.get(doc_chunks[0]["chunk_id"], {}).get("document_title", doc_id)
            logger.info(
                "Document %d/%d: %s (%d chunks)",
                doc_idx, len(docs), doc_title, len(doc_chunks),
            )
            doc_results = extractor.extract_batch(doc_chunks)
            all_results.extend(doc_results)

    # Enrich results with context metadata and save per-chunk
    for result in all_results:
        cid = result["chunk_id"]
        meta = chunk_meta.get(cid, {})
        result["document_id"] = meta.get("document_id", "")
        result["document_title"] = meta.get("document_title", "")
        result["section_title"] = meta.get("section_title", "")
        result["chunk_text"] = meta.get("text", "") or ""

        # Save per-chunk result
        result_path = RESULTS_DIR / f"{cid}.json"
        result_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        n_items = sum(len(v) for v in result["extractions"].values())
        cats = result["classifications"]
        if cats:
            logger.info(
                "  %s → %d categories, %d items: %s",
                cid, len(cats), n_items, ", ".join(cats),
            )

    # 4. Load previously processed results too (for Cypher generation)
    if processed and not force:
        for f in RESULTS_DIR.glob("*.json"):
            data = json.loads(f.read_text(encoding="utf-8"))
            cid = data.get("chunk_id", "")
            if cid in processed:
                all_results.append(data)

    # 5. Generate Cypher
    cypher_log: list[str] = []

    # Schema first
    ensure_schema(
        driver=driver if not dry_run else None,
        database=neo4j_database,
        cypher_log=cypher_log,
    )

    # Claims
    total_claims = 0
    total_passthrough = 0
    for result in all_results:
        chunk_text = result.get("chunk_text", "")
        stmts = _generate_cypher_for_chunk(result, chunk_text, model)
        cypher_log.extend(stmts)

        n_items = sum(len(v) for v in result.get("extractions", {}).values())
        if n_items == 0:
            total_passthrough += 1
        else:
            total_claims += n_items

    logger.info(
        "Generated %d Cypher statements (%d claims, %d passthrough)",
        len(cypher_log), total_claims, total_passthrough,
    )

    # 5b. Extract Entity nodes from Claim metadata
    all_entity_refs = []
    for result in all_results:
        refs = extract_entities_from_result(result)
        all_entity_refs.extend(refs)

    unique_entities = collect_unique_entities(all_entity_refs)
    logger.info(
        "Found %d entity references → %d unique entities",
        len(all_entity_refs), len(unique_entities),
    )

    # Entity nodes
    for ent in unique_entities.values():
        cypher_log.append(gen_entity_cypher(ent))

    # MENTIONS relationships
    mentions_count = 0
    for ent in unique_entities.values():
        for cid in ent["claim_ids"]:
            cypher_log.append(gen_mentions_cypher(cid, ent["eid"]))
            mentions_count += 1

    logger.info(
        "Generated Entity Cypher: %d entities, %d MENTIONS edges",
        len(unique_entities), mentions_count,
    )

    # 6. Execute Cypher (unless dry-run)
    if not dry_run:
        logger.info("Executing %d Cypher statements against Neo4j", len(cypher_log))
        with driver.session(**db_kwargs) as session:
            for stmt in cypher_log:
                session.run(stmt)
        logger.info("All Cypher statements executed")

    driver.close()

    # 7. Save outputs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = OUTPUT_DIR / f"cypher_log_{timestamp}.cypher"
    log_path.write_text("\n\n".join(cypher_log), encoding="utf-8")
    logger.info("Cypher log saved to %s (%d statements)", log_path, len(cypher_log))

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "neo4j_database": neo4j_database,
        "extraction_model": model,
        "api_base_url": api_base_url,
        "chunks_processed": len(to_process),
        "chunks_total": len(chunks),
        "claims_structured": total_claims,
        "claims_passthrough": total_passthrough,
        "entities_unique": len(unique_entities),
        "entities_mentions": mentions_count,
        "total_cypher_statements": len(cypher_log),
        "cypher_log_path": str(log_path),
    }

    # Append to journal
    journal = []
    if JOURNAL_PATH.exists():
        journal = json.loads(JOURNAL_PATH.read_text(encoding="utf-8"))
    journal.append(summary)
    JOURNAL_PATH.write_text(
        json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    logger.info("Extraction journal updated: %s (%d entries)", JOURNAL_PATH, len(journal))

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="GenKM S2 — Extract entity graph from S1 document chunks"
    )
    parser.add_argument(
        "--source-id",
        type=str,
        help="Process chunks from a single document",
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
        help="Neo4j database name",
    )
    parser.add_argument(
        "--api-base-url",
        type=str,
        default="https://api.openai.com/v1",
        help="OpenAI-compatible API base URL",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key (or set OPENAI_API_KEY env var)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="LLM model for extraction",
    )
    parser.add_argument(
        "--max-context",
        type=int,
        default=128_000,
        help="Model max context window in tokens (default: 128000)",
    )
    parser.add_argument(
        "--output-ratio",
        type=float,
        default=0.4,
        help="Fraction of context reserved for output (default: 0.4)",
    )
    parser.add_argument(
        "--rate-limit-delay",
        type=float,
        default=0.1,
        help="Seconds between API calls (default: 0.1)",
    )
    parser.add_argument(
        "--no-batch",
        action="store_true",
        help="Disable batching (1 API call per category per chunk)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate Cypher without writing to Neo4j",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess chunks that already have results",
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

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "not-needed")

    summary = extract_all(
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        neo4j_database=args.neo4j_database,
        api_base_url=args.api_base_url,
        api_key=api_key,
        model=args.model,
        source_id=args.source_id,
        max_context=args.max_context,
        output_ratio=args.output_ratio,
        rate_limit_delay=args.rate_limit_delay,
        no_batch=args.no_batch,
        dry_run=args.dry_run,
        force=args.force,
    )

    if summary.get("status") == "error":
        print(f"\nError: {summary['message']}")
        sys.exit(1)

    print(f"\nExtraction complete:")
    print(f"  Chunks processed: {summary['chunks_processed']}")
    print(f"  Chunks total:     {summary['chunks_total']}")
    print(f"  Claims (struct):  {summary['claims_structured']}")
    print(f"  Claims (plain):   {summary['claims_passthrough']}")
    print(f"  Entities:         {summary['entities_unique']}")
    print(f"  MENTIONS edges:   {summary['entities_mentions']}")
    print(f"  Cypher stmts:     {summary['total_cypher_statements']}")
    print(f"  Log:              {summary['cypher_log_path']}")


if __name__ == "__main__":
    main()
