"""Resolve Entity nodes to S4 Concept nodes via INSTANCE_OF edges.

Resolution cascade (per entity, in priority order):
  1. Exact term match    — entity.name == Terminology.term (case-insensitive)
  2. Acronym match       — entity.name == Terminology.acronym
  3. Synonym match       — entity.name IN Terminology.synonyms
  4. Fulltext search     — terminology_fulltext_index (score >= threshold)
  5. Synonym fulltext    — terminology_synonyms_index (score >= threshold)

Generates: (Entity)-[:INSTANCE_OF {match_method, match_score}]->(Concept)

Output saved under data/genkg_lifecycle/p4/s4-ontology/:
  instance_of_log_{timestamp}.cypher  — MERGE statements to execute
  unmatched_entities_{timestamp}.json — entities with no Concept match

Usage:
    cd src/genkg_lifecycle/p4/er_extract
    python3.11 ontology_linker.py [--dry-run] [-v]
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from neo4j import GraphDatabase

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parents[3]

DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "data" / "genkg_lifecycle" / "p4" / "s4-ontology"
FULLTEXT_THRESHOLD = 0.7

# ---------------------------------------------------------------------------
# Cypher queries
# ---------------------------------------------------------------------------

# Fetch all Entity nodes
_Q_FETCH_ENTITIES = """
MATCH (e:Entity)
RETURN e.id AS entity_id, e.name AS entity_name, e.entity_type AS entity_type
ORDER BY e.name
"""

# Exact / acronym / synonym match for one entity name.
# Returns at most 1 row (highest-priority match).
_Q_RESOLVE_EXACT = """
MATCH (t:Terminology)
WHERE toLower(t.term) = $name
   OR (t.acronym IS NOT NULL AND toLower(t.acronym) = $name)
   OR $name IN [s IN t.synonyms | toLower(s)]
WITH t,
     CASE
         WHEN toLower(t.term) = $name THEN 1
         WHEN t.acronym IS NOT NULL AND toLower(t.acronym) = $name THEN 2
         ELSE 3
     END AS rank
ORDER BY rank
LIMIT 1
MATCH (t)-[:DEFINED_AS]->(c:Concept)
RETURN t.term          AS matched_term,
       c.id            AS concept_id,
       c.name          AS concept_name,
       CASE rank WHEN 1 THEN 'exact_term'
                 WHEN 2 THEN 'exact_acronym'
                 ELSE        'synonym'
       END             AS match_method,
       1.0             AS score
"""

# Fulltext search on term + acronym index
_Q_FULLTEXT_TERM = """
CALL db.index.fulltext.queryNodes("terminology_fulltext_index", $query)
YIELD node AS t, score
WHERE score >= $threshold
WITH t, score ORDER BY score DESC LIMIT 1
MATCH (t)-[:DEFINED_AS]->(c:Concept)
RETURN t.term AS matched_term, c.id AS concept_id, c.name AS concept_name,
       'fulltext_term' AS match_method, score
"""

# Fulltext search on synonyms_text index
_Q_FULLTEXT_SYN = """
CALL db.index.fulltext.queryNodes("terminology_synonyms_index", $query)
YIELD node AS t, score
WHERE score >= $threshold
WITH t, score ORDER BY score DESC LIMIT 1
MATCH (t)-[:DEFINED_AS]->(c:Concept)
RETURN t.term AS matched_term, c.id AS concept_id, c.name AS concept_name,
       'fulltext_synonym' AS match_method, score
"""


# ---------------------------------------------------------------------------
# Cypher generation
# ---------------------------------------------------------------------------

def _lucene_safe(text: str) -> str:
    """Strip Lucene special characters that break fulltext query parsing.

    Lucene reserved chars: + - & | ! ( ) { } [ ] ^ " ~ * ? : \\ /
    We replace them with spaces and collapse whitespace.
    """
    import re
    cleaned = re.sub(r'[+\-&|!(){}[\]^"~*?:\\/]', " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _param_value(val):
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        return json.dumps(val)
    escaped = str(val).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def gen_instance_of_cypher(
    entity_id: str,
    concept_id: str,
    match_method: str,
    score: float,
) -> str:
    """MERGE (Entity)-[:INSTANCE_OF]->(Concept) with provenance."""
    return (
        f"MATCH (e:Entity {{id: {_param_value(entity_id)}}})\n"
        f"MATCH (c:Concept {{id: {_param_value(concept_id)}}})\n"
        f"MERGE (e)-[r:INSTANCE_OF]->(c)\n"
        f"SET r.match_method = {_param_value(match_method)},\n"
        f"    r.match_score = {round(score, 4)};"
    )


# ---------------------------------------------------------------------------
# Resolution logic
# ---------------------------------------------------------------------------

def _resolve_entity(session, entity_name: str, threshold: float) -> dict | None:
    """Resolve one entity name to a Concept via cascade lookup.

    Returns a dict with concept_id, concept_name, match_method, score,
    or None if no match found.
    """
    # Pass 1: exact / acronym / synonym
    row = session.run(_Q_RESOLVE_EXACT, name=entity_name).single()
    if row and row["concept_id"]:
        return dict(row)

    # Pass 2: fulltext on term+acronym index
    # Strip Lucene special chars (+-&|!(){}[]^"~*?:\/) that break the parser.
    # Note: pass params as dict to avoid conflict with session.run(query=...) arg.
    query_str = _lucene_safe(entity_name)
    if not query_str:
        return None  # nothing searchable after stripping

    row = session.run(_Q_FULLTEXT_TERM, {"query": query_str, "threshold": threshold}).single()
    if row and row["concept_id"]:
        return dict(row)

    # Pass 3: fulltext on synonyms index
    row = session.run(_Q_FULLTEXT_SYN, {"query": query_str, "threshold": threshold}).single()
    if row and row["concept_id"]:
        return dict(row)

    return None


def resolve_entities(
    neo4j_uri: str = "bolt://localhost:7687",
    neo4j_user: str = "neo4j",
    neo4j_password: str = "Neo4j123",
    neo4j_database: str = "diabetes",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dry_run: bool = False,
    fulltext_threshold: float = FULLTEXT_THRESHOLD,
) -> dict:
    """Resolve all Entity nodes to Concepts and generate INSTANCE_OF Cypher."""

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    driver.verify_connectivity()
    logger.info("Connected to Neo4j at %s (database: %s)", neo4j_uri, neo4j_database)

    db_kwargs = {"database": neo4j_database} if neo4j_database else {}

    # Fetch all entities
    with driver.session(**db_kwargs) as session:
        entities = [dict(r) for r in session.run(_Q_FETCH_ENTITIES)]
    logger.info("Fetched %d Entity nodes", len(entities))

    # Resolution loop
    cypher_log: list[str] = []
    matched: list[dict] = []
    unmatched: list[dict] = []
    method_counts: dict[str, int] = {}

    with driver.session(**db_kwargs) as session:
        for i, ent in enumerate(entities, 1):
            result = _resolve_entity(session, ent["entity_name"], fulltext_threshold)
            if result:
                method = result["match_method"]
                method_counts[method] = method_counts.get(method, 0) + 1
                matched.append({
                    "entity_id": ent["entity_id"],
                    "entity_name": ent["entity_name"],
                    "entity_type": ent["entity_type"],
                    "concept_id": result["concept_id"],
                    "concept_name": result["concept_name"],
                    "match_method": method,
                    "score": result["score"],
                })
                cypher_log.append(
                    gen_instance_of_cypher(
                        ent["entity_id"], result["concept_id"], method, result["score"]
                    )
                )
                logger.debug(
                    "[%d/%d] ✓ '%s' → '%s' (%s, %.2f)",
                    i, len(entities),
                    ent["entity_name"], result["concept_name"],
                    method, result["score"],
                )
            else:
                unmatched.append(ent)
                logger.debug(
                    "[%d/%d] ✗ '%s' (%s) — no Concept match",
                    i, len(entities), ent["entity_name"], ent["entity_type"],
                )

    logger.info(
        "Resolution complete: %d matched, %d unmatched — methods: %s",
        len(matched), len(unmatched), method_counts,
    )

    # Execute INSTANCE_OF statements
    if not dry_run and cypher_log:
        with driver.session(**db_kwargs) as session:
            for stmt in cypher_log:
                session.run(stmt)
        logger.info("Executed %d INSTANCE_OF statements", len(cypher_log))

    driver.close()

    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    log_path = output_dir / f"instance_of_log_{timestamp}.cypher"
    log_path.write_text("\n\n".join(cypher_log), encoding="utf-8")
    logger.info("Cypher log → %s", log_path)

    unmatched_path = output_dir / f"unmatched_entities_{timestamp}.json"
    unmatched_path.write_text(
        json.dumps(unmatched, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if unmatched:
        logger.warning(
            "%d unmatched entities saved to %s — review and add to enriched_terminologies.json",
            len(unmatched), unmatched_path,
        )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type": "instance_of_resolution",
        "dry_run": dry_run,
        "neo4j_database": neo4j_database,
        "entities_total": len(entities),
        "matched": len(matched),
        "unmatched": len(unmatched),
        "match_methods": method_counts,
        "instance_of_edges": len(cypher_log),
        "fulltext_threshold": fulltext_threshold,
        "cypher_log_path": str(log_path),
        "unmatched_path": str(unmatched_path),
    }

    journal_path = output_dir / "ontology_journal.json"
    journal = []
    if journal_path.exists():
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
    journal.append(summary)
    journal_path.write_text(json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Resolve Entity nodes to S4 Concepts via INSTANCE_OF edges"
    )
    parser.add_argument("--neo4j-uri", default="bolt://localhost:7687")
    parser.add_argument("--neo4j-user", default="neo4j")
    parser.add_argument("--neo4j-password", default="Neo4j123")
    parser.add_argument("--neo4j-database", default="diabetes")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for Cypher log (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--fulltext-threshold",
        type=float,
        default=FULLTEXT_THRESHOLD,
        help=f"Minimum fulltext match score (default: {FULLTEXT_THRESHOLD})",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )

    summary = resolve_entities(
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        neo4j_database=args.neo4j_database,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        fulltext_threshold=args.fulltext_threshold,
    )

    print(f"\nInstance-of resolution {'(dry run) ' if summary['dry_run'] else ''}complete:")
    print(f"  Entities total:    {summary['entities_total']}")
    print(f"  Matched:           {summary['matched']}")
    for method, count in summary["match_methods"].items():
        print(f"    {method:<22} {count}")
    print(f"  Unmatched:         {summary['unmatched']}")
    print(f"  INSTANCE_OF edges: {summary['instance_of_edges']}")
    print(f"  Log:               {summary['cypher_log_path']}")
    if summary["unmatched"]:
        print(f"  Unmatched file:    {summary['unmatched_path']}")


if __name__ == "__main__":
    main()
