"""S4 Ontology Loader.

Reads ontology/enriched_terminologies.json and creates Concept, Terminology
nodes in Neo4j with DEFINED_AS, BROADER/NARROWER, SYNONYM_OF, HAS_ACRONYM edges.

Usage:
    python3.11 loader.py [--dry-run] [-v]
    python3.11 loader.py --ontology-file path/to/terms.json
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from neo4j import GraphDatabase

from cypher_gen import (
    concept_id,
    terminology_id,
    gen_concept_cypher,
    gen_stub_concept_cypher,
    gen_terminology_cypher,
    gen_synonym_terminology_cypher,
    gen_defined_as_cypher,
    gen_synonym_of_cypher,
    gen_has_acronym_cypher,
    gen_broader_cypher,
    gen_constraint_cypher,
    gen_index_cypher,
)

logger = logging.getLogger(__name__)

# Project root is 4 levels up from this file
_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parents[3]

DEFAULT_ONTOLOGY_FILE = _PROJECT_ROOT / "ontology" / "enriched_terminologies.json"
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "data" / "genkg_lifecycle" / "p4" / "s4-ontology"


def _normalize(text: str) -> str:
    import re
    return re.sub(r"\s+", " ", text.strip().lower())


def load_ontology(
    ontology_path: Path = DEFAULT_ONTOLOGY_FILE,
    neo4j_uri: str = "bolt://localhost:7687",
    neo4j_user: str = "neo4j",
    neo4j_password: str = "Neo4j123",
    neo4j_database: str = "diabetes",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    dry_run: bool = False,
    force: bool = False,
) -> dict:
    """Load S4 ontology into Neo4j from enriched_terminologies.json.

    Returns a summary dict with counts and cypher_log_path.
    """
    # 1. Load and validate input
    if not ontology_path.exists():
        raise FileNotFoundError(f"Ontology file not found: {ontology_path}")

    data = json.loads(ontology_path.read_text(encoding="utf-8"))
    terms = data.get("terms", [])
    source_label = data.get("metadata", {}).get("title", ontology_path.name)
    logger.info("Loaded %d terms from %s", len(terms), ontology_path)

    # Connect to Neo4j early to detect connection errors before generating Cypher
    driver = None
    if not dry_run:
        driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        driver.verify_connectivity()
        logger.info("Connected to Neo4j at %s (database: %s)", neo4j_uri, neo4j_database)

    db_kwargs = {"database": neo4j_database} if neo4j_database else {}

    cypher_log: list[str] = []

    # 2. Schema — constraints and indexes
    for stmt in gen_constraint_cypher() + gen_index_cypher():
        cypher_log.append(stmt)
        if driver:
            with driver.session(**db_kwargs) as session:
                session.run(stmt)
    logger.info("S4 schema constraints and indexes ensured")

    # Build a lookup: normalized_fullname → entry, for resolving broader/narrower refs
    fullname_to_entry: dict[str, dict] = {
        _normalize(e["fullname"]): e for e in terms
    }
    # Also index by shortname for hierarchy lookups
    shortname_to_entry: dict[str, dict] = {
        _normalize(e["shortname"]): e for e in terms
    }

    # Track which concept IDs are created (to avoid duplicate stubs)
    created_concept_ids: set[str] = set()

    # -------------------------------------------------------------------------
    # 3. Pass 1 — Concept + Terminology nodes
    # -------------------------------------------------------------------------
    n_concepts = 0
    n_terminologies = 0
    n_synonyms = 0
    n_defined_as = 0
    n_has_acronym = 0

    for entry in terms:
        fullname = entry["fullname"]
        shortname = entry["shortname"]
        domain = entry.get("domain", "")
        synonyms = entry.get("synonyms", [])
        source = source_label
        definition = entry.get("definition")
        xrefs = entry.get("xrefs", [])

        # 3a. Concept node
        cid = concept_id(fullname, domain)
        stmt = gen_concept_cypher(entry)
        cypher_log.append(stmt)
        if driver:
            with driver.session(**db_kwargs) as session:
                session.run(stmt)
        created_concept_ids.add(cid)
        n_concepts += 1

        # 3b. Canonical Terminology node (fullname as term)
        stmt = gen_terminology_cypher(fullname, shortname, synonyms, source, definition, xrefs)
        cypher_log.append(stmt)
        if driver:
            with driver.session(**db_kwargs) as session:
                session.run(stmt)
        n_terminologies += 1

        # 3c. DEFINED_AS: canonical Terminology → Concept
        stmt = gen_defined_as_cypher(fullname, fullname, domain)
        cypher_log.append(stmt)
        if driver:
            with driver.session(**db_kwargs) as session:
                session.run(stmt)
        n_defined_as += 1

        # 3d. Shortname Terminology node + HAS_ACRONYM (if shortname ≠ fullname)
        if _normalize(shortname) != _normalize(fullname):
            stmt = gen_synonym_terminology_cypher(shortname, source)
            cypher_log.append(stmt)
            if driver:
                with driver.session(**db_kwargs) as session:
                    session.run(stmt)
            n_terminologies += 1

            stmt = gen_defined_as_cypher(shortname, fullname, domain)
            cypher_log.append(stmt)
            if driver:
                with driver.session(**db_kwargs) as session:
                    session.run(stmt)
            n_defined_as += 1

            stmt = gen_has_acronym_cypher(fullname, shortname)
            cypher_log.append(stmt)
            if driver:
                with driver.session(**db_kwargs) as session:
                    session.run(stmt)
            n_has_acronym += 1

        # 3e. Synonym Terminology nodes + SYNONYM_OF → canonical
        for syn in synonyms:
            if _normalize(syn) in (_normalize(fullname), _normalize(shortname)):
                continue  # skip if synonym duplicates term/shortname
            stmt = gen_synonym_terminology_cypher(syn, source)
            cypher_log.append(stmt)
            if driver:
                with driver.session(**db_kwargs) as session:
                    session.run(stmt)

            stmt = gen_defined_as_cypher(syn, fullname, domain)
            cypher_log.append(stmt)
            if driver:
                with driver.session(**db_kwargs) as session:
                    session.run(stmt)

            stmt = gen_synonym_of_cypher(syn, fullname)
            cypher_log.append(stmt)
            if driver:
                with driver.session(**db_kwargs) as session:
                    session.run(stmt)

            n_terminologies += 1
            n_defined_as += 1
            n_synonyms += 1

    logger.info(
        "Pass 1 complete: %d concepts, %d terminology nodes, %d synonyms, %d DEFINED_AS, %d HAS_ACRONYM",
        n_concepts, n_terminologies, n_synonyms, n_defined_as, n_has_acronym,
    )

    # -------------------------------------------------------------------------
    # 4. Pass 2 — BROADER / NARROWER hierarchy
    # -------------------------------------------------------------------------
    n_broader = 0
    n_stubs = 0

    def _ensure_stub(name: str, domain: str = "") -> str:
        """Create a stub Concept node if it doesn't already exist."""
        cid = concept_id(name, domain)
        if cid not in created_concept_ids:
            # Try to find a matching full entry first
            match = fullname_to_entry.get(_normalize(name)) or shortname_to_entry.get(_normalize(name))
            if match:
                stmt = gen_concept_cypher(match)
            else:
                stmt = gen_stub_concept_cypher(name, domain)
            cypher_log.append(stmt)
            if driver:
                with driver.session(**db_kwargs) as session:
                    session.run(stmt)
            created_concept_ids.add(cid)
            return cid, True
        return cid, False

    for entry in terms:
        fullname = entry["fullname"]
        domain = entry.get("domain", "")
        broader_name = entry.get("broader_concept")

        if broader_name:
            _, is_new = _ensure_stub(broader_name, domain)
            if is_new:
                n_stubs += 1

            stmt = gen_broader_cypher(fullname, domain, broader_name, domain)
            cypher_log.append(stmt)
            if driver:
                with driver.session(**db_kwargs) as session:
                    session.run(stmt)
            n_broader += 1

        for narrower_name in entry.get("narrower_concepts", []):
            _, is_new = _ensure_stub(narrower_name, domain)
            if is_new:
                n_stubs += 1
            # BROADER from narrower → current (narrower concept is child of current)
            stmt = gen_broader_cypher(narrower_name, domain, fullname, domain)
            cypher_log.append(stmt)
            if driver:
                with driver.session(**db_kwargs) as session:
                    session.run(stmt)
            n_broader += 1

    logger.info(
        "Pass 2 complete: %d BROADER/NARROWER pairs, %d stub concepts created",
        n_broader, n_stubs,
    )

    if driver:
        driver.close()

    # 5. Save Cypher log
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = output_dir / f"cypher_log_{timestamp}.cypher"
    log_path.write_text("\n\n".join(cypher_log), encoding="utf-8")
    logger.info("Cypher log saved to %s (%d statements)", log_path, len(cypher_log))

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "neo4j_database": neo4j_database,
        "ontology_file": str(ontology_path),
        "terms_loaded": len(terms),
        "concepts_created": n_concepts + n_stubs,
        "concepts_stubs": n_stubs,
        "terminologies_created": n_terminologies,
        "synonyms_linked": n_synonyms,
        "defined_as_edges": n_defined_as,
        "has_acronym_edges": n_has_acronym,
        "broader_narrower_pairs": n_broader,
        "total_cypher_statements": len(cypher_log),
        "cypher_log_path": str(log_path),
    }

    # 6. Append to journal
    journal_path = output_dir / "ontology_journal.json"
    journal = []
    if journal_path.exists():
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
    journal.append(summary)
    journal_path.write_text(json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Load S4 Ontology (Concept + Terminology nodes) into Neo4j"
    )
    parser.add_argument(
        "--ontology-file",
        type=Path,
        default=DEFAULT_ONTOLOGY_FILE,
        help=f"Path to enriched_terminologies.json (default: {DEFAULT_ONTOLOGY_FILE})",
    )
    parser.add_argument("--neo4j-uri", default="bolt://localhost:7687")
    parser.add_argument("--neo4j-user", default="neo4j")
    parser.add_argument("--neo4j-password", default="Neo4j123")
    parser.add_argument("--neo4j-database", default="diabetes")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for Cypher log and journal (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate Cypher without writing to Neo4j",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-load even if journal shows prior run",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )

    summary = load_ontology(
        ontology_path=args.ontology_file,
        neo4j_uri=args.neo4j_uri,
        neo4j_user=args.neo4j_user,
        neo4j_password=args.neo4j_password,
        neo4j_database=args.neo4j_database,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        force=args.force,
    )

    print(f"\nOntology load {'(dry run) ' if summary['dry_run'] else ''}complete:")
    print(f"  Terms in file:       {summary['terms_loaded']}")
    print(f"  Concepts created:    {summary['concepts_created']} ({summary['concepts_stubs']} stubs)")
    print(f"  Terminologies:       {summary['terminologies_created']}")
    print(f"  Synonyms linked:     {summary['synonyms_linked']}")
    print(f"  DEFINED_AS edges:    {summary['defined_as_edges']}")
    print(f"  HAS_ACRONYM edges:   {summary['has_acronym_edges']}")
    print(f"  BROADER/NARROWER:    {summary['broader_narrower_pairs']}")
    print(f"  Cypher statements:   {summary['total_cypher_statements']}")
    print(f"  Log:                 {summary['cypher_log_path']}")


if __name__ == "__main__":
    main()
