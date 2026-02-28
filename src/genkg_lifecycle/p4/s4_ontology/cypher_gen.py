"""Generate Cypher statements for the S4 Ontology Graph.

Creates Concept, Terminology nodes and their relationships:
  (Terminology)-[:DEFINED_AS]->(Concept)
  (Concept)-[:BROADER]->(Concept)
  (Concept)-[:NARROWER]->(Concept)
  (Terminology)-[:SYNONYM_OF]->(Terminology)
  (Terminology)-[:HAS_ACRONYM]->(Terminology)

Follows constraints defined in tool_queries.cypher:
  CREATE CONSTRAINT concept_id    FOR (c:Concept)     REQUIRE c.id IS UNIQUE
  CREATE CONSTRAINT terminology_id FOR (t:Terminology) REQUIRE t.id IS UNIQUE
"""

import hashlib
import json


def _param_value(val):
    """Format a value for inline Cypher literal representation."""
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


def _normalize(text: str) -> str:
    """Lowercase, strip, collapse whitespace."""
    return re.sub(r"\s+", " ", text.strip().lower())


def concept_id(fullname: str, domain: str) -> str:
    """Deterministic Concept ID from fullname + domain."""
    raw = f"concept:{domain}:{_normalize(fullname)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def terminology_id(term: str) -> str:
    """Deterministic Terminology ID from canonical term."""
    raw = f"term:{_normalize(term)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def gen_concept_cypher(entry: dict) -> str:
    """MERGE a Concept node from an enriched_terminologies entry."""
    cid = concept_id(entry["fullname"], entry.get("domain", ""))
    xrefs_json = json.dumps(entry.get("xrefs", []), ensure_ascii=False)

    # Collect optional rich fields as JSON strings for storage
    extras = {}
    for field in ("units", "reference_ranges", "severity_levels"):
        if entry.get(field):
            extras[field] = json.dumps(entry[field], ensure_ascii=False)

    # safety_thresholds: stored as a JSON string on the Concept node.
    # Queries 4a-4d return this to the LLM, which checks the reported value against
    # each threshold entry using the operator field ('lt', 'gt', 'gte', 'lte') and
    # decides whether to call escalate_by_condition.
    # To update thresholds: edit enriched_terminologies.json and re-run the S4 loader.
    if entry.get("safety_thresholds"):
        extras["safety_thresholds"] = json.dumps(entry["safety_thresholds"], ensure_ascii=False)

    lines = [
        f"MERGE (c:Concept {{id: {_param_value(cid)}}})",
        f"SET c.name = {_param_value(entry['fullname'])},",
        f"    c.class = {_param_value(entry.get('class'))},",
        f"    c.type = {_param_value(entry.get('type'))},",
        f"    c.domain = {_param_value(entry.get('domain'))},",
        f"    c.risk_category = {_param_value(entry.get('risk_category'))},",
        f"    c.policy_relevant = {_param_value(bool(entry.get('policy_relevant', False)))},",
        f"    c.definition = {_param_value(entry.get('definition'))},",
        f"    c.xrefs = {_param_value(xrefs_json)},",
        f"    c.source = 'enriched_terminologies';",
    ]
    # Append optional JSON fields
    for field, json_str in extras.items():
        lines.insert(-1, f"    c.{field} = {_param_value(json_str)},")

    return "\n".join(lines)


def gen_stub_concept_cypher(name: str, domain: str = "") -> str:
    """MERGE a minimal stub Concept for broader/narrower refs not in the file."""
    cid = concept_id(name, domain)
    lines = [
        f"MERGE (c:Concept {{id: {_param_value(cid)}}})",
        f"ON CREATE SET c.name = {_param_value(name)},",
        f"              c.source = 'stub';",
    ]
    return "\n".join(lines)


def gen_terminology_cypher(
    term: str,
    shortname: str,
    synonyms: list[str],
    source: str,
    definition: str | None,
    xrefs: list[dict],
) -> str:
    """MERGE a Terminology node for the canonical term."""
    tid = terminology_id(term)
    acronym = shortname if shortname.lower() != _normalize(term) else ""
    synonyms_text = " ".join(synonyms) if synonyms else ""
    xrefs_json = json.dumps(xrefs, ensure_ascii=False)

    lines = [
        f"MERGE (t:Terminology {{id: {_param_value(tid)}}})",
        f"SET t.term = {_param_value(term)},",
        f"    t.acronym = {_param_value(acronym)},",
        f"    t.synonyms = {_param_value(synonyms)},",
        f"    t.synonyms_text = {_param_value(synonyms_text)},",
        f"    t.source = {_param_value(source)},",
        f"    t.definition = {_param_value(definition)},",
        f"    t.xrefs = {_param_value(xrefs_json)};",
    ]
    return "\n".join(lines)


def gen_synonym_terminology_cypher(synonym: str, source: str) -> str:
    """MERGE a Terminology node for a synonym string."""
    tid = terminology_id(synonym)
    lines = [
        f"MERGE (t:Terminology {{id: {_param_value(tid)}}})",
        f"ON CREATE SET t.term = {_param_value(synonym)},",
        f"              t.source = {_param_value(source)};",
    ]
    return "\n".join(lines)


def gen_defined_as_cypher(term: str, fullname: str, domain: str) -> str:
    """MERGE (Terminology)-[:DEFINED_AS]->(Concept)."""
    tid = terminology_id(term)
    cid = concept_id(fullname, domain)
    return (
        f"MATCH (t:Terminology {{id: {_param_value(tid)}}})\n"
        f"MATCH (c:Concept {{id: {_param_value(cid)}}})\n"
        f"MERGE (t)-[:DEFINED_AS]->(c);"
    )


def gen_synonym_of_cypher(synonym: str, canonical_term: str) -> str:
    """MERGE (synonym Terminology)-[:SYNONYM_OF]->(canonical Terminology)."""
    sid = terminology_id(synonym)
    cid = terminology_id(canonical_term)
    return (
        f"MATCH (s:Terminology {{id: {_param_value(sid)}}})\n"
        f"MATCH (c:Terminology {{id: {_param_value(cid)}}})\n"
        f"MERGE (s)-[:SYNONYM_OF]->(c);"
    )


def gen_has_acronym_cypher(full_term: str, acronym: str) -> str:
    """MERGE (full Terminology)-[:HAS_ACRONYM]->(acronym Terminology)."""
    fid = terminology_id(full_term)
    aid = terminology_id(acronym)
    return (
        f"MATCH (f:Terminology {{id: {_param_value(fid)}}})\n"
        f"MATCH (a:Terminology {{id: {_param_value(aid)}}})\n"
        f"MERGE (f)-[:HAS_ACRONYM]->(a);"
    )


def gen_broader_cypher(
    child_fullname: str,
    child_domain: str,
    parent_name: str,
    parent_domain: str,
) -> str:
    """MERGE (child)-[:BROADER]->(parent) and inverse [:NARROWER]."""
    child_cid = concept_id(child_fullname, child_domain)
    parent_cid = concept_id(parent_name, parent_domain)
    return (
        f"MATCH (child:Concept {{id: {_param_value(child_cid)}}})\n"
        f"MATCH (parent:Concept {{id: {_param_value(parent_cid)}}})\n"
        f"MERGE (child)-[:BROADER]->(parent)\n"
        f"MERGE (parent)-[:NARROWER]->(child);"
    )


def gen_constraint_cypher() -> list[str]:
    """S4 uniqueness constraints."""
    return [
        "CREATE CONSTRAINT concept_id IF NOT EXISTS FOR (c:Concept) REQUIRE c.id IS UNIQUE;",
        "CREATE CONSTRAINT terminology_id IF NOT EXISTS FOR (t:Terminology) REQUIRE t.id IS UNIQUE;",
    ]


def gen_index_cypher() -> list[str]:
    """S4 fulltext indexes for term resolution."""
    return [
        (
            "CREATE FULLTEXT INDEX terminology_fulltext_index IF NOT EXISTS\n"
            "FOR (t:Terminology)\n"
            "ON EACH [t.term, t.acronym];"
        ),
        (
            "CREATE FULLTEXT INDEX terminology_synonyms_index IF NOT EXISTS\n"
            "FOR (t:Terminology)\n"
            "ON EACH [t.synonyms_text];"
        ),
    ]
