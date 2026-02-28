"""Extract Entity nodes from Claim extracted_metadata and generate Cypher.

No LLM calls — purely parses the structured metadata already extracted
by the Claim pipeline. Entities are deduplicated by normalized name +
entity_type, producing one Entity node per unique concept across all Claims.

Relationship: (Claim)-[:MENTIONS]->(Entity)
"""

import hashlib
import json
import logging
import re

from cypher_gen import _param_value, claim_id, plain_claim_id

logger = logging.getLogger(__name__)

# Maps category → list of (field_name, entity_type) pairs.
# Each field value becomes an Entity node if non-null/non-empty.
ENTITY_FIELD_MAP: dict[str, list[tuple[str, str]]] = {
    "ReferenceRange": [
        ("measurement", "Measurement"),
    ],
    "DosageInstruction": [
        ("medication", "Medication"),
        ("condition", "Condition"),
    ],
    "DiagnosticCriteria": [
        ("condition", "Condition"),
        ("method", "Procedure"),
    ],
    "RiskFactor": [
        ("factor", "RiskFactor"),
        ("associated_condition", "Condition"),
    ],
    "ClinicalProcedure": [
        ("procedure_name", "Procedure"),
    ],
    "FrequencyRecommendation": [
        ("activity", "Activity"),
    ],
    "EligibilityCriteria": [
        ("program", "Program"),
    ],
    "FundingEntitlement": [
        ("program", "Program"),
        ("support_item", "SupportItem"),
    ],
    "EmergencyProtocol": [
        ("trigger_condition", "Condition"),
    ],
    "ContactResource": [
        ("organisation", "Organisation"),
    ],
    "DefinitionExplanation": [
        ("term", "Concept"),
    ],
}


def normalize_entity_name(name: str) -> str:
    """Normalize an entity name for deduplication.

    Lowercase, strip whitespace, collapse internal whitespace,
    strip trailing punctuation.
    """
    s = name.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(".,;:!?")
    return s


def entity_id(normalized_name: str, entity_type: str = "") -> str:
    """Deterministic Entity ID from normalized name only.

    entity_type is intentionally excluded from the hash so that the same
    real-world concept (e.g. 'HbA1c') resolves to a single node regardless
    of which extraction category produced it. Type conflicts are resolved by
    TYPE_PRIORITY in collect_unique_entities().
    """
    return hashlib.sha256(normalized_name.encode()).hexdigest()[:16]


def extract_entities_from_result(result: dict) -> list[dict]:
    """Parse one chunk extraction result and yield entity references.

    Args:
        result: A per-chunk extraction result dict with "chunk_id",
                "extractions" (category → items list).

    Returns:
        List of dicts: {eid, name, display_name, entity_type,
                        claim_id, category}
    """
    chunk_id_val = result["chunk_id"]
    extractions = result.get("extractions", {})
    entities = []

    for category, items in extractions.items():
        field_map = ENTITY_FIELD_MAP.get(category, [])
        if not field_map:
            continue

        for ordinal, item in enumerate(items):
            cid = claim_id(chunk_id_val, category, ordinal)

            for field_name, etype in field_map:
                raw_value = item.get(field_name)
                if not raw_value or not isinstance(raw_value, str):
                    continue
                raw_value = raw_value.strip()
                if not raw_value:
                    continue

                norm = normalize_entity_name(raw_value)
                if not norm:
                    continue

                eid = entity_id(norm, etype)
                entities.append({
                    "eid": eid,
                    "name": norm,
                    "display_name": raw_value,
                    "entity_type": etype,
                    "claim_id": cid,
                    "category": category,
                })

    return entities


# Priority order for resolving same-name entities extracted under different types.
# Lower index = higher priority (more domain-specific wins over generic).
TYPE_PRIORITY: list[str] = [
    "Measurement",   # most specific: numeric clinical concepts (HbA1c, BGL)
    "Medication",
    "Procedure",
    "Condition",
    "RiskFactor",
    "Activity",
    "SupportItem",
    "Organisation",
    "Program",
    "Concept",       # least specific: DefinitionExplanation catch-all
]


def _type_rank(entity_type: str) -> int:
    """Return priority rank — lower is higher priority."""
    try:
        return TYPE_PRIORITY.index(entity_type)
    except ValueError:
        return len(TYPE_PRIORITY)


def collect_unique_entities(
    all_entity_refs: list[dict],
) -> dict[str, dict]:
    """Deduplicate entity references into unique Entity records.

    Since entity_id() is name-only, all refs for the same normalized name
    land in the same bucket regardless of extraction category. When multiple
    entity_type values are observed for the same name, TYPE_PRIORITY picks
    the most domain-specific one (e.g. 'Measurement' beats 'Concept').

    Args:
        all_entity_refs: Flat list from extract_entities_from_result() calls.

    Returns:
        Dict keyed by entity_id → {eid, name, display_name, entity_type,
        mention_count, source_categories, claim_ids}.
    """
    entities: dict[str, dict] = {}
    for ref in all_entity_refs:
        eid = ref["eid"]
        if eid not in entities:
            entities[eid] = {
                "eid": eid,
                "name": ref["name"],
                "display_name": ref["display_name"],
                "entity_type": ref["entity_type"],
                "mention_count": 0,
                "source_categories": set(),
                "claim_ids": set(),
            }
        else:
            # Keep the highest-priority type seen so far
            current_rank = _type_rank(entities[eid]["entity_type"])
            incoming_rank = _type_rank(ref["entity_type"])
            if incoming_rank < current_rank:
                logger.debug(
                    "Entity '%s': promoting type %s → %s",
                    ref["name"], entities[eid]["entity_type"], ref["entity_type"],
                )
                entities[eid]["entity_type"] = ref["entity_type"]

        entities[eid]["mention_count"] += 1
        entities[eid]["source_categories"].add(ref["category"])
        entities[eid]["claim_ids"].add(ref["claim_id"])

    # Convert sets to sorted lists for deterministic output
    for ent in entities.values():
        ent["source_categories"] = sorted(ent["source_categories"])
        ent["claim_ids"] = sorted(ent["claim_ids"])

    return entities


def gen_entity_constraint_cypher() -> list[str]:
    """Entity uniqueness constraint and fulltext index."""
    return [
        "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE;",
        (
            "CREATE FULLTEXT INDEX entity_fulltext_index IF NOT EXISTS\n"
            "FOR (e:Entity)\n"
            "ON EACH [e.name, e.display_name];"
        ),
    ]


def gen_entity_cypher(entity: dict) -> str:
    """Generate MERGE for an Entity node."""
    lines = [
        f"MERGE (e:Entity {{id: {_param_value(entity['eid'])}}})",
        f"SET e.name = {_param_value(entity['name'])},",
        f"    e.display_name = {_param_value(entity['display_name'])},",
        f"    e.entity_type = {_param_value(entity['entity_type'])},",
        f"    e.mention_count = {entity['mention_count']},",
        f"    e.source_categories = {_param_value(entity['source_categories'])},",
        f"    e.created_at = datetime();",
    ]
    return "\n".join(lines)


def gen_mentions_cypher(cid: str, eid: str) -> str:
    """Generate MERGE for (Claim)-[:MENTIONS]->(Entity)."""
    lines = [
        f"MATCH (cl:Claim {{id: {_param_value(cid)}}})",
        f"MATCH (e:Entity {{id: {_param_value(eid)}}})",
        f"MERGE (cl)-[:MENTIONS]->(e);",
    ]
    return "\n".join(lines)
