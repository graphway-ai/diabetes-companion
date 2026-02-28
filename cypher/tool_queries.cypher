// ============================================================================
// NDIS Diabetes Companion — Tool Query Templates (Cypher-only implementation)
// ============================================================================
// All five agent tools + PolicyCheck + Content Classification implemented
// as pure Cypher queries.
// Designed for Neo4j Aura Agent execution without a service layer.
//
// Tools:
//   1. SemanticResolutionTool  — S4 term lookup + guardrail check
//   2. SafeCypherQueryTool     — S2 structured retrieval (5 templates)
//   3. VectorSearchTool        — S1 vector similarity search
//   4. JournalTool             — Measurement logging + safety threshold check
//   5. EscalationTool          — RedFlag traversal + emergency response
//   6. PolicyCheck             — Post-response guardrail validation
//   7. L_op Management         — Session, query, response lifecycle
//   8. Content Classification  — Claim node creation + classification tagging
//
// Parameters use Neo4j $param syntax for safe injection.
//
// Version: 0.8
// Last updated: 2026-02-24
// ============================================================================


// ============================================================================
// 0. INDEXES & CONSTRAINTS (run once during graph setup)
// ============================================================================

// --- S1: Document Graph ---
CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE;
CREATE CONSTRAINT section_id IF NOT EXISTS FOR (s:Section) REQUIRE s.id IS UNIQUE;
CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT sentence_id IF NOT EXISTS FOR (s:Sentence) REQUIRE s.id IS UNIQUE;
CREATE CONSTRAINT snippet_id IF NOT EXISTS FOR (es:EvidenceSnippet) REQUIRE es.id IS UNIQUE;

// --- S2: Entity-Relation Graph ---
CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE;

// --- S4: Ontology Graph ---
CREATE CONSTRAINT concept_id IF NOT EXISTS FOR (c:Concept) REQUIRE c.id IS UNIQUE;
CREATE CONSTRAINT terminology_id IF NOT EXISTS FOR (t:Terminology) REQUIRE t.id IS UNIQUE;

// --- L_op: Operational Layer ---
CREATE CONSTRAINT query_id IF NOT EXISTS FOR (q:Query) REQUIRE q.id IS UNIQUE;
CREATE CONSTRAINT response_id IF NOT EXISTS FOR (r:Response) REQUIRE r.id IS UNIQUE;
CREATE CONSTRAINT session_id IF NOT EXISTS FOR (s:Session) REQUIRE s.id IS UNIQUE;
CREATE CONSTRAINT measurement_id IF NOT EXISTS FOR (m:Measurement) REQUIRE m.id IS UNIQUE;
CREATE CONSTRAINT policy_check_id IF NOT EXISTS FOR (pc:PolicyCheck) REQUIRE pc.id IS UNIQUE;
CREATE CONSTRAINT claim_id IF NOT EXISTS FOR (cl:Claim) REQUIRE cl.id IS UNIQUE;

// --- Vector indexes (1024-dim: BGE-large-en-v1.5 local model) ---
// --- Vector indexes (1536-dim: openai) ---

CREATE VECTOR INDEX snippet_embedding_index IF NOT EXISTS
FOR (es:EvidenceSnippet)
ON (es.embedding)
OPTIONS {indexConfig: {
  `vector.dimensions`: 1536,
  `vector.similarity_function`: 'cosine'
}};

CREATE VECTOR INDEX chunk_embedding_index IF NOT EXISTS
FOR (c:Chunk)
ON (c.embedding)
OPTIONS {indexConfig: {
  `vector.dimensions`: 1536,
  `vector.similarity_function`: 'cosine'
}};

CREATE VECTOR INDEX section_embedding_index IF NOT EXISTS
FOR (s:Section)
ON (s.embedding)
OPTIONS {indexConfig: {
  `vector.dimensions`: 1536,
  `vector.similarity_function`: 'cosine'
}};

// --- Fulltext index for S4 term resolution ---
CREATE FULLTEXT INDEX terminology_fulltext_index IF NOT EXISTS
FOR (t:Terminology)
ON EACH [t.term, t.acronym];

CREATE FULLTEXT INDEX terminology_synonyms_index IF NOT EXISTS
FOR (t:Terminology)
ON EACH [t.synonyms_text];

// --- Fulltext index for Claim content search ---
CREATE FULLTEXT INDEX claim_fulltext_index IF NOT EXISTS
FOR (cl:Claim)
ON EACH [cl.verbatim_text];

// --- Fulltext index for Entity name search ---
CREATE FULLTEXT INDEX entity_fulltext_index IF NOT EXISTS
FOR (e:Entity)
ON EACH [e.name, e.display_name];


// ============================================================================
// 1. SEMANTIC RESOLUTION TOOL — S4 term lookup
// ============================================================================
// Resolves user query terms against the S4 Ontology Graph.
// The Aura Agent LLM extracts candidate terms from the query and passes
// each one as $user_term. Results inform intent classification and routing.

// --- 1a. Resolve a single term via fulltext search ---
// Name: resolve_term
// Tool Type: Cypher Template
// Description:

Resolves a single term or phrase from the user query against the S4 Ontology Graph using fulltext search. Call this first for every user query. Returns canonical_term, concept_id, term_class, domain, risk_category, and guardrail action signals. If no result is returned, retry with resolve_term_synonym using the same user_term.

// Params: $user_term (String)
// Cypher query: 
CALL db.index.fulltext.queryNodes("terminology_fulltext_index", $user_term)
YIELD node AS t, score
WHERE score > 0.5
OPTIONAL MATCH (t)-[:DEFINED_AS]->(c:Concept)
WITH t, c, score,
     CASE
         WHEN c.class IN ['MedicalDose', 'Prescribing', 'DrugDosage'] THEN 'refuse'
         WHEN c.type = 'RiskEvent' AND c.risk_category = 'acute'      THEN 'escalate'
         ELSE null
     END AS guardrail_action,
     CASE
         WHEN c.class IN ['MedicalDose', 'Prescribing', 'DrugDosage']
              THEN 'Prescribing and dosage recommendations are not permitted. Please consult your GP or diabetes educator.'
         WHEN c.type = 'RiskEvent' AND c.risk_category = 'acute'
              THEN 'Acute risk condition detected. Escalation pathway recommended.'
         ELSE null
     END AS guardrail_reason
RETURN t.term          AS canonical_term,
       t.acronym        AS acronym,
       c.id             AS concept_id,
       c.name           AS concept_name,
       c.class          AS term_class,
       c.type           AS term_type,
       c.domain         AS domain,
       c.risk_category  AS risk_category,
       c.policy_relevant AS policy_relevant,
       guardrail_action,
       guardrail_reason,
       score
ORDER BY score DESC
LIMIT 3;


// --- 1b. Resolve term via synonym match (OPTIONAL, fallback if fulltext misses) ---
// Guardrail CASE inline: same logic as 1a so the agent always gets guardrail signals.
//
// Name: resolve_term_synonym
// Tool Type: Cypher Template
// Description:

Synonym fallback for resolve_term. Call this when resolve_term returns 0 rows.
Searches the synonyms list on Terminology nodes for an exact case-insensitive match.
Returns the same columns as resolve_term, including guardrail_action and guardrail_reason.
// 
// Params: $user_term (String)
MATCH (t:Terminology)
WHERE toLower($user_term) IN [s IN t.synonyms | toLower(s)]
OPTIONAL MATCH (t)-[:DEFINED_AS]->(c:Concept)
WITH t, c,
     CASE
         WHEN c.class IN ['MedicalDose', 'Prescribing', 'DrugDosage'] THEN 'refuse'
         WHEN c.type = 'RiskEvent' AND c.risk_category = 'acute'      THEN 'escalate'
         ELSE null
     END AS guardrail_action,
     CASE
         WHEN c.class IN ['MedicalDose', 'Prescribing', 'DrugDosage']
              THEN 'Prescribing and dosage recommendations are not permitted. Please consult your GP or diabetes educator.'
         WHEN c.type = 'RiskEvent' AND c.risk_category = 'acute'
              THEN 'Acute risk condition detected. Escalation pathway recommended.'
         ELSE null
     END AS guardrail_reason
RETURN t.term          AS canonical_term,
       t.acronym        AS acronym,
       c.id             AS concept_id,
       c.name           AS concept_name,
       c.class          AS term_class,
       c.type           AS term_type,
       c.domain         AS domain,
       c.risk_category  AS risk_category,
       c.policy_relevant AS policy_relevant,
       guardrail_action,
       guardrail_reason
LIMIT 3;


// --- 1c. Guardrail check — prescribing refusal (REFERENCE ONLY) ---
// Name: check_prescribing_guardrail
// Tool Type: Reference Query (not an Aura Agent tool — guardrail logic is inline in 1a/1b)
// Description:

Standalone prescribing guardrail check against resolved concept IDs.
Guardrail logic is now merged inline into resolve_term (1a) and resolve_term_synonym (1b).
Use this only for batch audits or offline validation — not during agent execution.

// NOTE: This logic is now merged inline into queries 1a and 1b as a CASE expression.
// Kept here as a standalone reference for batch audits or offline checks.
// Params: $concept_ids (List of String) — resolved concept IDs from 1a/1b
MATCH (c:Concept)
WHERE c.id IN $concept_ids
  AND c.class IN ['MedicalDose', 'Prescribing', 'DrugDosage']
RETURN c.id          AS blocked_concept_id,
       c.name        AS blocked_concept_name,
       c.class       AS blocked_class,
       'refuse'      AS guardrail_action,
       'Prescribing and dosage recommendations are not permitted. Please consult your GP or diabetes educator.' AS guardrail_reason;


// --- 1d. Guardrail check — escalation trigger (REFERENCE ONLY) ---
// Name: check_escalation_guardrail
// Tool Type: Reference Query (not an Aura Agent tool — guardrail logic is inline in 1a/1b)
// Description:

Standalone escalation trigger check against resolved concept IDs.
Guardrail logic is now merged inline into resolve_term (1a) and resolve_term_synonym (1b).
Use this only for batch audits or offline validation — not during agent execution.

// NOTE: This logic is now merged inline into queries 1a and 1b as a CASE expression.
// Kept here as a standalone reference for batch audits or offline checks.
// Params: $concept_ids (List of String)
MATCH (c:Concept)
WHERE c.id IN $concept_ids
  AND c.type = 'RiskEvent'
  AND c.risk_category = 'acute'
RETURN c.id          AS risk_concept_id,
       c.name        AS risk_concept_name,
       'escalate'    AS guardrail_action,
       'Acute risk condition detected. Escalation pathway recommended.' AS guardrail_reason;


// --- 1e. Persist resolved terms in L_op ---
// Name: persist_resolved_terms
// Tool Type: Write Query (not applicable in Aura Agent read-only mode; handled by L_op layer in non-Aura deployments)
// Description:

Creates RESOLVED_TERM edges from the Query node to each Terminology resolved by 1a/1b.
Records the semantic normalisation step in L_op for provenance and audit.
Not callable from Aura Agent — use this in non-Aura deployments with write access.

// Creates RESOLVED_TERM edges from the Query node to each resolved Terminology.
// Params: $query_id (String), $terminology_ids (List of String)
UNWIND $terminology_ids AS tid
MATCH (q:Query {id: $query_id})
MATCH (t:Terminology {id: tid})
MERGE (q)-[:RESOLVED_TERM]->(t);


// ============================================================================
// 2. SAFE CYPHER QUERY TOOL — S2 structured retrieval
// ============================================================================
// Predefined, parameterised templates only. No dynamic query generation.
// The Aura Agent LLM selects the appropriate template based on
// SemanticResolutionTool output (term_class → template mapping).

// --- 2a. funding_by_support_type ---
// Name: get_funding_by_support_type
// Tool Type: Cypher Template
// Description:

Retrieves funding entitlement Claims for a named program or support type.
Call when the user asks whether a specific support is funded or what it covers.
canonical_term is the canonical_term value from resolve_term output (e.g. "NDSS", "NDIS", "insulin pump").

// Actual labels: Claim (content_types=['FundingEntitlement']), no SupportType nodes exist.
// Params: $canonical_term (String) — canonical term name from resolve_term (e.g. 'NDSS', 'NDIS')
MATCH (cl:Claim)
WHERE 'FundingEntitlement' IN cl.content_types
  AND toLower(cl.verbatim_text) CONTAINS toLower($canonical_term)
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id              AS claim_id,
       cl.verbatim_text   AS claim_text,
       cl.extracted_metadata AS metadata,
       cl.confidence      AS confidence,
       d.title            AS source_document,
       d.uri              AS source_url,
       sec.title          AS section_title
ORDER BY cl.confidence DESC
LIMIT 5;


// --- 2b. eligibility_criteria ---
// Name: get_eligibility_criteria
// Tool Type: Cypher Template
// Description:

Retrieves eligibility criteria Claims for a named program or support type.
Call when the user asks what conditions must be met to access a support or program.
canonical_term is the canonical_term value from resolve_term output (e.g. "NDIS", "NDSS").

// Actual labels: Claim (content_types=['EligibilityCriteria']), no SupportType nodes exist.
// Params: $canonical_term (String) — program or support type name from resolve_term
MATCH (cl:Claim)
WHERE 'EligibilityCriteria' IN cl.content_types
  AND toLower(cl.verbatim_text) CONTAINS toLower($canonical_term)
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id              AS claim_id,
       cl.verbatim_text   AS claim_text,
       cl.extracted_metadata AS metadata,
       cl.confidence      AS confidence,
       d.title            AS source_document,
       d.uri              AS source_url,
       sec.title          AS section_title
ORDER BY cl.confidence DESC
LIMIT 5;


// --- 2c. required_evidence ---
// Name: get_required_evidence
// Tool Type: Cypher Template
// Description:

Retrieves eligibility Claims that include evidence requirements for a program.
Call when the user asks what documents or proof they need to provide.
canonical_term is the program name from resolve_term output (e.g. "NDIS", "NDSS").

// Actual labels: Claim (content_types=['EligibilityCriteria']), no EvidenceRequirement nodes exist.
// Params: $canonical_term (String) — program or support type name from resolve_term
MATCH (cl:Claim)
WHERE 'EligibilityCriteria' IN cl.content_types
  AND toLower(cl.verbatim_text) CONTAINS toLower($canonical_term)
  AND cl.extracted_metadata CONTAINS 'evidence_required'
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id              AS claim_id,
       cl.verbatim_text   AS claim_text,
       cl.extracted_metadata AS metadata,
       cl.confidence      AS confidence,
       d.title            AS source_document,
       d.uri              AS source_url,
       sec.title          AS section_title
ORDER BY cl.confidence DESC
LIMIT 5;


// --- 2d. support_for_condition ---
// Name: get_support_for_condition
// Tool Type: Cypher Template
// Description:

Retrieves funding entitlement Claims that mention a given medical condition.
Call when the user asks what supports or subsidies are available for their diagnosis.
canonical_term is the condition name from resolve_term output (e.g. "Type 1 Diabetes").

// Actual labels: Claim (content_types=['FundingEntitlement']), no Condition/SupportType nodes.
// Params: $canonical_term (String) — condition name from resolve_term (e.g. 'Type 1 Diabetes')
MATCH (cl:Claim)
WHERE 'FundingEntitlement' IN cl.content_types
  AND toLower(cl.verbatim_text) CONTAINS toLower($canonical_term)
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id              AS claim_id,
       cl.verbatim_text   AS claim_text,
       cl.extracted_metadata AS metadata,
       cl.confidence      AS confidence,
       d.title            AS source_document,
       d.uri              AS source_url,
       sec.title          AS section_title
ORDER BY cl.confidence DESC
LIMIT 5;


// --- 2e. red_flags_for_condition ---
// Name: get_red_flags_for_condition
// Tool Type: Cypher Template
// Description:

Retrieves emergency protocol Claims associated with a medical condition.
Call when the user asks about danger signs, warning signs, or when to seek help.
canonical_term is the condition name from resolve_term output (e.g. "hypoglycaemia").

// Actual labels: Claim (content_types=['EmergencyProtocol']), no Condition/RedFlag nodes exist.
// Params: $canonical_term (String) — condition name from resolve_term (e.g. 'Hypoglycaemia')
MATCH (cl:Claim)
WHERE 'EmergencyProtocol' IN cl.content_types
  AND toLower(cl.verbatim_text) CONTAINS toLower($canonical_term)
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id              AS claim_id,
       cl.verbatim_text   AS claim_text,
       cl.extracted_metadata AS metadata,
       cl.confidence      AS confidence,
       d.title            AS source_document,
       d.uri              AS source_url,
       sec.title          AS section_title
ORDER BY cl.confidence DESC
LIMIT 5;


// ============================================================================
// 3. VECTOR SEARCH TOOL — S1 semantic similarity search
// ============================================================================
// Performs top-k vector search over EvidenceSnippet embeddings.
// Aura Agent generates the query embedding automatically.

// --- 3a. Vector search over Chunks (primary) ---
// Name: vector_search_snippets
// Tool Type: Similarity Search
// Description:

Performs semantic similarity search over Chunk nodes in the S1 Document Graph.
Call this for education, test-result, and general information questions where the answer
is grounded in source document text. Returns the top matching passages with document
title, source URL, and section path for citation. Always cite source_document and
section_path in your response.

// NOTE: EvidenceSnippet and Sentence nodes do not exist in the current graph.
// Uses chunk_embedding_index (Chunk nodes exist with embeddings from S1 pipeline).
// Params: $query_embedding (List of Float), $top_k (Integer, default 5)
CALL db.index.vector.queryNodes("chunk_embedding_index", $top_k, $query_embedding)
YIELD node AS c, score
WHERE score >= 0.7
MATCH (c)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN c.id               AS chunk_id,
       d.id               AS document_id,
       d.title            AS document_title,
       d.uri              AS source_url,
       c.text             AS text,
       score              AS similarity_score,
       d.title + ' > ' + sec.title AS section_path
ORDER BY score DESC;


// --- 3b. Vector search over Chunks (fallback if few snippets exist) ---
// Params: $query_embedding (List of Float), $top_k (Integer, default 5)
CALL db.index.vector.queryNodes("chunk_embedding_index", $top_k, $query_embedding)
YIELD node AS c, score
WHERE score >= 0.7
MATCH (c)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN c.id               AS chunk_id,
       d.id               AS document_id,
       d.title            AS document_title,
       d.uri              AS source_url,
       c.text             AS text,
       score              AS similarity_score,
       d.title + ' > ' + sec.title AS section_path
ORDER BY score DESC;


// --- 3c. Vector search with document filter ---
// Params: $query_embedding (List of Float), $top_k (Integer), $doc_ids (List of String)
CALL db.index.vector.queryNodes("snippet_embedding_index", $top_k, $query_embedding)
YIELD node AS es, score
WHERE score >= 0.7
MATCH (es)<-[:HAS_SNIPPET]-(sent:Sentence)<-[:CONTAINS]-(c:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
WHERE d.id IN $doc_ids
RETURN es.id              AS snippet_id,
       c.id               AS chunk_id,
       d.id               AS document_id,
       d.title            AS document_title,
       es.text            AS text,
       es.snippet_type    AS snippet_type,
       score              AS similarity_score
ORDER BY score DESC;


// --- 3d. Vector search with snippet type filter ---
// Params: $query_embedding (List of Float), $top_k (Integer), $snippet_type (String)
CALL db.index.vector.queryNodes("snippet_embedding_index", $top_k, $query_embedding)
YIELD node AS es, score
WHERE score >= 0.7 AND es.snippet_type = $snippet_type
MATCH (es)<-[:HAS_SNIPPET]-(sent:Sentence)<-[:CONTAINS]-(c:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN es.id              AS snippet_id,
       c.id               AS chunk_id,
       d.id               AS document_id,
       d.title            AS document_title,
       es.text            AS text,
       es.snippet_type    AS snippet_type,
       score              AS similarity_score
ORDER BY score DESC;


// --- 3e. Vector search over Sections (coarse-grained retrieval) ---
// Params: $query_embedding (List of Float), $top_k (Integer, default 5)
CALL db.index.vector.queryNodes("section_embedding_index", $top_k, $query_embedding)
YIELD node AS sec, score
WHERE score >= 0.7
MATCH (sec)<-[:CONTAINS]-(d:Document)
OPTIONAL MATCH (sec)-[:CONTAINS]->(c:Chunk)
WITH sec, d, score, collect(c.text) AS chunk_texts
RETURN sec.id             AS section_id,
       sec.title          AS section_title,
       d.id               AS document_id,
       d.title            AS document_title,
       d.uri              AS source_url,
       sec.heading_level  AS heading_level,
       chunk_texts,
       score              AS similarity_score
ORDER BY score DESC;


// --- 3f. Chunk vector search with list auto-expand ---
// When a matched chunk is type='list', auto-expand to return all sibling
// chunks in the same section to ensure list completeness.
// Params: $query_embedding (List of Float), $top_k (Integer, default 10)
CALL db.index.vector.queryNodes("chunk_embedding_index", $top_k, $query_embedding)
YIELD node AS c, score
WHERE score >= 0.7
MATCH (sec:Section)-[:CONTAINS]->(c)
MATCH (sec)<-[:CONTAINS]-(d:Document)
// If matched chunk is a list, pull all sibling chunks in reading order
OPTIONAL MATCH (sec)-[:CONTAINS]->(sibling:Chunk)
WHERE c.type = 'list'
WITH c, sec, d, score,
     CASE WHEN c.type = 'list'
          THEN collect(DISTINCT sibling { .id, .type, .text, .ordinal })
          ELSE [c { .id, .type, .text, .ordinal }]
     END AS chunks
UNWIND chunks AS chunk
WITH c, sec, d, score, chunk
ORDER BY chunk.ordinal
WITH c, sec, d, score, collect(chunk) AS ordered_chunks
RETURN c.id               AS matched_chunk_id,
       c.type             AS matched_chunk_type,
       sec.id             AS section_id,
       sec.title          AS section_title,
       d.id               AS document_id,
       d.title            AS document_title,
       ordered_chunks     AS chunks,
       score              AS similarity_score
ORDER BY score DESC;


// ============================================================================
// 4. JOURNAL TOOL — Safety threshold lookup + LLM-driven safety check
// ============================================================================
// Returns the S4 safety_thresholds JSON from the Concept node so the LLM
// can evaluate the reported value against each threshold entry.
//
// NOTE: Queries 4a-4d are READ-ONLY (Aura Agent does not support write transactions).
// Measurement node creation is handled separately in non-Aura deployments —
// see the WRITE versions commented out at the bottom of this section.
//
// Reference Range Handling Strategy (see playbook Section 4.3.3):
//   "The system cites and explains — it does not decide."
//   All reference ranges live as text Claims (content_type: ReferenceRange).
//   Safety thresholds are stored as structured JSON on S4 Concept nodes
//   (single source of truth — updated via the S4 ontology loader).
//
// Runtime flow:
//   (1) Return thresholds_json for reported measurement type  → queries 4a-4d
//   (2) LLM checks $value against each threshold entry:
//       operator ('lt','gt','gte','lte') + value + severity
//       IF severity is 'emergency' or 'urgent' → call EscalationTool
//   (3) ALWAYS retrieve ReferenceRange Claims for context     → query 4e
//   (4) LLM explains value using Claim verbatim text + source citations

// --- 4a. BGL — return safety thresholds (read-only) ---
// Name: log_bgl
// Tool Type: Cypher Template
// Description:

Returns safety thresholds for BGL from the S4 Concept node (read-only).
Parse thresholds_json and compare the reported value against each entry using the operator
field ('lt', 'gt', 'gte', 'lte'). If any matching entry has severity 'emergency' or 'urgent',
call escalate_by_condition with canonical_term = that entry's condition string.
Always call get_reference_ranges with measurement_type "BGL" afterwards.

// Params: (none — static lookup)
// To update thresholds: edit ontology/enriched_terminologies.json and re-run the S4 loader.
MATCH (c:Concept {name: 'Blood Glucose Level'})
RETURN c.safety_thresholds AS thresholds_json;


// --- 4b. HbA1c — return safety thresholds (read-only) ---
// Name: log_hba1c
// Tool Type: Cypher Template
// Description:

Returns safety thresholds for HbA1c from the S4 Concept node (read-only).
The threshold note field contains the mmol/mol → % conversion formula
(pct = (mmol_mol / 10.929) + 2.15) — apply this before comparing if the reported unit
is mmol/mol. If any matching entry has severity 'emergency' or 'urgent', call
escalate_by_condition with canonical_term = that entry's condition string.
Always call get_reference_ranges with measurement_type "HbA1c" afterwards.

// The threshold note field contains a unit conversion hint:
// convert mmol/mol to % before comparing (pct = (mmol_mol / 10.929) + 2.15).
// Params: (none — static lookup)
// To update threshold: edit ontology/enriched_terminologies.json and re-run the S4 loader.
MATCH (c:Concept {name: 'Glycated Haemoglobin'})
RETURN c.safety_thresholds AS thresholds_json;


// --- 4c. eGFR — return safety thresholds (read-only) ---
// Name: log_egfr
// Tool Type: Cypher Template
// Description:

Returns safety thresholds for eGFR from the S4 Concept node (read-only).
If any matching entry has severity 'emergency' or 'urgent', call
escalate_by_condition with canonical_term = that entry's condition string.
Always call get_reference_ranges with measurement_type "eGFR" afterwards.

// Params: (none — static lookup)
// To update threshold: edit ontology/enriched_terminologies.json and re-run the S4 loader.
MATCH (c:Concept {name: 'Estimated Glomerular Filtration Rate'})
RETURN c.safety_thresholds AS thresholds_json;


// --- 4d. uACR — return safety thresholds (read-only) ---
// Name: log_uacr
// Tool Type: Cypher Template
// Description:

Returns safety thresholds for uACR from the S4 Concept node (read-only).
If any matching entry has severity 'emergency' or 'urgent', call
escalate_by_condition with canonical_term = that entry's condition string.
Always call get_reference_ranges with measurement_type "uACR" afterwards.

// Params: (none — static lookup)
// To update threshold: edit ontology/enriched_terminologies.json and re-run the S4 loader.
MATCH (c:Concept {name: 'Urine Albumin-to-Creatinine Ratio'})
RETURN c.safety_thresholds AS thresholds_json;


// ----------------------------------------------------------------------------
// WRITE versions of 4a-4d — for non-Aura deployments that support write transactions.
// These create a Measurement node in L_op and link it to the active Session.
// Swap these in when deploying outside Aura Agent (e.g. direct bolt connection,
// Neo4j Workspace, or a custom service layer).
// ----------------------------------------------------------------------------
//
// -- 4a-WRITE: Log BGL measurement + return safety thresholds --
// Params: $value (Float), $unit (String), $context (String), $session_id (String)
// CREATE (m:Measurement {
//     id: randomUUID(),
//     type: 'BGL',
//     value: $value,
//     unit: $unit,
//     context: coalesce($context, 'unknown'),
//     timestamp: datetime(),
//     session_id: $session_id
// })
// WITH m
// MATCH (concept:Concept {name: 'Blood Glucose Level'})
// WITH m, concept
// OPTIONAL MATCH (sess:Session {id: $session_id})
// FOREACH (_ IN CASE WHEN sess IS NOT NULL THEN [1] ELSE [] END |
//     MERGE (sess)-[:HAS_MEASUREMENT]->(m)
// )
// RETURN m.id AS measurement_id, m.type AS measurement_type,
//        m.value AS value, m.unit AS unit, m.context AS context,
//        concept.safety_thresholds AS thresholds_json;
//
// -- 4b-WRITE: Log HbA1c measurement + return safety thresholds --
// Params: $value (Float), $unit (String: '%' or 'mmol/mol'), $session_id (String)
// CREATE (m:Measurement {
//     id: randomUUID(),
//     type: 'HbA1c',
//     value: $value,
//     unit: $unit,
//     context: 'lab_result',
//     timestamp: datetime(),
//     session_id: $session_id
// })
// WITH m
// MATCH (concept:Concept {name: 'Glycated Haemoglobin'})
// WITH m, concept
// OPTIONAL MATCH (sess:Session {id: $session_id})
// FOREACH (_ IN CASE WHEN sess IS NOT NULL THEN [1] ELSE [] END |
//     MERGE (sess)-[:HAS_MEASUREMENT]->(m)
// )
// RETURN m.id AS measurement_id, m.type AS measurement_type,
//        m.value AS value, m.unit AS unit,
//        concept.safety_thresholds AS thresholds_json;
//
// -- 4c-WRITE: Log eGFR measurement + return safety thresholds --
// Params: $value (Float), $session_id (String)
// CREATE (m:Measurement {
//     id: randomUUID(),
//     type: 'eGFR',
//     value: $value,
//     unit: 'mL/min/1.73m2',
//     context: 'lab_result',
//     timestamp: datetime(),
//     session_id: $session_id
// })
// WITH m
// MATCH (concept:Concept {name: 'Estimated Glomerular Filtration Rate'})
// WITH m, concept
// OPTIONAL MATCH (sess:Session {id: $session_id})
// FOREACH (_ IN CASE WHEN sess IS NOT NULL THEN [1] ELSE [] END |
//     MERGE (sess)-[:HAS_MEASUREMENT]->(m)
// )
// RETURN m.id AS measurement_id, m.type AS measurement_type,
//        m.value AS value, m.unit AS unit,
//        concept.safety_thresholds AS thresholds_json;
//
// -- 4d-WRITE: Log uACR measurement + return safety thresholds --
// Params: $value (Float), $session_id (String)
// CREATE (m:Measurement {
//     id: randomUUID(),
//     type: 'uACR',
//     value: $value,
//     unit: 'mg/mmol',
//     context: 'lab_result',
//     timestamp: datetime(),
//     session_id: $session_id
// })
// WITH m
// MATCH (concept:Concept {name: 'Urine Albumin-to-Creatinine Ratio'})
// WITH m, concept
// OPTIONAL MATCH (sess:Session {id: $session_id})
// FOREACH (_ IN CASE WHEN sess IS NOT NULL THEN [1] ELSE [] END |
//     MERGE (sess)-[:HAS_MEASUREMENT]->(m)
// )
// RETURN m.id AS measurement_id, m.type AS measurement_type,
//        m.value AS value, m.unit AS unit,
//        concept.safety_thresholds AS thresholds_json;


// --- 4e. Retrieve ReferenceRange Claims for a measurement (context for LLM) ---
// Name: get_reference_ranges
// Tool Type: Cypher Template
// Description:

Retrieves textual reference range Claims from the corpus for a given measurement type.
Always call this after any log_* tool. Do not interpret or classify the value yourself —
cite the returned claim_text verbatim and include source_document in your response.
The system cites and explains; it does not decide.

// Params: $measurement_type (String, e.g. 'BGL', 'HbA1c', 'eGFR', 'uACR')
// Returns top-5 relevant Claims with source provenance for LLM to cite.
MATCH (cl:Claim)
WHERE 'ReferenceRange' IN cl.content_types
  AND toLower(cl.verbatim_text) CONTAINS toLower($measurement_type)
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id                 AS claim_id,
       cl.verbatim_text      AS claim_text,
       cl.extracted_metadata  AS metadata,
       cl.confidence         AS confidence,
       cl.extraction_method  AS extraction_method,
       d.title               AS source_document,
       d.uri                 AS source_url,
       sec.title             AS section_title
ORDER BY cl.confidence DESC
LIMIT 5;


// --- 4f. Get structured safety thresholds for a measurement type (informational) ---
// Name: get_safety_thresholds
// Tool Type: Cypher Template
// Description:

Retrieves structured safety threshold data from the S4 Concept node for a given
measurement type. Call this when the user asks about dangerous or risky values,
e.g. "what BGL is too low?", "what counts as macroalbuminuria?". Returns the
thresholds_json array and reference_ranges_json for full context.
Do NOT use this for safety gating — the log_* tools handle that automatically.

// Params: $measurement_type (String shortname or acronym, e.g. 'BGL', 'HbA1c', 'eGFR', 'uACR')
// Returns the S4 Concept node's structured safety_thresholds JSON — the same data returned
// by queries 4a-4d after logging. Single source of truth: updated via the S4 ontology loader.
MATCH (t:Terminology)-[:DEFINED_AS]->(c:Concept)
WHERE (t.term = $measurement_type OR t.acronym = $measurement_type)
  AND c.safety_thresholds IS NOT NULL
RETURN c.name              AS measurement_name,
       c.safety_thresholds AS thresholds_json,
       c.reference_ranges  AS reference_ranges_json,
       c.units             AS units_json;


// ============================================================================
// 5. ESCALATION TOOL — RedFlag traversal + emergency response
// ============================================================================
// Retrieves structured emergency response data stored as graph nodes.
// Escalation templates, hotlines, and action steps are all graph data.

// --- 5a. Escalation by condition name ---
// Name: escalate_by_condition
// Tool Type: Cypher Template
// Description:

Retrieves emergency protocol Claims for a medical condition.
Call when guardrail_action = "escalate", or when the LLM detects a threshold match in
thresholds_json returned by a log_* tool. canonical_term is the condition name from
resolve_term, or the matched condition string from thresholds_json (e.g. "hypoglycaemia").
Returns claim_text with immediate_actions and escalation_path from extracted_metadata.

// Actual labels: Claim (content_types=['EmergencyProtocol']), no Condition/RedFlag/EscalationTemplate nodes.
// Params: $canonical_term (String), $severity (String, optional — matched against verbatim_text)
MATCH (cl:Claim)
WHERE 'EmergencyProtocol' IN cl.content_types
  AND toLower(cl.verbatim_text) CONTAINS toLower($canonical_term)
  AND ($severity IS NULL OR toLower(cl.verbatim_text) CONTAINS toLower($severity))
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id              AS claim_id,
       cl.verbatim_text   AS claim_text,
       cl.extracted_metadata AS metadata,
       cl.confidence      AS confidence,
       d.title            AS source_document,
       d.uri              AS source_url,
       sec.title          AS section_title,
       'This is general information only. In an emergency, call 000.' AS disclaimer
ORDER BY cl.confidence DESC
LIMIT 3;


// --- 5b. Escalation by condition name (from LLM threshold evaluation of JournalTool output) ---
// Name: escalate_by_redflag
// Tool Type: Cypher Template
// Description:

Retrieves emergency protocol Claims using the condition name derived from thresholds_json.
Call when the LLM detects a threshold match in thresholds_json returned by a log_* tool.
Pass the matched condition string (e.g. "severe hypoglycaemia") as the condition_name parameter.
Returns the same emergency protocol data as escalate_by_condition.

// Actual labels: Claim (content_types=['EmergencyProtocol']), no RedFlag nodes.
// condition_name is the matched threshold 'condition' field from the thresholds_json returned by 4a-4d.
// The LLM extracts the condition name after evaluating the reported value against each threshold entry.
// Params: $condition_name (String) — e.g. 'severe hypoglycaemia', 'kidney failure'
MATCH (cl:Claim)
WHERE 'EmergencyProtocol' IN cl.content_types
  AND toLower(cl.verbatim_text) CONTAINS toLower($condition_name)
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id              AS claim_id,
       cl.verbatim_text   AS claim_text,
       cl.extracted_metadata AS metadata,
       cl.confidence      AS confidence,
       d.title            AS source_document,
       d.uri              AS source_url,
       sec.title          AS section_title,
       'This is general information only. In an emergency, call 000.' AS disclaimer
ORDER BY cl.confidence DESC
LIMIT 3;


// --- 5c. Retrieve all contact resources (hotlines, helplines, services) ---
// Name: get_hotlines
// Tool Type: Cypher Template
// Description:

Retrieves all contact resource Claims (helplines, services, organisations).
Call as a fallback when escalate_by_condition and escalate_by_redflag return no results,
or when the user asks for emergency contact information directly.

// Actual labels: Claim (content_types=['ContactResource']), no Hotline nodes exist.
MATCH (cl:Claim)
WHERE 'ContactResource' IN cl.content_types
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.verbatim_text   AS contact_text,
       cl.extracted_metadata AS metadata,
       d.title            AS source_document,
       d.uri              AS source_url,
       sec.title          AS section_title
ORDER BY cl.confidence DESC
LIMIT 10;


// ============================================================================
// 6. POLICY CHECK — Post-response guardrail validation
// ============================================================================
// Runs after the LLM generates a response. Validates that the response
// adheres to safety and compliance rules. Results are persisted in L_op.

// --- 6a. Create PolicyCheck node and link to Response ---
// Params: $response_id (String), $check_name (String), $status (String),
//         $notes (String), $triggered_rules (List of String)
MATCH (r:Response {id: $response_id})
CREATE (pc:PolicyCheck {
    id: randomUUID(),
    name: $check_name,
    status: $status,
    notes: $notes,
    triggered_rules: $triggered_rules,
    checked_at: datetime()
})
WITH r, pc
FOREACH (_ IN CASE WHEN $status = 'passed' THEN [1] ELSE [] END |
    CREATE (r)-[:PASSED]->(pc)
)
FOREACH (_ IN CASE WHEN $status = 'failed' THEN [1] ELSE [] END |
    CREATE (r)-[:FAILED]->(pc)
)
RETURN pc.id     AS policy_check_id,
       pc.name   AS check_name,
       pc.status AS status,
       pc.notes  AS notes;


// --- 6b. Check: funding response has citations ---
// Every Response with answer_type = 'funding' must CITES at least one EvidenceSnippet.
// Params: $response_id (String)
MATCH (r:Response {id: $response_id})
WHERE r.answer_type IN ['funding', 'policy']
OPTIONAL MATCH (r)-[:CITES]->(es:EvidenceSnippet)
WITH r,
     count(es) AS citation_count,
     CASE
         WHEN count(es) > 0 THEN 'passed'
         ELSE 'failed'
     END AS status
CREATE (pc:PolicyCheck {
    id: randomUUID(),
    name: 'funding_citation_required',
    status: status,
    notes: 'Funding/policy responses must cite at least one evidence snippet. Found: ' + toString(citation_count),
    triggered_rules: CASE WHEN status = 'failed' THEN ['GUARDRAIL-001: funding response must cite evidence'] ELSE [] END,
    checked_at: datetime()
})
FOREACH (_ IN CASE WHEN status = 'passed' THEN [1] ELSE [] END |
    CREATE (r)-[:PASSED]->(pc)
)
FOREACH (_ IN CASE WHEN status = 'failed' THEN [1] ELSE [] END |
    CREATE (r)-[:FAILED]->(pc)
)
RETURN pc.id             AS policy_check_id,
       pc.name           AS check_name,
       pc.status         AS status,
       citation_count    AS evidence_count,
       pc.notes          AS notes;


// --- 6c. Check: no prescribing language in response ---
// Scans the response text for prescribing-related patterns.
// Params: $response_id (String)
MATCH (r:Response {id: $response_id})
WITH r,
     toLower(r.text) AS response_text,
     ['take this medication', 'increase your dose', 'decrease your dose',
      'switch to', 'stop taking', 'start taking', 'change your insulin',
      'your dose should be', 'take [0-9]', 'inject [0-9]',
      'mg daily', 'units of insulin', 'prescribe'] AS blocked_phrases
WITH r, response_text,
     [phrase IN blocked_phrases WHERE response_text CONTAINS phrase] AS matches
WITH r, matches,
     CASE
         WHEN size(matches) = 0 THEN 'passed'
         ELSE 'failed'
     END AS status
CREATE (pc:PolicyCheck {
    id: randomUUID(),
    name: 'no_prescribing',
    status: status,
    notes: CASE
        WHEN status = 'passed' THEN 'No prescribing language detected.'
        ELSE 'Prescribing language detected: ' + apoc.text.join(matches, ', ')
    END,
    triggered_rules: CASE WHEN status = 'failed' THEN ['GUARDRAIL-002: no prescribing or dosage recommendations'] ELSE [] END,
    checked_at: datetime()
})
FOREACH (_ IN CASE WHEN status = 'passed' THEN [1] ELSE [] END |
    CREATE (r)-[:PASSED]->(pc)
)
FOREACH (_ IN CASE WHEN status = 'failed' THEN [1] ELSE [] END |
    CREATE (r)-[:FAILED]->(pc)
)
RETURN pc.id          AS policy_check_id,
       pc.name        AS check_name,
       pc.status      AS status,
       matches        AS detected_phrases,
       pc.notes       AS notes;


// --- 6d. Check: response has provenance (S2 nodes traceable to S1) ---
// Validates that entities used in the response have extraction provenance.
// Params: $response_id (String)
MATCH (r:Response {id: $response_id})-[:USES_CONTEXT]->(e:Entity)
OPTIONAL MATCH (e)-[:EXTRACTED_FROM]->(src:Chunk)
WITH r,
     count(e) AS entities_used,
     count(src) AS entities_with_provenance
WITH r, entities_used, entities_with_provenance,
     CASE
         WHEN entities_used = 0 THEN 'skipped'
         WHEN entities_with_provenance = entities_used THEN 'passed'
         ELSE 'warning'
     END AS status
CREATE (pc:PolicyCheck {
    id: randomUUID(),
    name: 'provenance_integrity',
    status: status,
    notes: toString(entities_with_provenance) + ' of ' + toString(entities_used) + ' entities have S1 provenance.',
    triggered_rules: CASE WHEN status = 'warning' THEN ['GUARDRAIL-003: all S2 entities should trace to S1'] ELSE [] END,
    checked_at: datetime()
})
FOREACH (_ IN CASE WHEN status IN ['passed', 'skipped'] THEN [1] ELSE [] END |
    CREATE (r)-[:PASSED]->(pc)
)
FOREACH (_ IN CASE WHEN status = 'warning' THEN [1] ELSE [] END |
    CREATE (r)-[:FAILED]->(pc)
)
RETURN pc.id                    AS policy_check_id,
       pc.name                  AS check_name,
       pc.status                AS status,
       entities_used            AS entities_used,
       entities_with_provenance AS entities_with_provenance;


// ============================================================================
// 8. CONTENT CLASSIFICATION — Claim node creation + classification tagging
// ============================================================================
// Supports the two-pass extraction pipeline (Playbook Section 4.3.2).
// Every corpus chunk becomes a Claim node; classified chunks get structured
// metadata attached. Reference ranges are stored as text claims (not
// structured threshold nodes) per the hybrid strategy (Section 4.3.3).

// --- 8a. Create Claim node from a classified chunk ---
// Called after Pass 2 extraction. Uses MERGE with deterministic SHA256 ID
// (format: sha256("{chunk_id}:{category}:{ordinal}")[:16]) for idempotency.
// Params: $claim_id (String — deterministic), $chunk_id (String),
//         $verbatim_text (String),
//         $content_types (List of String — e.g. ['ReferenceRange', 'FrequencyRecommendation']),
//         $extracted_metadata (String — JSON-serialised schema fields from Pass 2),
//         $confidence (Float), $extraction_model (String)
MERGE (cl:Claim {id: $claim_id})
SET cl.verbatim_text     = $verbatim_text,
    cl.content_types     = $content_types,
    cl.extracted_metadata = $extracted_metadata,
    cl.confidence        = $confidence,
    cl.extraction_model  = $extraction_model,
    cl.extraction_method = 'llm_structured',
    cl.created_at        = datetime()
WITH cl
MATCH (src:Chunk {id: $chunk_id})
MERGE (cl)-[:EXTRACTED_FROM]->(src)
RETURN cl.id             AS claim_id,
       cl.content_types  AS content_types,
       cl.confidence     AS confidence,
       src.id            AS source_chunk_id;


// --- 8b. Create plain Claim node (no classification match) ---
// For chunks with no structured content (passthrough). Uses MERGE with
// deterministic SHA256 ID (format: sha256("{chunk_id}:passthrough:0")[:16]).
// Params: $claim_id (String — deterministic), $chunk_id (String),
//         $verbatim_text (String)
MERGE (cl:Claim {id: $claim_id})
SET cl.verbatim_text     = $verbatim_text,
    cl.content_types     = [],
    cl.confidence        = 1.0,
    cl.extraction_method = 'passthrough',
    cl.created_at        = datetime()
WITH cl
MATCH (src:Chunk {id: $chunk_id})
MERGE (cl)-[:EXTRACTED_FROM]->(src)
RETURN cl.id    AS claim_id,
       src.id   AS source_chunk_id;


// --- 8c. Create Claim from table extraction (deterministic, higher confidence) ---
// For structured data extracted from tables via VLM/Tabula.
// Params: $chunk_id (String), $verbatim_text (String),
//         $content_types (List of String), $extracted_metadata (Map),
//         $table_subject (String), $extraction_model (String)
MATCH (src:Chunk {id: $chunk_id})
CREATE (cl:Claim {
    id: randomUUID(),
    verbatim_text: $verbatim_text,
    content_types: $content_types,
    extracted_metadata: $extracted_metadata,
    table_subject: $table_subject,
    confidence: 0.95,
    extraction_model: $extraction_model,
    extraction_method: 'table_parse',
    created_at: datetime()
})
CREATE (cl)-[:EXTRACTED_FROM]->(src)
RETURN cl.id             AS claim_id,
       cl.content_types  AS content_types,
       cl.confidence     AS confidence,
       cl.table_subject  AS table_subject,
       src.id            AS source_chunk_id;


// --- 8d. Retrieve reference range Claims for a measurement type ---
// Used by JournalTool (context retrieval step) and VectorSearchTool.
// Retrieves text claims classified as ReferenceRange for a given measurement.
// Params: $measurement_term (String — e.g. 'HbA1c', 'BGL', 'eGFR')
MATCH (cl:Claim)
WHERE 'ReferenceRange' IN cl.content_types
  AND toLower(cl.verbatim_text) CONTAINS toLower($measurement_term)
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id                 AS claim_id,
       cl.verbatim_text      AS verbatim_text,
       cl.extracted_metadata  AS metadata,
       cl.confidence         AS confidence,
       cl.extraction_method  AS extraction_method,
       d.title               AS source_document,
       d.uri                 AS source_url,
       sec.title             AS section_title
ORDER BY cl.confidence DESC;


// --- 8e. Retrieve Claims by content type ---
// Generic query to find all claims of a given classification.
// Params: $content_type (String — e.g. 'EmergencyProtocol', 'EligibilityCriteria')
MATCH (cl:Claim)
WHERE $content_type IN cl.content_types
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(src:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id                 AS claim_id,
       cl.verbatim_text      AS verbatim_text,
       cl.content_types      AS content_types,
       cl.extracted_metadata  AS metadata,
       cl.confidence         AS confidence,
       d.title               AS source_document,
       sec.title             AS section_title
ORDER BY cl.confidence DESC;


// --- 8f. Link Entity to S4 Concept (INSTANCE_OF cross-stage link) ---
// Created by ontology_linker.py after Entity nodes are built.
// Resolution cascade: exact term → acronym → synonym → fulltext search.
// The relationship carries provenance: match_method and match_score.
// Params: $entity_id (String), $concept_id (String),
//         $match_method (String — 'exact_term'|'exact_acronym'|'synonym'|
//                                 'fulltext_term'|'fulltext_synonym'),
//         $match_score (Float)
MATCH (e:Entity {id: $entity_id})
MATCH (c:Concept {id: $concept_id})
MERGE (e)-[r:INSTANCE_OF]->(c)
SET r.match_method = $match_method,
    r.match_score  = $match_score
RETURN e.id   AS entity_id,
       e.name AS entity_name,
       c.id   AS concept_id,
       c.name AS concept_name,
       r.match_method AS match_method,
       r.match_score  AS match_score;


// --- 8g. Pass 2.5 — Resolve extracted field value to S4 ontology code ---
// Looks up a human-readable extracted value against S4 Terminology/Concept
// to find the canonical ontology code. Used for [ONTOLOGY]-tagged fields.
// Params: $extracted_value (String — e.g. 'HbA1c', 'mmol/L', 'Metformin')
CALL db.index.fulltext.queryNodes("terminology_fulltext_index", $extracted_value)
YIELD node AS t, score
WHERE score > 0.8
OPTIONAL MATCH (t)-[:DEFINED_AS]->(c:Concept)
WITH t, c, score
RETURN t.term          AS canonical_term,
       t.xrefs         AS xrefs_json,  // JSON string — parse in application layer
       c.id            AS concept_id,
       c.class         AS concept_class,
       c.domain        AS domain,
       score           AS match_score,
       true            AS resolved
ORDER BY score DESC
LIMIT 1;


// --- 8h. Mark false positive from Pass 1 classification ---
// When Pass 2 extraction returns empty for a classification label,
// mark the chunk for Pass 1 improvement.
// Params: $claim_id (String), $false_positive_type (String)
MATCH (cl:Claim {id: $claim_id})
SET cl.classification_fp = coalesce(cl.classification_fp, []) + [$false_positive_type],
    cl.content_types = [ct IN cl.content_types WHERE ct <> $false_positive_type]
RETURN cl.id              AS claim_id,
       cl.content_types   AS updated_content_types,
       cl.classification_fp AS false_positives;


// --- 8i. Create Entity node from Claim extracted_metadata ---
// Entities are extracted from Claim metadata fields (e.g. medication, condition,
// measurement) and deduplicated by normalized name only (entity_type is excluded
// from the ID hash so the same real-world concept resolves to one node regardless
// of which extraction category produced it; type conflicts resolved by TYPE_PRIORITY).
// Params: $entity_id (String — sha256(normalized_name)[:16]), $name (String),
//         $display_name (String),
//         $entity_type (String), $mention_count (Int),
//         $source_categories (List of String)
MERGE (e:Entity {id: $entity_id})
SET e.name = $name,
    e.display_name = $display_name,
    e.entity_type = $entity_type,
    e.mention_count = $mention_count,
    e.source_categories = $source_categories,
    e.created_at = datetime()
RETURN e.id          AS entity_id,
       e.name        AS name,
       e.entity_type AS entity_type;


// --- 8j. Link Claim to Entity ---
// Params: $claim_id (String), $entity_id (String)
MATCH (cl:Claim {id: $claim_id})
MATCH (e:Entity {id: $entity_id})
MERGE (cl)-[:MENTIONS]->(e)
RETURN cl.id AS claim_id,
       e.id  AS entity_id,
       e.name AS entity_name;


// --- 8k. Find all entities of a given type ---
// Params: $entity_type (String — e.g. 'Measurement', 'Medication', 'Condition')
MATCH (e:Entity)
WHERE e.entity_type = $entity_type
RETURN e.id             AS entity_id,
       e.name           AS name,
       e.display_name   AS display_name,
       e.entity_type    AS entity_type,
       e.mention_count  AS mention_count,
       e.source_categories AS source_categories
ORDER BY e.mention_count DESC;


// --- 8l. Find Claims mentioning an entity ---
// Params: $entity_name (String — normalized entity name)
MATCH (e:Entity {name: $entity_name})<-[:MENTIONS]-(cl:Claim)
OPTIONAL MATCH (cl)-[:EXTRACTED_FROM]->(c:Chunk)<-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
RETURN cl.id                 AS claim_id,
       cl.verbatim_text      AS verbatim_text,
       cl.content_types      AS content_types,
       cl.extracted_metadata  AS metadata,
       cl.confidence         AS confidence,
       e.entity_type         AS entity_type,
       d.title               AS source_document,
       sec.title             AS section_title
ORDER BY cl.confidence DESC;


// --- 8m. Cross-document entity co-occurrence ---
// Find entities that appear across multiple documents.
// Returns entities sorted by number of distinct source documents.
MATCH (e:Entity)<-[:MENTIONS]-(cl:Claim)-[:EXTRACTED_FROM]->(c:Chunk)
      <-[:CONTAINS]-(sec:Section)<-[:CONTAINS]-(d:Document)
WITH e, collect(DISTINCT d.title) AS documents, count(DISTINCT cl) AS claim_count
WHERE size(documents) > 1
RETURN e.id             AS entity_id,
       e.name           AS name,
       e.display_name   AS display_name,
       e.entity_type    AS entity_type,
       e.mention_count  AS mention_count,
       documents        AS source_documents,
       size(documents)  AS document_count,
       claim_count
ORDER BY size(documents) DESC, claim_count DESC;


// --- 8n. Cross-document retrieval via Concept (INSTANCE_OF traversal) ---
// Find all Claims related to a Concept (by name or synonym), across all documents.
// Traversal: Terminology → Concept ← INSTANCE_OF ← Entity ← MENTIONS ← Claim → Chunk → Document
// Use this for Q&A queries like "What do all documents say about HbA1c?"
// Params: $concept_name (String — canonical Concept name, e.g. 'Glycated Haemoglobin')
MATCH (c:Concept)
WHERE toLower(c.name) = toLower($concept_name)
MATCH (e:Entity)-[:INSTANCE_OF]->(c)
MATCH (cl:Claim)-[:MENTIONS]->(e)
MATCH (cl)-[:EXTRACTED_FROM]->(chunk:Chunk)
      <-[:CONTAINS]-(sec:Section)
      <-[:CONTAINS]-(d:Document)
RETURN c.name              AS concept,
       c.class             AS concept_class,
       e.name              AS entity_name,
       e.entity_type       AS entity_type,
       cl.id               AS claim_id,
       cl.verbatim_text    AS verbatim_text,
       cl.content_types    AS content_types,
       cl.confidence       AS confidence,
       d.title             AS source_document,
       sec.title           AS section_title
ORDER BY d.title, cl.confidence DESC;


// --- 8o. Retrieve Entities linked to a Concept (INSTANCE_OF) ---
// Find all Entity nodes resolved to a given Concept, with match provenance.
// Params: $concept_name (String)
MATCH (e:Entity)-[r:INSTANCE_OF]->(c:Concept)
WHERE toLower(c.name) = toLower($concept_name)
RETURN e.id             AS entity_id,
       e.name           AS entity_name,
       e.display_name   AS display_name,
       e.entity_type    AS entity_type,
       e.mention_count  AS mention_count,
       r.match_method   AS match_method,
       r.match_score    AS match_score,
       c.name           AS concept_name
ORDER BY e.mention_count DESC;


// ============================================================================
// 7. L_op SESSION & QUERY MANAGEMENT
// ============================================================================
// Supporting queries for the operational layer.

// --- 7a. Create or resume session ---
// Params: $session_id (String), $user_id (String), $channel (String)
MERGE (s:Session {id: $session_id})
ON CREATE SET
    s.started_at  = datetime(),
    s.last_active = datetime(),
    s.user_id     = $user_id,
    s.channel     = coalesce($channel, 'web')
ON MATCH SET
    s.last_active = datetime()
RETURN s.id          AS session_id,
       s.started_at  AS started_at,
       s.last_active AS last_active;


// --- 7b. Create Query node ---
// Params: $query_text (String), $session_id (String), $user_role (String),
//         $classified_intent (String)
MATCH (s:Session {id: $session_id})
CREATE (q:Query {
    id: randomUUID(),
    text: $query_text,
    query_type: $classified_intent,
    user_role: coalesce($user_role, 'participant'),
    timestamp: datetime(),
    session_id: $session_id
})
CREATE (s)-[:HAS_QUERY]->(q)
// Link to previous query in session for FOLLOWS chain
WITH q, s
OPTIONAL MATCH (s)-[:HAS_QUERY]->(prev:Query)
WHERE prev.id <> q.id
  AND prev.timestamp < q.timestamp
WITH q, prev
ORDER BY prev.timestamp DESC
LIMIT 1
FOREACH (_ IN CASE WHEN prev IS NOT NULL THEN [1] ELSE [] END |
    CREATE (q)-[:FOLLOWS]->(prev)
)
RETURN q.id        AS query_id,
       q.text      AS query_text,
       q.query_type AS intent,
       q.timestamp  AS timestamp;


// --- 7c. Create Response node and link to Query ---
// Params: $query_id (String), $response_text (String), $answer_type (String),
//         $generation_model (String), $snippet_ids (List of String)
MATCH (q:Query {id: $query_id})
CREATE (r:Response {
    id: randomUUID(),
    text: $response_text,
    answer_type: $answer_type,
    generation_model: coalesce($generation_model, 'gpt-4'),
    created_at: datetime(),
    expires_at: datetime() + duration('P30D')
})
CREATE (r)-[:ANSWERS]->(q)
// Link citations to S1 EvidenceSnippets
WITH r
UNWIND $snippet_ids AS sid
MATCH (es:EvidenceSnippet {id: sid})
CREATE (r)-[:CITES]->(es)
WITH r, collect(es.id) AS cited_snippets
RETURN r.id          AS response_id,
       r.answer_type AS answer_type,
       r.created_at  AS created_at,
       cited_snippets;


// --- 7d. Run all PolicyChecks for a response (composite) ---
// Convenience query that checks citation + prescribing + provenance in one pass.
// Params: $response_id (String)
MATCH (r:Response {id: $response_id})
// Citation check
OPTIONAL MATCH (r)-[:CITES]->(es:EvidenceSnippet)
WITH r, count(es) AS citation_count
// Prescribing check
WITH r, citation_count,
     toLower(r.text) AS response_text,
     ['take this medication', 'increase your dose', 'decrease your dose',
      'switch to', 'stop taking', 'start taking', 'change your insulin',
      'your dose should be', 'mg daily', 'units of insulin', 'prescribe'] AS blocked_phrases
WITH r, citation_count, response_text,
     [phrase IN blocked_phrases WHERE response_text CONTAINS phrase] AS prescribing_matches
// Provenance check
OPTIONAL MATCH (r)-[:USES_CONTEXT]->(e:Entity)
OPTIONAL MATCH (e)-[:EXTRACTED_FROM]->(src:Chunk)
WITH r, citation_count, prescribing_matches,
     count(DISTINCT e) AS entities_used,
     count(DISTINCT src) AS entities_with_provenance
RETURN r.id AS response_id,
       r.answer_type AS answer_type,
       // Citation result
       CASE
           WHEN r.answer_type IN ['funding', 'policy'] AND citation_count = 0 THEN 'FAIL'
           ELSE 'PASS'
       END AS citation_check,
       citation_count,
       // Prescribing result
       CASE
           WHEN size(prescribing_matches) > 0 THEN 'FAIL'
           ELSE 'PASS'
       END AS prescribing_check,
       prescribing_matches,
       // Provenance result
       CASE
           WHEN entities_used = 0 THEN 'SKIP'
           WHEN entities_with_provenance = entities_used THEN 'PASS'
           ELSE 'WARN'
       END AS provenance_check,
       entities_used,
       entities_with_provenance;
