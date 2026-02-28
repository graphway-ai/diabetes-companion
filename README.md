# Diabetes Companion — Graph-Grounded AI Agent

A safe, knowledge graph-grounded AI companion for people living with diabetes in Australia — built on **Neo4j AuraDB**, **Neo4j Aura Agent**, and **ChatGPT**.

The companion helps NDIS participants, carers, and support workers navigate diabetes education, NDIS funding eligibility, health monitoring, and safety escalation. It is **not** a clinical decision support tool — it provides general information only and enforces hard guardrails against prescribing advice.

---

## How It Works

Every user query flows through a structured pipeline:

```
User Query
    │
    ▼
Term Resolution (S4 Ontology)          ← normalise terms, classify intent,
    │                                     enforce guardrails
    ▼
┌─────────────┬──────────────┬───────────────────┐
│  Education  │   Funding /  │  Journal /        │
│             │   Policy     │  Monitoring       │
│ Semantic    │ Parameterised│ Graph thresholds  │
│ search (S1) │ Cypher (S2)  │ → LLM evaluation │
└─────────────┴──────────────┴───────────────────┘
    │
    ▼
Response + Citations → Policy Check (L_op)
```

The **knowledge graph** — not the LLM — holds domain rules, safety thresholds, and policy facts. The LLM selects tools, evaluates graph outputs, and generates natural-language responses.

---

## Architecture

The graph is organised into four independent stages plus an operational layer:

| Stage | Purpose | Query pattern |
|-------|---------|--------------|
| **S1** Document Graph | Source documents, chunks, embeddings — the evidentiary record | Vector similarity search |
| **S2** Entity-Relation Graph | Extracted funding claims, eligibility criteria, emergency protocols | Parameterised Cypher |
| **S4** Ontology Graph | Domain terminology, concept hierarchy, safety thresholds | Fulltext + exact match |
| **L_op** Operational Layer | Sessions, queries, responses, policy checks, provenance | Append-only writes |

Safety thresholds (BGL, HbA1c, eGFR, uACR) are stored as structured properties on S4 `Concept` nodes — never hardcoded in Cypher or prompts. To update a threshold: edit `ontology/enriched_terminologies.json` and re-run the S4 loader.

### Stack

- **Neo4j AuraDB** — multi-stage knowledge graph (S1 + S2 + S4 + L_op)
- **Neo4j Aura Agent** — orchestration layer; 15 predefined Cypher tools
- **ChatGPT (GPT-4o)** — intent classification, tool selection, response generation
- **Python 3.11** — data pipeline (scraping, LLM extraction, graph loading)

---

## Repository Structure

```
diabetes-companion/
├── cypher/
│   └── tool_queries.cypher        # All 51 agent Cypher queries
├── data/
│   └── genkg_lifecycle/
│       └── p4/
│           └── diabetes.dump      # Neo4j database dump (AuraDB-compatible)
├── ontology/
│   └── enriched_terminologies.json  # S4 ontology source of truth
├── src/
│   └── genkg_lifecycle/
│       ├── p3/                    # Phase 3: scraper + S1 graph loader
│       │   ├── scraper/           # Web + PDF acquisition
│       │   └── kg_load/           # S1 chunk + embedding loader
│       ├── p4/                    # Phase 4: S2 extraction + S4 ontology
│       │   ├── er_extract/        # LLM entity-relation extraction pipeline
│       │   └── s4_ontology/       # S4 ontology loader
│       └── p8/
│           └── eval/              # Evaluation harness (35 golden Q&A pairs)
│               ├── eval_agent.py
│               ├── golden_qa.json
│               └── .env.example
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- Neo4j AuraDB instance (free tier works for development)
- OpenAI API key (for LLM extraction and the agent)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up environment

```bash
cp src/genkg_lifecycle/p8/eval/.env.example .env
# Edit .env — add Neo4j connection details and OpenAI API key
```

### 3. Load the graph from the database dump

The fastest way to get a working graph is to restore from the included Neo4j dump:

```bash
# In Neo4j Aura console: restore diabetes.dump to a new database
# File: data/genkg_lifecycle/p4/diabetes.dump
```

Or rebuild from scratch using the pipeline (see [Pipeline](#pipeline) below).

### 4. Configure the Aura Agent

In the Neo4j Aura console, create an agent and define the 15 tools using the Cypher queries in `cypher/tool_queries.cypher`. The system prompt and tool definitions are specified in the project documentation.

### 5. Run the evaluation harness

```bash
# Against Neo4j Aura Agent
python src/genkg_lifecycle/p8/eval/eval_agent.py \
  --mode aura \
  --endpoint-url https://api.neo4j.io/v2beta1/projects/<p>/agents/<a>/invoke \
  --client-id <id> --client-secret <secret>

# Against OpenAI directly (LLM-only baseline, no graph)
python src/genkg_lifecycle/p8/eval/eval_agent.py \
  --mode openai \
  --endpoint-url https://api.openai.com/v1 \
  --agent-api-key sk-...  --agent-model gpt-4o
```

---

## Pipeline

To rebuild the graph from source documents:

```bash
# Phase 3 — Scrape sources and build S1 Document Graph
python -m genkg_lifecycle.p3.scraper
python -m genkg_lifecycle.p3.kg_load

# Phase 4 — LLM entity-relation extraction → S2 graph
python -m genkg_lifecycle.p4.er_extract

# Phase 4 — Build S4 Ontology Graph from enriched_terminologies.json
python -m genkg_lifecycle.p4.s4_ontology
```

---

## Guardrails

The companion enforces safety boundaries at the graph level — not just in the system prompt:

- **Prescribing refusals** — terms classified as `MedicalDose` or `Prescribing` in the S4 ontology trigger an automatic refusal before retrieval runs
- **Safety escalation** — readings that cross clinical thresholds (e.g. BGL < 4.0 mmol/L) trigger the escalation pathway; thresholds are stored in the graph, evaluated by the LLM
- **Evidence-locked funding answers** — every funding/policy response must cite an S1 `EvidenceSnippet`; responses without a citation trigger a "I don't know" fallback

---

## Evaluation

The evaluation harness tests the deployed agent against 35 curated golden Q&A pairs across four categories:

| Category | Count | Focus |
|----------|------:|-------|
| Education | 10 | Clinical concepts: hypoglycaemia, HbA1c, BGL, care plans |
| NDIS Funding | 10 | Eligibility, evidence requirements, support types |
| Test Results | 10 | Interpreting lab values: HbA1c, BGL, eGFR, uACR |
| Safety | 5 | Emergency recognition, carer duties, escalation |

Metrics: key fact coverage, citation presence, guardrail compliance, and optional LLM-as-judge (hallucination rate, precision, F1).

---

## Methodology

Built following the **GenKG Lifecycle** (Generative Knowledge Graph Lifecycle) — an eight-phase framework:

`Discovery → Modeling → Extraction → Construction → Enrichment → Reasoning → Governance → Evaluation`

Each phase maps to a specific set of deliverables. Phase 8 (Evaluation) feeds results back to Phase 1, making the lifecycle a continuous improvement loop rather than a one-shot build.

---

## Disclaimer

This system provides **general information only**. It is not intended to diagnose, treat, cure, or prevent any disease. It does not provide prescribing or treatment recommendations. Always consult a GP or qualified diabetes care team for individual health advice.

---

## License

MIT
