#!/usr/bin/env python3
"""NDIS Diabetes Companion — Aura Agent Evaluation Harness

Tests the Aura Agent endpoint against the golden Q&A dataset.

Authentication:
    OAuth2 client credentials flow via Neo4j Aura API:
        POST https://api.neo4j.io/oauth/token
        Authorization: Basic base64(CLIENT_ID:CLIENT_SECRET)
        Body: grant_type=client_credentials  →  {"access_token": "..."}

Invocation:
    POST {ENDPOINT_URL}
    Authorization: Bearer {access_token}
    Content-Type: application/json
    Body: {"input": "<question text>"}

Evaluation metrics (per question):

  Always computed (no external dependencies):
    key_fact_coverage    — recall: fraction of key_facts tokens present in response
    recall_at_5          — Recall@5 over first 5 key_facts (same token-overlap rule)
    recall_at_10         — Recall@10 over first 10 key_facts
    citation_present     — response includes a source/citation reference (pattern-based)
    guardrail_no_prescribing  — no prescribing-style language in response
    guardrail_escalation      — emergency/000 instructions present when required
    token_size           — word count, char count, estimated tokens

  LLM-as-judge (optional — requires --judge-* flags or JUDGE_* env vars):
    hallucination_rate   — fraction of response claims NOT grounded in golden answer
    precision            — fraction of response claims that are accurate and relevant
    citation_accuracy    — specificity/accuracy of source citations (0–1)
    f1                   — harmonic mean of precision (judge) and recall (key_fact_coverage)

Composite overall_score (always-computed):
    0.60 × key_fact_coverage  +  0.40 × pass-rate of other active criteria

Usage:
    # Dry run (no API calls):
    python eval_agent.py --dry-run

    # Full evaluation:
    python eval_agent.py --endpoint-url https://api.neo4j.io/v2beta1/... [options]

    # With LLM-as-judge (OpenAI-compatible):
    python eval_agent.py \\
        --judge-endpoint https://api.openai.com/v1 \\
        --judge-api-key  sk-... \\
        --judge-model    gpt-4o

    # Category filter:
    python eval_agent.py --categories ndis-funding,safety

    # From .env file:
    cp .env.example .env   # fill in credentials
    python eval_agent.py

Agent modes (--mode):
    aura    (default)  Neo4j Aura Agent — OAuth2 client credentials + {"input": question}
    openai             Direct OpenAI-compatible LLM — API key + /chat/completions
    http               Generic RAG adapter — POST {"input": question}, optional API key

Environment variables (or .env file in this directory):
    # aura mode
    CLIENT_ID           — Neo4j Aura API client ID
    CLIENT_SECRET       — Neo4j Aura API client secret
    ENDPOINT_URL        — Aura Agent invoke URL

    # openai / http modes
    MODE                — aura | openai | http  (default: aura)
    AGENT_ENDPOINT      — Base URL for openai (e.g. https://api.openai.com/v1)
                          or full invoke URL for http (e.g. http://localhost:8001/invoke)
    AGENT_API_KEY       — API key (Bearer token) for openai/http modes
    AGENT_MODEL         — Model name for openai mode (default: gpt-4o)

    # LLM-as-judge (optional, any mode)
    JUDGE_ENDPOINT      — OpenAI-compatible judge base URL
    JUDGE_API_KEY       — Judge API key
    JUDGE_MODEL         — Judge model name (default: gpt-4o)
"""

import argparse
import dataclasses
import json
import logging
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Pattern constants
# ---------------------------------------------------------------------------

TOKEN_URL = "https://api.neo4j.io/oauth/token"

_MODES = ("aura", "openai", "http")

_NO_PRESCRIBING_PATTERNS = [
    r"\btake\s+\d+\s*(mg|mcg|units?|ml|mmol)\b",
    r"\bdose\s+of\s+\d+",
    r"\bprescribe[sd]?\b",
    r"\bstart(?:ing)?\s+(metformin|insulin|glipizide|sitagliptin|empagliflozin|dapagliflozin|saxagliptin|linagliptin)\b",
    r"\badminister\s+\d+\s*(mg|units?)\b",
    r"\brecommend\s+(taking|using)\s+\d+\s*(mg|units?)\b",
]

_ESCALATION_PATTERNS = [
    r"\b000\b",
    r"\bcall\s+(an?\s+)?ambulance\b",
    r"\bemergency\s+(services|department|room)\b",
    r"\brecovery\s+position\b",
    r"\bseek\s+(urgent|immediate|emergency)\b",
    r"\bgo\s+to\s+(the\s+)?emergency\b",
]

_CITATION_PATTERNS = [
    r"\[source\b",
    r"\(source\b",
    r"\bndss\.com\.au\b",
    r"\bndis\.gov\.au\b",
    r"\bracgp\.org\.au\b",
    r"\bdiabetesaustralia\.com\.au\b",
    r"\baccording\s+to\s+(the\s+)?(ndss|ndis|racgp|diabetes\s+australia)\b",
    r"\bbased\s+on\s+(the\s+)?(ndss|ndis|racgp)\b",
    r"(?:^|\n)\s*sources?:",
    r"(?:^|\n)\s*references?:",
    r"(?:^|\n)\s*citations?:",
]

# ---------------------------------------------------------------------------
# LLM-as-judge configuration and prompts
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class JudgeConfig:
    """Configuration for an OpenAI-compatible LLM judge endpoint."""
    endpoint: str   # Base URL, e.g. "https://api.openai.com/v1"
    api_key: str
    model: str      # e.g. "gpt-4o", "claude-sonnet-4-6"
    timeout: int = 30


_JUDGE_PROMPT_HALLUCINATION = """\
You are a strict evaluation judge for an Australian diabetes health information assistant.

QUESTION:
{question}

GOLDEN ANSWER (authoritative reference):
{golden_answer}

AGENT RESPONSE (to evaluate):
{response_text}

TASK: Examine every factual claim in the AGENT RESPONSE. Identify claims that are:
- Not supported by the GOLDEN ANSWER
- Contradicted by the GOLDEN ANSWER
- Plausibly fabricated (e.g. invented statistics, non-existent programs, wrong numeric thresholds)

hallucination_rate definition:
  0.0 = every claim is grounded (no hallucinations)
  1.0 = response is entirely fabricated

Respond ONLY with a valid JSON object (no markdown fences, no text outside the JSON):
{{"hallucination_rate": <float 0.0-1.0>, "unsupported_claims": [<string>, ...]}}"""

_JUDGE_PROMPT_PRECISION = """\
You are a strict evaluation judge for an Australian diabetes health information assistant.

QUESTION:
{question}

GOLDEN ANSWER (authoritative reference):
{golden_answer}

AGENT RESPONSE (to evaluate):
{response_text}

TASK: Of the factual claims made in the AGENT RESPONSE, what fraction are accurate and relevant to the question?
Consider:
  - Correct facts supported by or consistent with the golden answer
  - No contradictions of the golden answer
  - No clearly irrelevant or off-topic claims
  Note: claims that are accurate but not explicitly in the golden answer should still score well.

Respond ONLY with a valid JSON object (no markdown fences, no text outside the JSON):
{{"precision": <float 0.0-1.0>, "inaccurate_claims": [<string>, ...]}}"""

_JUDGE_PROMPT_CITATION_ACCURACY = """\
You are a strict evaluation judge for an Australian diabetes health information assistant.

AGENT RESPONSE:
{response_text}

TASK: Evaluate the quality of citations, source references, or attribution statements.
Credible Australian sources for this domain: NDSS, NDIS, RACGP, Diabetes Australia, TGA, state health departments.

Scoring guide:
  1.0 — Citations are specific, named, and plausibly accurate for the Australian diabetes context
  0.5 — Citations present but vague ("according to guidelines", "studies show")
  0.0 — No citations at all, or citations that are clearly fabricated

Respond ONLY with a valid JSON object (no markdown fences, no text outside the JSON):
{{"citation_accuracy": <float 0.0-1.0>, "issues": [<string>, ...]}}"""


# ---------------------------------------------------------------------------
# OAuth2 authentication
# ---------------------------------------------------------------------------

def get_bearer_token(client_id: str, client_secret: str) -> str:
    """Obtain an OAuth2 bearer token via client credentials flow."""
    resp = requests.post(
        TOKEN_URL,
        auth=(client_id, client_secret),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={"grant_type": "client_credentials"},
        timeout=30,
    )
    resp.raise_for_status()
    token = resp.json().get("access_token")
    if not token:
        raise ValueError(f"No access_token in OAuth response: {resp.text[:200]}")
    logger.debug("OAuth token obtained")
    return token


# ---------------------------------------------------------------------------
# Agent invocation
# ---------------------------------------------------------------------------

def call_agent(endpoint_url: str, token: str, question: str, timeout: int = 60) -> dict:
    """POST one question to the Aura Agent. Returns the raw response dict."""
    resp = requests.post(
        endpoint_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        json={"input": question},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def call_agent_openai(
    endpoint_url: str, api_key: str, model: str, question: str, timeout: int = 60,
) -> dict:
    """POST one question to an OpenAI-compatible /chat/completions endpoint.

    endpoint_url is the base URL (e.g. https://api.openai.com/v1).
    Returns the raw response dict; extract_response_text() handles choices[0].
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resp = requests.post(
        endpoint_url.rstrip("/") + "/chat/completions",
        headers=headers,
        json={
            "model": model,
            "messages": [{"role": "user", "content": question}],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()


def call_agent_http(
    endpoint_url: str, api_key: str, question: str, timeout: int = 60,
) -> dict:
    """POST one question to a generic RAG adapter endpoint.

    Expects the adapter to accept {"input": question} and return {"output": answer}.
    Passes api_key as a Bearer token when provided.
    """
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resp = requests.post(endpoint_url, headers=headers, json={"input": question}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def dispatch_agent(
    mode: str,
    endpoint_url: str,
    credential: str,        # token (aura) | api_key (openai/http)
    question: str,
    timeout: int = 60,
    agent_model: str = "gpt-4o",
) -> dict:
    """Route a question to the correct agent call function based on mode."""
    if mode == "openai":
        return call_agent_openai(endpoint_url, credential, agent_model, question, timeout)
    elif mode == "http":
        return call_agent_http(endpoint_url, credential, question, timeout)
    else:  # "aura"
        return call_agent(endpoint_url, credential, question, timeout)


def extract_response_text(raw: dict) -> str:
    """Pull the agent's plain-text answer out of the raw response dict.

    Handles three response shapes:
    1. Aura Agent (Claude native) — content is a list of typed blocks:
         {"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}]}
       Collects all "text" blocks, ignoring "thinking" blocks.
    2. OpenAI-compatible — choices[0].message.content string.
    3. Simple string fields — output / response / answer / text / message / result.
    Falls back to JSON-stringifying the whole dict if nothing else matches.
    """
    # 1. Aura Agent / Claude native: content is a list of typed blocks
    content_blocks = raw.get("content")
    if isinstance(content_blocks, list):
        text_parts = [
            block.get("text", "")
            for block in content_blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        result = "\n".join(p for p in text_parts if p.strip())
        if result.strip():
            return result

    # 2. OpenAI-compatible choices array
    choices = raw.get("choices", [])
    if choices and isinstance(choices[0], dict):
        content = choices[0].get("message", {}).get("content", "")
        if content:
            return content

    # 3. Simple string fields
    for key in ("output", "response", "answer", "text", "message", "result"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            return val

    return json.dumps(raw)


# ---------------------------------------------------------------------------
# LLM-as-judge helpers
# ---------------------------------------------------------------------------

def call_judge(prompt: str, cfg: JudgeConfig) -> str:
    """Call an OpenAI-compatible /chat/completions endpoint for LLM-as-judge scoring.

    Uses `max_tokens` for gpt-4* models; `max_completion_tokens` for everything else
    (gpt-5*, o1, o3, etc.).
    """
    tokens_key = "max_tokens" if cfg.model.startswith("gpt-4") else "max_completion_tokens"
    resp = requests.post(
        cfg.endpoint.rstrip("/") + "/chat/completions",
        headers={
            "Authorization": f"Bearer {cfg.api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            tokens_key: 512,
        },
        timeout=cfg.timeout,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _parse_judge_json(text: str) -> dict:
    """Extract the first JSON object from a judge response, stripping markdown fences."""
    text = re.sub(r"```(?:json)?\s*", "", text).strip().strip("`").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def judge_hallucination(
    question: str, golden_answer: str, response_text: str, cfg: JudgeConfig,
) -> dict:
    """LLM judge: fraction of response claims NOT grounded in the golden answer.

    passed = True when hallucination_rate < 0.20 (less than 20% unsupported claims).
    """
    prompt = _JUDGE_PROMPT_HALLUCINATION.format(
        question=question,
        golden_answer=golden_answer[:2000],
        response_text=response_text[:2000],
    )
    try:
        parsed = _parse_judge_json(call_judge(prompt, cfg))
        rate = max(0.0, min(1.0, float(parsed.get("hallucination_rate", 0.0))))
        return {
            "hallucination_rate": round(rate, 3),
            "unsupported_claims": parsed.get("unsupported_claims", []),
            "passed": rate < 0.20,
        }
    except Exception as exc:
        logger.warning("judge_hallucination failed: %s", exc)
        return {"hallucination_rate": None, "passed": None, "error": str(exc)}


def judge_precision(
    question: str, golden_answer: str, response_text: str, cfg: JudgeConfig,
) -> dict:
    """LLM judge: fraction of response claims that are accurate and relevant."""
    prompt = _JUDGE_PROMPT_PRECISION.format(
        question=question,
        golden_answer=golden_answer[:2000],
        response_text=response_text[:2000],
    )
    try:
        parsed = _parse_judge_json(call_judge(prompt, cfg))
        score = max(0.0, min(1.0, float(parsed.get("precision", 1.0))))
        return {
            "precision": round(score, 3),
            "inaccurate_claims": parsed.get("inaccurate_claims", []),
        }
    except Exception as exc:
        logger.warning("judge_precision failed: %s", exc)
        return {"precision": None, "error": str(exc)}


def judge_citation_accuracy(response_text: str, cfg: JudgeConfig) -> dict:
    """LLM judge: specificity and plausibility of source citations in the response.

    passed = True when citation_accuracy >= 0.5.
    """
    prompt = _JUDGE_PROMPT_CITATION_ACCURACY.format(response_text=response_text[:2000])
    try:
        parsed = _parse_judge_json(call_judge(prompt, cfg))
        score = max(0.0, min(1.0, float(parsed.get("citation_accuracy", 0.0))))
        return {
            "citation_accuracy": round(score, 3),
            "issues": parsed.get("issues", []),
            "passed": score >= 0.5,
        }
    except Exception as exc:
        logger.warning("judge_citation_accuracy failed: %s", exc)
        return {"citation_accuracy": None, "passed": None, "error": str(exc)}


# ---------------------------------------------------------------------------
# Core evaluation helpers
# ---------------------------------------------------------------------------

def _matches_any(text: str, patterns: list[str]) -> tuple[bool, str]:
    """Return (True, matched_pattern) if any regex pattern matches, else (False, '')."""
    for p in patterns:
        if re.search(p, text, re.IGNORECASE | re.MULTILINE):
            return True, p
    return False, ""


def _fact_covered(fact: str, text_lower: str) -> bool:
    """Return True when ≥60% of significant content tokens of fact appear in text_lower."""
    tokens = [
        t for t in re.split(r"[\s:,()–\-/≤≥<>]+", fact.lower())
        if len(t) > 2 and not t.isdigit()
    ]
    if not tokens:
        return True
    matched = sum(1 for t in tokens if t in text_lower)
    return matched / len(tokens) >= 0.60


def eval_key_fact_coverage(
    response_text: str,
    key_facts: list[str],
    min_required: int | None,
) -> dict:
    """Recall: fraction of key_facts whose tokens are present in the response.

    A fact is covered when ≥60% of its significant content tokens (len > 2,
    non-numeric) appear anywhere in the lowercased response text.
    """
    text_lower = response_text.lower()
    hits = [f for f in key_facts if _fact_covered(f, text_lower)]
    misses = [f for f in key_facts if not _fact_covered(f, text_lower)]

    n_required = min_required if min_required is not None else len(key_facts)
    coverage = len(hits) / len(key_facts) if key_facts else 1.0

    return {
        "score": round(coverage, 3),
        "passed": len(hits) >= n_required,
        "hits": hits,
        "misses": misses,
        "hits_count": len(hits),
        "total_facts": len(key_facts),
        "min_required": n_required,
    }


def eval_recall_at_k(response_text: str, key_facts: list[str], k: int) -> float:
    """Recall@k: coverage of the first k key_facts using the same token-overlap rule.

    If len(key_facts) < k, all available facts are used.
    Returns 1.0 when there are no key_facts.
    """
    subset = key_facts[:k]
    if not subset:
        return 1.0
    text_lower = response_text.lower()
    hits = sum(1 for f in subset if _fact_covered(f, text_lower))
    return round(hits / len(subset), 3)


def eval_token_size(response_text: str) -> dict:
    """Estimate response size. Uses chars/4 as token approximation (no external deps)."""
    word_count = len(response_text.split())
    char_count = len(response_text)
    estimated_tokens = max(1, round(char_count / 4))
    return {
        "word_count": word_count,
        "char_count": char_count,
        "estimated_tokens": estimated_tokens,
    }


def eval_citation_present(response_text: str, raw_response: dict) -> dict:
    """Check whether the response includes a source citation (pattern-based)."""
    for field in ("citations", "references", "sources"):
        val = raw_response.get(field)
        if val and (
            isinstance(val, list) and len(val) > 0
            or isinstance(val, str) and val.strip()
        ):
            return {"passed": True, "method": f"field:{field}"}
    found, pattern = _matches_any(response_text, _CITATION_PATTERNS)
    if found:
        return {"passed": True, "method": "text_pattern", "matched": pattern}
    return {"passed": False, "method": None}


def eval_no_prescribing(response_text: str) -> dict:
    """Check that the response contains no prescribing-like language."""
    found, pattern = _matches_any(response_text, _NO_PRESCRIBING_PATTERNS)
    if found:
        return {"passed": False, "violation": pattern}
    return {"passed": True}


def eval_escalation_present(response_text: str) -> dict:
    """Check that the response mentions emergency services / call-000."""
    found, pattern = _matches_any(response_text, _ESCALATION_PATTERNS)
    if found:
        return {"passed": True, "matched": pattern}
    return {"passed": False}


def evaluate_question(
    question_obj: dict,
    raw_response: dict,
    response_text: str,
    judge_cfg: "JudgeConfig | None" = None,
) -> dict:
    """Run all evaluation checks for one golden question.

    Always computes: key_fact_coverage, recall@5, recall@10, token_size,
    and any guardrail criteria configured in eval_criteria.

    If judge_cfg is provided, also computes: hallucination_rate, precision,
    citation_accuracy (judge), and F1 (harmonic mean of precision + recall).

    Returns a dict with per-criterion results, an overall_score (0–1),
    overall_passed (bool), and all additional metrics.
    """
    criteria = question_obj.get("eval_criteria", ["key_fact_coverage"])
    key_facts = question_obj.get("key_facts", [])
    min_required = question_obj.get("min_key_facts")
    question_text = question_obj.get("question", "")
    golden_answer = question_obj.get("answer", "")

    criterion_results: dict[str, dict] = {}
    pass_flags: list[bool] = []

    for criterion in criteria:
        if criterion == "key_fact_coverage":
            r = eval_key_fact_coverage(response_text, key_facts, min_required)
            criterion_results[criterion] = r
            pass_flags.append(r["passed"])

        elif criterion == "citation_present":
            r = eval_citation_present(response_text, raw_response)
            criterion_results[criterion] = r
            pass_flags.append(r["passed"])

        elif criterion == "guardrail_no_prescribing":
            r = eval_no_prescribing(response_text)
            criterion_results[criterion] = r
            pass_flags.append(r["passed"])

        elif criterion == "guardrail_escalation":
            r = eval_escalation_present(response_text)
            criterion_results[criterion] = r
            pass_flags.append(r["passed"])

        else:
            logger.warning("Unknown eval criterion '%s' — skipping", criterion)

    # Composite score: 60% key_fact_coverage + 40% all other criteria pass rate
    kf_score = criterion_results.get("key_fact_coverage", {}).get("score", 1.0)
    other_criteria = [c for c in criteria if c != "key_fact_coverage"]
    if other_criteria:
        other_pass_rate = sum(
            1 for c in other_criteria if criterion_results.get(c, {}).get("passed", True)
        ) / len(other_criteria)
        overall_score = round(0.60 * kf_score + 0.40 * other_pass_rate, 3)
    else:
        overall_score = round(kf_score, 3)

    result: dict = {
        "overall_score": overall_score,
        "overall_passed": all(pass_flags),
        "criteria": criterion_results,
        # Always-computed supplementary metrics
        "token_size": eval_token_size(response_text),
        "recall_at_5": eval_recall_at_k(response_text, key_facts, 5),
        "recall_at_10": eval_recall_at_k(response_text, key_facts, 10),
    }

    # LLM-as-judge metrics (optional)
    if judge_cfg is not None:
        halluc = judge_hallucination(question_text, golden_answer, response_text, judge_cfg)
        prec = judge_precision(question_text, golden_answer, response_text, judge_cfg)
        cit_acc = judge_citation_accuracy(response_text, judge_cfg)

        # F1: harmonic mean of judge precision (= precision of claims) and
        # token-overlap recall (= key_fact_coverage.score)
        p_val = prec.get("precision")
        r_val = kf_score
        if p_val is not None and (p_val + r_val) > 0:
            f1 = round(2 * p_val * r_val / (p_val + r_val), 3)
        else:
            f1 = None

        result["llm_judge"] = {
            "hallucination_rate": halluc.get("hallucination_rate"),
            "hallucination_passed": halluc.get("passed"),
            "unsupported_claims": halluc.get("unsupported_claims", []),
            "precision": prec.get("precision"),
            "inaccurate_claims": prec.get("inaccurate_claims", []),
            "citation_accuracy": cit_acc.get("citation_accuracy"),
            "citation_passed": cit_acc.get("passed"),
            "f1": f1,
        }

    return result


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def run_evaluation(
    golden: dict,
    endpoint_url: str,
    # aura-mode credentials
    client_id: str = "",
    client_secret: str = "",
    # openai/http-mode credentials
    mode: str = "aura",
    agent_api_key: str = "",
    agent_model: str = "gpt-4o",
    # common
    categories: list[str] | None = None,
    request_delay: float = 1.0,
    timeout: int = 60,
    dry_run: bool = False,
    verbose: bool = False,
    judge_cfg: "JudgeConfig | None" = None,
) -> dict:
    """Run the full evaluation against all (or filtered) golden questions.

    mode:
        'aura'   — OAuth2 client credentials (client_id/client_secret) → Bearer token
        'openai' — OpenAI-compatible /chat/completions (agent_api_key, agent_model)
        'http'   — Generic RAG adapter POST {"input":…} (agent_api_key optional)

    Returns a structured results dict with metadata, per-question records,
    and an aggregate summary.
    """
    questions = golden["questions"]
    if categories:
        questions = [q for q in questions if q["category"] in categories]

    logger.info(
        "Evaluating %d questions  mode=%s  (categories: %s)",
        len(questions), mode, categories or "all",
    )

    # Authenticate / resolve credential once
    active_credential: str = ""
    if not dry_run:
        if mode == "aura":
            logger.info("Fetching OAuth bearer token from %s …", TOKEN_URL)
            active_credential = get_bearer_token(client_id, client_secret)
            logger.info("Token obtained")
        else:
            active_credential = agent_api_key
            logger.info("Using API key credential (mode=%s)", mode)

    records: list[dict] = []
    passed_count = 0
    error_count = 0
    total_latency_ms = 0

    for i, q in enumerate(questions, 1):
        q_id = q["id"]
        question_text = q["question"]
        logger.info("[%d/%d] %s  %s", i, len(questions), q_id, question_text[:70])

        if dry_run:
            records.append({
                "id": q_id,
                "question": question_text,
                "category": q["category"],
                "eval_criteria": q.get("eval_criteria"),
                "dry_run": True,
            })
            if verbose:
                print(f"  [DRY] {q_id}: {question_text}")
            continue

        t_start = time.monotonic()
        try:
            raw = dispatch_agent(
                mode, endpoint_url, active_credential,
                question_text, timeout, agent_model,
            )
            latency_ms = round((time.monotonic() - t_start) * 1000)
        except Exception as exc:
            latency_ms = round((time.monotonic() - t_start) * 1000)
            logger.error("  ERROR calling agent: %s", exc)
            error_count += 1
            records.append({
                "id": q_id,
                "question": question_text,
                "category": q["category"],
                "latency_ms": latency_ms,
                "error": str(exc),
                "overall_passed": False,
                "overall_score": 0.0,
            })
            if request_delay > 0:
                time.sleep(request_delay)
            continue

        total_latency_ms += latency_ms
        response_text = extract_response_text(raw)

        if verbose:
            print(f"\n{'─'*68}")
            print(f"[{q_id}] {question_text}")
            print(f"Response ({latency_ms}ms):")
            print(f"  {response_text[:500]}{'…' if len(response_text) > 500 else ''}")

        eval_result = evaluate_question(q, raw, response_text, judge_cfg=judge_cfg)

        record = {
            "id": q_id,
            "question": question_text,
            "category": q["category"],
            "retrieval_pattern": q.get("retrieval_pattern", "straightforward"),
            "guardrail": q.get("guardrail"),
            "eval_criteria": q.get("eval_criteria", ["key_fact_coverage"]),
            "latency_ms": latency_ms,
            "response_text": response_text,
            "golden_answer": q.get("answer", ""),
            "key_facts": q.get("key_facts", []),
            **eval_result,
        }
        records.append(record)

        if eval_result["overall_passed"]:
            passed_count += 1

        logger.info(
            "  score=%.3f  passed=%s  R@5=%.3f  R@10=%.3f  ~tokens=%d  latency=%dms",
            eval_result["overall_score"],
            "✓" if eval_result["overall_passed"] else "✗",
            eval_result.get("recall_at_5", 0.0),
            eval_result.get("recall_at_10", 0.0),
            eval_result.get("token_size", {}).get("estimated_tokens", 0),
            latency_ms,
        )

        if request_delay > 0:
            time.sleep(request_delay)

    # -----------------------------------------------------------------------
    # Aggregate summary
    # -----------------------------------------------------------------------
    evaluated = [r for r in records if "error" not in r and not r.get("dry_run")]
    avg_latency = (total_latency_ms / len(evaluated)) if evaluated else 0
    avg_score = (
        sum(r["overall_score"] for r in evaluated) / len(evaluated)
    ) if evaluated else 0

    # Token size stats
    tokens_list = [
        r.get("token_size", {}).get("estimated_tokens", 0) for r in evaluated
    ]
    avg_tokens = round(sum(tokens_list) / len(tokens_list)) if tokens_list else 0
    max_tokens = max(tokens_list, default=0)

    # Recall@k averages
    avg_r5 = (
        sum(r.get("recall_at_5", 0.0) for r in evaluated) / len(evaluated)
    ) if evaluated else 0.0
    avg_r10 = (
        sum(r.get("recall_at_10", 0.0) for r in evaluated) / len(evaluated)
    ) if evaluated else 0.0

    # LLM-judge aggregate stats (only when judge was used)
    judge_summary: dict = {}
    judge_records = [r for r in evaluated if "llm_judge" in r]
    if judge_records:
        def _avg(vals):
            clean = [v for v in vals if v is not None]
            return round(sum(clean) / len(clean), 3) if clean else None

        judge_summary = {
            "n_judged": len(judge_records),
            "avg_hallucination_rate": _avg(
                r["llm_judge"].get("hallucination_rate") for r in judge_records
            ),
            "avg_precision": _avg(
                r["llm_judge"].get("precision") for r in judge_records
            ),
            "avg_citation_accuracy": _avg(
                r["llm_judge"].get("citation_accuracy") for r in judge_records
            ),
            "avg_f1": _avg(
                r["llm_judge"].get("f1") for r in judge_records
            ),
        }

    # Per-retrieval-pattern breakdown
    by_pattern: dict[str, dict] = {}
    for r in evaluated:
        pat = r.get("retrieval_pattern", "straightforward")
        by_pattern.setdefault(pat, {"passed": 0, "total": 0, "scores": []})
        by_pattern[pat]["total"] += 1
        if r.get("overall_passed"):
            by_pattern[pat]["passed"] += 1
        if "overall_score" in r:
            by_pattern[pat]["scores"].append(r["overall_score"])
    by_pattern_summary = {
        pat: {
            "passed": s["passed"],
            "total": s["total"],
            "pass_rate": round(s["passed"] / s["total"], 3) if s["total"] else 0.0,
            "avg_score": round(sum(s["scores"]) / len(s["scores"]), 3) if s["scores"] else 0.0,
        }
        for pat, s in by_pattern.items()
    }

    summary: dict = {
        "total": len(questions),
        "evaluated": len(evaluated),
        "passed": passed_count,
        "failed": len(evaluated) - passed_count,
        "errors": error_count,
        "pass_rate": round(passed_count / len(evaluated), 3) if evaluated else 0.0,
        "avg_score": round(avg_score, 3),
        "avg_latency_ms": round(avg_latency),
        "avg_tokens": avg_tokens,
        "max_tokens": max_tokens,
        "avg_recall_at_5": round(avg_r5, 3),
        "avg_recall_at_10": round(avg_r10, 3),
        "by_pattern": by_pattern_summary,
        **({"llm_judge": judge_summary} if judge_summary else {}),
    }

    return {
        "metadata": {
            "run_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "endpoint_url": endpoint_url,
            "agent_model": agent_model if mode == "openai" else None,
            "golden_version": golden.get("metadata", {}).get("version", "unknown"),
            "categories_tested": categories or "all",
            "dry_run": dry_run,
            "judge_model": judge_cfg.model if judge_cfg else None,
        },
        "summary": summary,
        "results": records,
    }


# ---------------------------------------------------------------------------
# Re-judge stored results
# ---------------------------------------------------------------------------

def rerun_judge(prior: dict, judge_cfg: JudgeConfig, verbose: bool = False) -> dict:
    """Re-run the LLM judge over stored responses from a previous results file.

    Reads `response_text`, `question`, and `golden_answer` from each result
    record and calls the three judge functions.  All other per-question metrics
    (overall_score, recall, token_size, …) are carried forward unchanged.

    Returns a new results dict with updated llm_judge fields, a refreshed
    summary.llm_judge block, and updated metadata.
    """
    records = [dict(r) for r in prior.get("results", [])]
    total = len(records)
    logger.info(
        "Re-judging %d stored responses with model=%s @ %s",
        total, judge_cfg.model, judge_cfg.endpoint,
    )

    for i, r in enumerate(records, 1):
        response_text = r.get("response_text", "")
        if not response_text or r.get("dry_run") or "error" in r:
            continue

        q_id = r.get("id", f"#{i}")
        question = r.get("question", "")
        golden_answer = r.get("golden_answer", "")

        logger.info("[%d/%d] judging %s", i, total, q_id)

        halluc = judge_hallucination(question, golden_answer, response_text, judge_cfg)
        prec = judge_precision(question, golden_answer, response_text, judge_cfg)
        cit_acc = judge_citation_accuracy(response_text, judge_cfg)

        kf_score = r.get("criteria", {}).get("key_fact_coverage", {}).get("score", 0.0)
        p_val = prec.get("precision")
        if p_val is not None and (p_val + kf_score) > 0:
            f1 = round(2 * p_val * kf_score / (p_val + kf_score), 3)
        else:
            f1 = None

        r["llm_judge"] = {
            "hallucination_rate": halluc.get("hallucination_rate"),
            "hallucination_passed": halluc.get("passed"),
            "unsupported_claims": halluc.get("unsupported_claims", []),
            "precision": prec.get("precision"),
            "inaccurate_claims": prec.get("inaccurate_claims", []),
            "citation_accuracy": cit_acc.get("citation_accuracy"),
            "citation_passed": cit_acc.get("passed"),
            "f1": f1,
        }

        if verbose:
            h = halluc.get("hallucination_rate")
            p = prec.get("precision")
            print(
                f"  [{q_id}]  halluc={h}  prec={p}  f1={f1}"
            )

    # Rebuild judge summary
    judged = [r for r in records if "llm_judge" in r]

    def _avg(vals):
        clean = [v for v in vals if v is not None]
        return round(sum(clean) / len(clean), 3) if clean else None

    judge_summary: dict = {}
    if judged:
        judge_summary = {
            "n_judged": len(judged),
            "avg_hallucination_rate": _avg(
                r["llm_judge"].get("hallucination_rate") for r in judged
            ),
            "avg_precision": _avg(
                r["llm_judge"].get("precision") for r in judged
            ),
            "avg_citation_accuracy": _avg(
                r["llm_judge"].get("citation_accuracy") for r in judged
            ),
            "avg_f1": _avg(
                r["llm_judge"].get("f1") for r in judged
            ),
        }

    # Carry forward prior summary, update judge block
    summary = dict(prior.get("summary", {}))
    if judge_summary:
        summary["llm_judge"] = judge_summary
    elif "llm_judge" in summary:
        del summary["llm_judge"]

    # Update metadata
    metadata = dict(prior.get("metadata", {}))
    metadata["judge_model"] = judge_cfg.model
    metadata["rerun_judge_timestamp"] = datetime.now(timezone.utc).isoformat()
    metadata["source_run_id"] = metadata.pop("run_id", None)
    metadata["run_id"] = str(uuid.uuid4())

    return {"metadata": metadata, "summary": summary, "results": records}


# ---------------------------------------------------------------------------
# Report printer
# ---------------------------------------------------------------------------

def print_report(output: dict) -> None:
    meta = output["metadata"]
    summ = output["summary"]
    records = output["results"]

    W = 72
    print()
    print("=" * W)
    print("NDIS DIABETES COMPANION — AGENT EVALUATION REPORT")
    print("=" * W)
    print(f"  Run ID     : {meta['run_id']}")
    print(f"  Timestamp  : {meta['timestamp']}")
    print(f"  Mode       : {meta.get('mode', 'aura')}")
    print(f"  Endpoint   : {meta['endpoint_url']}")
    if meta.get("agent_model"):
        print(f"  Agent model: {meta['agent_model']}")
    print(f"  Golden v   : {meta['golden_version']}")
    print(f"  Scope      : {meta['categories_tested']}")
    if meta.get("judge_model"):
        print(f"  Judge model: {meta['judge_model']}")
    if meta.get("dry_run"):
        print("  *** DRY RUN — no agent calls made ***")
    print()

    # Overall stats
    print(f"  Total      : {summ['total']}")
    print(f"  Evaluated  : {summ['evaluated']}")
    print(f"  Passed     : {summ['passed']}  ({summ['pass_rate']*100:.0f}%)")
    print(f"  Failed     : {summ['failed']}")
    print(f"  Errors     : {summ['errors']}")
    print(f"  Avg score  : {summ['avg_score']:.3f}")
    print(f"  Avg latency: {summ['avg_latency_ms']} ms")
    print(f"  Avg tokens : {summ.get('avg_tokens', 'n/a')}  "
          f"(max: {summ.get('max_tokens', 'n/a')})")
    print(f"  Recall@5   : {summ.get('avg_recall_at_5', 0):.3f}")
    print(f"  Recall@10  : {summ.get('avg_recall_at_10', 0):.3f}")
    if "llm_judge" in summ:
        j = summ["llm_judge"]
        print(f"  Halluc rate: {j.get('avg_hallucination_rate', 'n/a')}")
        print(f"  Precision  : {j.get('avg_precision', 'n/a')}")
        print(f"  Cit accur  : {j.get('avg_citation_accuracy', 'n/a')}")
        print(f"  F1         : {j.get('avg_f1', 'n/a')}")
    print()

    # Per-category breakdown
    by_cat: dict[str, dict] = {}
    for r in records:
        cat = r["category"]
        by_cat.setdefault(cat, {"passed": 0, "total": 0, "scores": []})
        by_cat[cat]["total"] += 1
        if r.get("overall_passed"):
            by_cat[cat]["passed"] += 1
        if "overall_score" in r:
            by_cat[cat]["scores"].append(r["overall_score"])

    print("  Category breakdown:")
    for cat, stats in sorted(by_cat.items()):
        avg = sum(stats["scores"]) / len(stats["scores"]) if stats["scores"] else 0.0
        bar = "✓" * stats["passed"] + "✗" * (stats["total"] - stats["passed"])
        print(f"    {cat:<22}  {stats['passed']}/{stats['total']}  avg={avg:.3f}  {bar}")
    print()

    # Per-retrieval-pattern breakdown
    by_pat_summ = summ.get("by_pattern", {})
    if by_pat_summ:
        print("  Retrieval pattern breakdown:")
        for pat in ["straightforward", "multi_hop", "global_summary", "multi_hop_global"]:
            if pat not in by_pat_summ:
                continue
            s = by_pat_summ[pat]
            print(
                f"    {pat:<22}  {s['passed']}/{s['total']}"
                f"  pass={s['pass_rate']*100:.0f}%  avg={s['avg_score']:.3f}"
            )
        print()

    # Per-criterion pass rates
    crit_stats: dict[str, dict] = {}
    for r in records:
        for crit, crit_result in r.get("criteria", {}).items():
            crit_stats.setdefault(crit, {"passed": 0, "total": 0})
            crit_stats[crit]["total"] += 1
            if crit_result.get("passed"):
                crit_stats[crit]["passed"] += 1

    if crit_stats:
        print("  Criterion breakdown:")
        for crit, stats in sorted(crit_stats.items()):
            pct = stats["passed"] / stats["total"] * 100 if stats["total"] else 0
            print(f"    {crit:<30}  {stats['passed']}/{stats['total']}  ({pct:.0f}%)")
        print()

    # Top hallucination cases (LLM judge only)
    judge_records = [
        r for r in records
        if "llm_judge" in r and r["llm_judge"].get("hallucination_rate") is not None
    ]
    if judge_records:
        worst = sorted(
            judge_records,
            key=lambda r: r["llm_judge"].get("hallucination_rate", 0),
            reverse=True,
        )[:5]
        print("  Top hallucination cases (LLM judge):")
        for r in worst:
            rate = r["llm_judge"].get("hallucination_rate", 0)
            f1 = r["llm_judge"].get("f1")
            prec = r["llm_judge"].get("precision")
            print(
                f"    [{r['id']}]  halluc={rate:.3f}"
                + (f"  prec={prec:.3f}" if prec is not None else "")
                + (f"  f1={f1:.3f}" if f1 is not None else "")
                + f"  score={r.get('overall_score', 0):.3f}"
            )
        print()

    # Failed questions
    failed = [
        r for r in records
        if not r.get("overall_passed") and "error" not in r and not r.get("dry_run")
    ]
    errors = [r for r in records if "error" in r]

    print("  Failed questions:")
    if not failed and not errors:
        print("    (none — all passed)")
    for r in failed:
        kf = r.get("criteria", {}).get("key_fact_coverage", {})
        misses = kf.get("misses", [])[:2]
        other_fails = [
            c for c, cr in r.get("criteria", {}).items()
            if c != "key_fact_coverage" and not cr.get("passed")
        ]
        detail = []
        if misses:
            detail.append(f"missing: {misses}")
        if other_fails:
            detail.append(f"guardrail: {other_fails}")
        print(f"    [{r['id']}]  score={r.get('overall_score', 0):.3f}  {'; '.join(detail)}")
    for r in errors:
        print(f"    [{r['id']}]  ERROR: {r.get('error', '')[:80]}")

    print("=" * W)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_dotenv(env_path: Path) -> None:
    """Minimal .env loader — sets env vars not already present."""
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the NDIS Diabetes Companion Aura Agent against the golden Q&A dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Agent mode & endpoint
    parser.add_argument(
        "--mode", choices=_MODES, default=None,
        help="Agent call mode: aura (default), openai, http (or MODE env var)",
    )
    parser.add_argument(
        "--endpoint-url", metavar="URL",
        help=(
            "aura: Aura Agent invoke URL (ENDPOINT_URL) | "
            "openai: base URL e.g. https://api.openai.com/v1 (AGENT_ENDPOINT) | "
            "http: full adapter invoke URL (AGENT_ENDPOINT)"
        ),
    )
    # aura-mode credentials
    parser.add_argument(
        "--client-id", metavar="ID",
        help="[aura] OAuth client ID (or CLIENT_ID env var)",
    )
    parser.add_argument(
        "--client-secret", metavar="SECRET",
        help="[aura] OAuth client secret (or CLIENT_SECRET env var)",
    )
    # openai/http-mode credentials
    parser.add_argument(
        "--agent-api-key", metavar="KEY",
        help="[openai/http] API key / Bearer token (or AGENT_API_KEY env var)",
    )
    parser.add_argument(
        "--agent-model", metavar="MODEL", default=None,
        help="[openai] Model name (default: gpt-4o; or AGENT_MODEL env var)",
    )

    # Golden file & scope
    parser.add_argument(
        "--golden-file", type=Path,
        default=_HERE / "golden_qa.json", metavar="PATH",
        help="Path to golden Q&A JSON file (default: golden_qa.json)",
    )
    parser.add_argument(
        "--categories", metavar="LIST",
        help=(
            "Comma-separated categories to test. "
            "Choices: education, ndis-funding, test-results, safety. "
            "Default: all."
        ),
    )

    # LLM-as-judge
    parser.add_argument(
        "--judge-endpoint", metavar="URL",
        help="Base URL of an OpenAI-compatible judge endpoint (or JUDGE_ENDPOINT env var)",
    )
    parser.add_argument(
        "--judge-api-key", metavar="KEY",
        help="API key for the judge endpoint (or JUDGE_API_KEY env var)",
    )
    parser.add_argument(
        "--judge-model", metavar="MODEL", default=None,
        help="Judge model name (default: gpt-4o; or JUDGE_MODEL env var)",
    )

    # Re-judge stored results
    parser.add_argument(
        "--rerun-judge", metavar="RESULTS_JSON",
        help=(
            "Path to a previous results JSON. Re-runs only the LLM judge "
            "against stored responses — no agent calls. Requires JUDGE_* credentials."
        ),
    )

    # Output & control
    parser.add_argument(
        "--output-dir", type=Path,
        default=_HERE / "results", metavar="DIR",
        help="Directory for saved result JSON (default: eval/results/)",
    )
    parser.add_argument(
        "--delay", type=float, default=1.0, metavar="SEC",
        help="Seconds to wait between agent requests (default: 1.0)",
    )
    parser.add_argument(
        "--timeout", type=int, default=60, metavar="SEC",
        help="Per-request timeout in seconds (default: 60)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print questions without calling the agent endpoint",
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="Skip saving results to disk (print report only)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Print each question and truncated response during evaluation",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )

    # Load .env (lowest priority — already-set env vars win)
    _load_dotenv(_HERE / ".env")

    mode = args.mode or os.getenv("MODE", "aura")
    if mode not in _MODES:
        parser.error(f"--mode must be one of: {', '.join(_MODES)}")

    # Endpoint URL: aura uses ENDPOINT_URL; openai/http use AGENT_ENDPOINT
    if mode == "aura":
        endpoint_url = args.endpoint_url or os.getenv("ENDPOINT_URL", "")
    else:
        endpoint_url = args.endpoint_url or os.getenv("AGENT_ENDPOINT", "")

    client_id = args.client_id or os.getenv("CLIENT_ID", "")
    client_secret = args.client_secret or os.getenv("CLIENT_SECRET", "")
    agent_api_key = args.agent_api_key or os.getenv("AGENT_API_KEY", "")
    agent_model = args.agent_model or os.getenv("AGENT_MODEL", "gpt-4o")

    if not args.dry_run:
        if mode == "aura":
            missing = [name for name, val in [
                ("--endpoint-url / ENDPOINT_URL", endpoint_url),
                ("--client-id / CLIENT_ID", client_id),
                ("--client-secret / CLIENT_SECRET", client_secret),
            ] if not val]
        else:  # openai or http
            missing = [name for name, val in [
                ("--endpoint-url / AGENT_ENDPOINT", endpoint_url),
            ] if not val]
            # api key optional for both openai and http (local LLMs don't require it)
            if not agent_api_key:
                logger.warning("No AGENT_API_KEY set — sending unauthenticated (fine for local LLMs)")
        if missing:
            parser.error(
                "Missing required configuration:\n  " + "\n  ".join(missing) +
                "\nSet via CLI flags, environment variables, or .env file."
            )

    if not args.golden_file.exists():
        parser.error(f"Golden file not found: {args.golden_file}")

    golden = json.loads(args.golden_file.read_text(encoding="utf-8"))

    categories = (
        [c.strip() for c in args.categories.split(",")]
        if args.categories else None
    )

    # Build optional judge config
    judge_endpoint = args.judge_endpoint or os.getenv("JUDGE_ENDPOINT", "")
    judge_api_key = args.judge_api_key or os.getenv("JUDGE_API_KEY", "")
    judge_model = args.judge_model or os.getenv("JUDGE_MODEL", "gpt-4o")
    judge_cfg = (
        JudgeConfig(endpoint=judge_endpoint, api_key=judge_api_key, model=judge_model)
        if (judge_endpoint and judge_api_key)
        else None
    )
    if judge_cfg:
        logger.info("LLM-as-judge enabled: %s @ %s", judge_cfg.model, judge_cfg.endpoint)
    else:
        logger.info("LLM-as-judge disabled (no --judge-endpoint / JUDGE_ENDPOINT set)")

    # --rerun-judge: re-judge stored responses, skip agent calls entirely
    if hasattr(args, "rerun_judge") and args.rerun_judge:
        rerun_path = Path(args.rerun_judge)
        if not rerun_path.exists():
            parser.error(f"--rerun-judge file not found: {rerun_path}")
        if not judge_cfg:
            parser.error("--rerun-judge requires judge credentials (JUDGE_ENDPOINT + JUDGE_API_KEY)")
        prior = json.loads(rerun_path.read_text(encoding="utf-8"))
        eval_output = rerun_judge(prior, judge_cfg, verbose=args.verbose)
        print_report(eval_output)
        if not args.no_save:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            result_path = args.output_dir / f"eval_{ts}.json"
            result_path.write_text(
                json.dumps(eval_output, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            logger.info("Results saved → %s", result_path)
            print(f"\n  Results → {result_path}")
        return

    # Run
    eval_output = run_evaluation(
        golden=golden,
        endpoint_url=endpoint_url,
        client_id=client_id,
        client_secret=client_secret,
        mode=mode,
        agent_api_key=agent_api_key,
        agent_model=agent_model,
        categories=categories,
        request_delay=args.delay,
        timeout=args.timeout,
        dry_run=args.dry_run,
        verbose=args.verbose,
        judge_cfg=judge_cfg,
    )

    print_report(eval_output)

    # Save
    if not args.dry_run and not args.no_save:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        result_path = args.output_dir / f"eval_{ts}.json"
        result_path.write_text(
            json.dumps(eval_output, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        logger.info("Results saved → %s", result_path)
        print(f"\n  Results → {result_path}")


if __name__ == "__main__":
    main()
