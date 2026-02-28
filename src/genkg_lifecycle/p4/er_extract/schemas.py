"""Extraction schemas for the 12 content classification categories.

Each schema defines the JSON fields the LLM must return for that category.
Used by prompts.py to build schema-constrained extraction prompts.
"""

CATEGORIES = [
    "ReferenceRange",
    "DosageInstruction",
    "DiagnosticCriteria",
    "RiskFactor",
    "ClinicalProcedure",
    "FrequencyRecommendation",
    "EligibilityCriteria",
    "FundingEntitlement",
    "EmergencyProtocol",
    "ContactResource",
    "DefinitionExplanation",
    "TableData",
]

EXTRACTION_SCHEMAS: dict[str, dict] = {
    "ReferenceRange": {
        "description": "Numeric thresholds, targets, or recommended ranges tied to clinical measurements.",
        "fields": {
            "measurement": {
                "type": "string",
                "required": True,
                "description": "What is being measured (e.g. HbA1c, blood glucose, eGFR)",
            },
            "population": {
                "type": "string",
                "required": False,
                "description": "Target population or context (e.g. adults with type 1 diabetes)",
            },
            "lower": {
                "type": "string",
                "required": False,
                "description": "Lower bound of the range (as stated in source)",
            },
            "upper": {
                "type": "string",
                "required": False,
                "description": "Upper bound of the range (as stated in source)",
            },
            "unit": {
                "type": "string",
                "required": False,
                "description": "Unit of measurement (e.g. mmol/L, %, mL/min)",
            },
            "direction": {
                "type": "string",
                "required": False,
                "description": "One of: below, above, between, at_or_below, at_or_above",
            },
            "severity": {
                "type": "string",
                "required": False,
                "description": "One of: normal, target, caution, critical, diagnostic",
            },
            "qualifier": {
                "type": "string",
                "required": False,
                "description": "Any qualifying statement (e.g. 'general target', 'individualised')",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "DosageInstruction": {
        "description": "Prescribed medication amounts, frequency, or administration guidance.",
        "fields": {
            "medication": {
                "type": "string",
                "required": True,
                "description": "Medication or substance name",
            },
            "dose_value": {
                "type": "string",
                "required": False,
                "description": "Dose amount as stated",
            },
            "dose_unit": {
                "type": "string",
                "required": False,
                "description": "Unit of dose (e.g. mg, units, mL)",
            },
            "frequency": {
                "type": "string",
                "required": False,
                "description": "How often (e.g. twice daily, every 4 hours)",
            },
            "route": {
                "type": "string",
                "required": False,
                "description": "Route of administration (e.g. subcutaneous, oral)",
            },
            "condition": {
                "type": "string",
                "required": False,
                "description": "Condition this dosage applies to",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "DiagnosticCriteria": {
        "description": "Conditions that must be met to confirm a diagnosis or classification.",
        "fields": {
            "condition": {
                "type": "string",
                "required": True,
                "description": "The condition being diagnosed",
            },
            "criteria_type": {
                "type": "string",
                "required": False,
                "description": "One of: confirmatory, screening, provisional, classification",
            },
            "criterion": {
                "type": "string",
                "required": True,
                "description": "The specific diagnostic criterion",
            },
            "threshold": {
                "type": "string",
                "required": False,
                "description": "Numeric threshold if applicable (e.g. BGL > 15 mmol/L)",
            },
            "method": {
                "type": "string",
                "required": False,
                "description": "Test or method used",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "RiskFactor": {
        "description": "Conditions, behaviours, or attributes increasing likelihood of health outcomes.",
        "fields": {
            "factor": {
                "type": "string",
                "required": True,
                "description": "The risk factor",
            },
            "associated_condition": {
                "type": "string",
                "required": True,
                "description": "The condition this factor increases risk for",
            },
            "risk_level": {
                "type": "string",
                "required": False,
                "description": "One of: high, moderate, low, unspecified",
            },
            "modifiable": {
                "type": "boolean",
                "required": False,
                "description": "Whether the risk factor can be modified",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "ClinicalProcedure": {
        "description": "Step-by-step processes for performing tests, assessments, or interventions.",
        "fields": {
            "procedure_name": {
                "type": "string",
                "required": True,
                "description": "Name of the procedure or test",
            },
            "steps": {
                "type": "list[string]",
                "required": False,
                "description": "Ordered steps if described",
            },
            "frequency": {
                "type": "string",
                "required": False,
                "description": "How often the procedure should be performed",
            },
            "who_performs": {
                "type": "string",
                "required": False,
                "description": "Who should perform this (e.g. patient, GP, endocrinologist)",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "FrequencyRecommendation": {
        "description": "How often a test, review, or action should occur.",
        "fields": {
            "activity": {
                "type": "string",
                "required": True,
                "description": "The activity or test",
            },
            "frequency": {
                "type": "string",
                "required": True,
                "description": "How often (e.g. every 3 months, at least 4 times daily)",
            },
            "population": {
                "type": "string",
                "required": False,
                "description": "Who this applies to",
            },
            "condition_for_increase": {
                "type": "string",
                "required": False,
                "description": "When frequency should increase",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "EligibilityCriteria": {
        "description": "Rules determining whether a person qualifies for services or funding.",
        "fields": {
            "program": {
                "type": "string",
                "required": True,
                "description": "Program or scheme name (e.g. NDSS, NDIS)",
            },
            "criteria_type": {
                "type": "string",
                "required": False,
                "description": "One of: inclusion, exclusion, prerequisite, ongoing",
            },
            "conditions": {
                "type": "list[string]",
                "required": True,
                "description": "List of qualifying conditions or requirements",
            },
            "evidence_required": {
                "type": "list[string]",
                "required": False,
                "description": "Documentation or evidence needed",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "FundingEntitlement": {
        "description": "Specific supports, items, or services that can be funded under a program.",
        "fields": {
            "program": {
                "type": "string",
                "required": True,
                "description": "Funding program (e.g. NDSS, NDIS, Medicare)",
            },
            "support_item": {
                "type": "string",
                "required": True,
                "description": "What is funded or provided",
            },
            "amount_or_cap": {
                "type": "string",
                "required": False,
                "description": "Funding amount or quantity limit",
            },
            "conditions": {
                "type": "string",
                "required": False,
                "description": "Conditions for accessing the entitlement",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "EmergencyProtocol": {
        "description": "Action sequences for responding to acute safety events.",
        "fields": {
            "trigger_condition": {
                "type": "string",
                "required": True,
                "description": "What triggers this emergency protocol",
            },
            "severity": {
                "type": "string",
                "required": True,
                "description": "One of: mild, moderate, severe, life_threatening",
            },
            "immediate_actions": {
                "type": "list[string]",
                "required": True,
                "description": "Actions to take immediately",
            },
            "escalation_path": {
                "type": "string",
                "required": False,
                "description": "When and how to escalate (e.g. call 000)",
            },
            "do_not": {
                "type": "list[string]",
                "required": False,
                "description": "Things to avoid doing",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "ContactResource": {
        "description": "Helplines, service providers, or support organisations with contact details.",
        "fields": {
            "organisation": {
                "type": "string",
                "required": True,
                "description": "Name of organisation or service",
            },
            "service_type": {
                "type": "string",
                "required": False,
                "description": "Type of service (e.g. helpline, clinic, program)",
            },
            "phone": {
                "type": "string",
                "required": False,
                "description": "Phone number",
            },
            "url": {
                "type": "string",
                "required": False,
                "description": "Website URL",
            },
            "hours": {
                "type": "string",
                "required": False,
                "description": "Operating hours",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "DefinitionExplanation": {
        "description": "Formal or plain-language definitions of clinical terms, conditions, or concepts.",
        "fields": {
            "term": {
                "type": "string",
                "required": True,
                "description": "The term being defined",
            },
            "definition": {
                "type": "string",
                "required": True,
                "description": "The definition or explanation",
            },
            "context": {
                "type": "string",
                "required": False,
                "description": "Context in which this definition applies",
            },
            "synonyms": {
                "type": "list[string]",
                "required": False,
                "description": "Alternative names or abbreviations",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
    "TableData": {
        "description": "Structured data originally presented in tabular form.",
        "fields": {
            "table_subject": {
                "type": "string",
                "required": True,
                "description": "What the table is about",
            },
            "column_headers": {
                "type": "list[string]",
                "required": False,
                "description": "Column header names",
            },
            "source_classifications": {
                "type": "list[string]",
                "required": False,
                "description": "Which other categories the table data falls into",
            },
            "verbatim_text": {
                "type": "string",
                "required": True,
                "description": "Exact sentence(s) from the source text",
            },
        },
    },
}
