"""
CarePulse AI - Insurance Document Structuring (Gemini / LLM layer)
------------------------------------------------------------------
WHY AN LLM HERE, WHEN REGEX WAS ENOUGH FOR LAB REPORTS?

Lab reports are semi-structured: "TestName  Value  Unit  Range", repeated.
A regex handles that perfectly, runs in milliseconds, costs nothing, and is
100% deterministic.

Insurance policy wordings are the opposite. The same fact is written a
different way by every insurer, buried in prose:

  Insurer A: "Pre-existing diseases are covered after 36 months of continuous
              coverage."
  Insurer B: "PED waiting period: 3 years."
  Insurer C: "Any ailment declared at proposal stage shall become payable
              only upon completion of thirty-six months."

All three mean waiting_period_months = 36. No regex survives that. This is a
SEMANTIC extraction problem, which is exactly what an LLM is good at.

THE ENGINEERING RULE:
  Structured, repetitive text  -> Regex   (fast, free, deterministic)
  Free-form natural language   -> LLM     (flexible, costs money, needs validation)

Choosing the right tool per problem - and being able to justify it - is the
point. Using an LLM for the lab report would be slower, costlier, and could
hallucinate a haemoglobin value, which is unacceptable in healthcare.

SAFETY: the LLM output is validated against a strict schema before it is
allowed anywhere near the database. An LLM can hallucinate; the validator
is what stops a hallucination becoming a stored fact.

Usage:
    export GEMINI_API_KEY=...
    python structure_insurance.py policy.pdf
"""

import sys
import os
import json
import re

PROMPT = """You are an insurance document parser. Read the policy wording below
and return ONLY a JSON object. No markdown, no backticks, no explanation.

Use exactly this schema. If a field is not stated in the document, use null.
Never guess or invent a value.

{
  "policy_name": string,
  "insurer": string,
  "plan_type": "Individual" | "Family Floater" | "Senior Citizen" | "Critical Illness" | null,
  "sum_insured_options": [number],
  "annual_premium_range": {"min": number, "max": number},
  "pre_existing_disease_waiting_months": number,
  "initial_waiting_period_days": number,
  "specific_disease_waiting_months": number,
  "room_rent_limit": string,
  "copay_percent": number,
  "no_claim_bonus_percent": number,
  "day_care_procedures_covered": number,
  "diseases_covered": [string],
  "diseases_excluded": [string],
  "maternity_covered": boolean,
  "opd_covered": boolean,
  "pre_hospitalisation_days": number,
  "post_hospitalisation_days": number,
  "network_hospitals": number,
  "claim_settlement_ratio": number
}

POLICY DOCUMENT:
---
{document_text}
---
"""

# Every field the database contract requires, with its expected python type
SCHEMA = {
    "policy_name": str,
    "insurer": str,
    "plan_type": (str, type(None)),
    "sum_insured_options": list,
    "pre_existing_disease_waiting_months": (int, float, type(None)),
    "initial_waiting_period_days": (int, float, type(None)),
    "diseases_covered": list,
    "diseases_excluded": list,
}


def read_pdf_text(path):
    import fitz
    doc = fitz.open(path)
    text = "\n".join(p.get_text("text") for p in doc)
    doc.close()
    return text


def call_gemini(document_text):
    """
    Calls Gemini. Kept in one small function so it can be swapped for any
    other LLM provider without touching the rest of the pipeline.
    """
    import google.generativeai as genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")

    prompt = PROMPT.replace("{document_text}", document_text[:30000])
    response = model.generate_content(
        prompt,
        generation_config={
            "temperature": 0.0,        # deterministic - we want extraction, not creativity
            "response_mime_type": "application/json",
        },
    )
    return response.text


def clean_json(raw):
    """LLMs sometimes wrap JSON in markdown fences despite instructions."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?", "", raw)
    raw = re.sub(r"```$", "", raw)
    return raw.strip()


def validate(obj):
    """
    The guard rail. Nothing reaches MongoDB without passing this.
    Returns (is_valid, list_of_errors).
    """
    errors = []
    for field, expected in SCHEMA.items():
        if field not in obj:
            errors.append(f"missing field: {field}")
            continue
        if not isinstance(obj[field], expected):
            errors.append(f"{field}: expected {expected}, got {type(obj[field])}")

    # Business-rule sanity checks - catches plausible-looking hallucinations
    ped = obj.get("pre_existing_disease_waiting_months")
    if isinstance(ped, (int, float)) and not (0 <= ped <= 72):
        errors.append(f"pre_existing_disease_waiting_months out of range: {ped}")

    csr = obj.get("claim_settlement_ratio")
    if isinstance(csr, (int, float)) and not (0 <= csr <= 100):
        errors.append(f"claim_settlement_ratio out of range: {csr}")

    if isinstance(obj.get("diseases_covered"), list) and \
       isinstance(obj.get("diseases_excluded"), list):
        overlap = set(obj["diseases_covered"]) & set(obj["diseases_excluded"])
        if overlap:
            errors.append(f"disease both covered and excluded: {sorted(overlap)}")

    return len(errors) == 0, errors


def structure(pdf_path):
    text = read_pdf_text(pdf_path)
    raw = call_gemini(text)
    obj = json.loads(clean_json(raw))
    ok, errors = validate(obj)
    return {
        "success": ok,
        "validation_errors": errors,
        "policy": obj if ok else None,
        "needs_manual_review": not ok,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "error": "No PDF path supplied"}))
        sys.exit(1)
    try:
        print(json.dumps(structure(sys.argv[1]), indent=2))
    except Exception as e:
        print(json.dumps({"success": False, "error": str(e)}))
        sys.exit(1)
