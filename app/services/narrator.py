"""
CarePulse AI - EXPLANATION NARRATOR
------------------------------------
THE LLM WRITES THE EXPLANATION. IT NEVER MAKES THE DECISION.

This is the same separation used in SahyogAI, where the EMI and APR maths
stayed in deterministic code and the LLM only put the result into plain
English. Applying the same pattern here, deliberately, is the point: it
shows a consistent position on where AI belongs, rather than a one-off choice.

THE CONTRACT, and it is strict:
  LLM INPUT   only the already-decided output of eligibility_rules.py -
              the verdict, the rule IDs that fired, the policy facts
  LLM OUTPUT  prose, nothing else

  The LLM never sees the raw lab values.
  The LLM never sees the model probabilities.
  The LLM cannot change a verdict, a score, or an ordering.
  If the LLM is unavailable, a deterministic template runs instead and the
  user sees the SAME decision, worded slightly more plainly.

WHY THIS MATTERS IN A BANK OR INSURER
An LLM that decides eligibility is unauditable and drifts between versions.
An LLM that only narrates a decision made by a numbered rule is a
presentation layer - if it fails, the decision is unaffected, and the worst
case is clumsy wording rather than a wrong outcome.

SUGGEST, NEVER REJECT
The system tells a user which products suit them and why. It never tells
anyone they are refused. Borderline cases go to a human underwriter.
"""

import os
import re

NARRATOR_VERSION = "2.0.0"

SYSTEM_PROMPT = """You explain insurance eligibility decisions that have ALREADY been made by a deterministic rules engine.

Your ONLY job is to put the given decision into plain, warm English for someone with no insurance knowledge.

Absolute constraints:
- NEVER change, question, or re-derive the decision. It is final.
- NEVER state or imply that someone is rejected, refused, denied, or ineligible for insurance. Say a plan "may not be the best fit" and that a human adviser will review.
- NEVER give medical advice or interpret health data. You have not been shown any.
- NEVER invent a number, a rule, or a policy feature that is not in the input.
- If a rule mentions a waiting period, explain what that means in one short sentence.
- Write 2 to 4 sentences. Second person. No bullet points, no headings, no markdown.

Return plain text only."""


def build_narration_input(entry):
    """
    THE SECURITY BOUNDARY. Whatever this function does not include, the LLM
    cannot see. Deliberately absent: lab values, model probabilities.
    """
    p = entry["policy"]
    return {
        "policy_name": p.get("policyName"),
        "insurer": p.get("insurer"),
        "suitability_score": entry.get("score"),
        "conditions_covered": entry.get("matched_diseases", []),
        "waiting_period_months": p.get("preExistingWaitingMonths"),
        "co_pay_percent": p.get("coPayPercent") or 0,
        "claim_settlement_ratio": p.get("claimSettlementRatio"),
        "max_cover": max(p.get("sumInsuredOptions") or [0]),
        "verdict": ("suitable" if entry["eligibility"]["eligible"]
                    else "needs_adviser_review"),
        "rules_that_fired": [
            {"id": f["rule_id"], "severity": f["severity"], "detail": f["detail"]}
            for f in entry["eligibility"]["findings"]
        ],
    }


def template_narration(data):
    """
    Deterministic fallback. Runs when the LLM is unavailable or disabled.
    The DECISION is identical either way - only the wording differs. That is
    the proof the LLM is not load-bearing.
    """
    parts = []

    if data["conditions_covered"]:
        parts.append(f"{data['policy_name']} from {data['insurer']} covers "
                     f"{', '.join(data['conditions_covered'])}.")
    else:
        parts.append(f"{data['policy_name']} from {data['insurer']}.")

    if data["waiting_period_months"] is not None:
        parts.append(f"Any condition you already have would be covered after "
                     f"{data['waiting_period_months']} months, which is the "
                     f"waiting period on this plan.")

    blockers = [r for r in data["rules_that_fired"]
                if r["severity"] == "disqualifying"]
    if blockers:
        parts.append(f"This one may not be the best fit - "
                     f"{blockers[0]['detail'][0].lower() + blockers[0]['detail'][1:]}. "
                     f"An adviser will look at your case before anything is decided.")
    elif data["claim_settlement_ratio"]:
        parts.append(f"The insurer settles {data['claim_settlement_ratio']}% of claims.")

    return " ".join(parts)


# Output guardrail. Even a constrained prompt can produce a bad sentence, so
# the output is checked before a user ever sees it.
FORBIDDEN = [
    re.compile(r"\b(rejected|denied|refused|ineligible|disqualified|not eligible)\b", re.I),
    re.compile(r"\byou (have|are suffering from|are diagnosed)\b", re.I),
    re.compile(r"\b(diagnos(is|ed)|prescrib|treatment plan|you should take)\b", re.I),
    re.compile(r"\bguarantee(d|s)?\b", re.I),
]


def passes_guardrails(text):
    if not text or len(text) > 700:
        return False
    return not any(rx.search(text) for rx in FORBIDDEN)


def _call_gemini(data):
    import json
    import urllib.request

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None

    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           f"gemini-1.5-flash:generateContent?key={key}")
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": json.dumps(data)}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 200},
    }).encode()

    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as r:
        out = json.loads(r.read())
    return out["candidates"][0]["content"]["parts"][0]["text"].strip()


def narrate(entry, use_llm=True):
    data = build_narration_input(entry)

    if not use_llm or not os.environ.get("GEMINI_API_KEY"):
        return {"text": template_narration(data), "source": "template"}

    try:
        text = _call_gemini(data)
        if text and passes_guardrails(text):
            return {"text": text, "source": "llm"}
        return {"text": template_narration(data), "source": "template_guardrail"}
    except Exception as e:
        print(f"[narrator] LLM unavailable, using template: {e}")
        return {"text": template_narration(data), "source": "template_fallback"}


def narrate_all(recommendations, use_llm=True):
    return [{**r, "explanation": narrate(r, use_llm)} for r in recommendations]
