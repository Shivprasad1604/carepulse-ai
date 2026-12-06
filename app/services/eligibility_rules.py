"""
CarePulse AI - DETERMINISTIC ELIGIBILITY RULES
-----------------------------------------------
THE ARCHITECTURAL PRINCIPLE THIS FILE ENFORCES:

        ML ESTIMATES.  RULES DECIDE.

The Random Forest produces a risk *estimate* - a probability learned from
patterns across 38 interacting lab values that nobody could write down by
hand. That is genuinely a learning problem.

But what we DO with that estimate - whether a policy is shown, whether a
warning is raised, whether a plan is disqualified - is decided here, by
hand-written rules that are deterministic, versioned and auditable.

WHY THE SPLIT MATTERS
  Auditable  Every decision traces to a numbered rule. "Why was this plan
             excluded for me?" is answered with a RULE ID, not "the model
             felt that way".
  Consistent Same inputs, same decision, always. A retrained model must
             never silently change who is eligible for what.
  Safe       A model drifts when retrained. A rule does not. Customer-facing
             financial decisions should not move because someone re-ran a
             training script.
  Regulable  Insurance is regulated. "The model decided" is not an acceptable
             answer to a regulator. A rule table is.

There is exactly ONE place a model probability crosses into this layer:
PRE_EXISTING_THRESHOLD. It is a single named constant a human chose and a
reviewer can change. Everything downstream of it is deterministic.
"""

from dataclasses import dataclass
from typing import Callable, Optional

RULES_VERSION = "2.0.0"

# Deterministic cut-offs applied to the model's probability.
# The model does not choose these - a human did, and they are reviewable.
RISK_BANDS = [
    ("BAND-01", 0.75, "Critical"),
    ("BAND-02", 0.55, "High"),
    ("BAND-03", 0.35, "Moderate"),
    ("BAND-04", 0.00, "Low"),
]

DISPLAY_THRESHOLD = 0.30        # below this, nothing is shown to the user
PRE_EXISTING_THRESHOLD = 0.55   # above this, treat as likely pre-existing


def band_for(probability: float):
    for rule_id, minimum, band in RISK_BANDS:
        if probability >= minimum:
            return rule_id, band
    return "BAND-04", "Low"


def apply_display_rules(conditions):
    """RULE SET A - which predictions are surfaced at all."""
    out = []
    for c in conditions:
        if c["probability"] < DISPLAY_THRESHOLD or c["disease"] == "Healthy":
            continue
        rule_id, band = band_for(c["probability"])
        out.append({**c, "risk_band": band, "band_rule_id": rule_id})
    return out


@dataclass
class Rule:
    id: str
    description: str
    severity: str          # disqualifying | warning | advisory
    evaluate: Callable     # (policy, ctx) -> Optional[str]  (the detail)


def _r01(policy, ctx):
    hit = [d for d in ctx["likely_pre_existing"]
           if d in policy.get("diseasesExcluded", [])]
    return f"Explicitly excludes {', '.join(hit)}" if hit else None


def _r02(policy, ctx):
    if not ctx["likely_pre_existing"]:
        return None
    months = policy.get("preExistingWaitingMonths")
    if months is not None and months > 36:
        return (f"{months}-month waiting period means "
                f"{', '.join(ctx['likely_pre_existing'])} would not be payable "
                f"for over three years")
    return None


def _r03(policy, ctx):
    if not ctx["required_cover"]:
        return None
    best = max(policy.get("sumInsuredOptions") or [0])
    if best < ctx["required_cover"]:
        return (f"Maximum cover of Rs {best:,} is below the estimated "
                f"Rs {ctx['required_cover']:,} exposure")
    return None


def _r04(policy, ctx):
    cp = policy.get("coPayPercent") or 0
    return f"{cp}% co-pay on every claim" if cp >= 20 else None


def _r05(policy, ctx):
    csr = policy.get("claimSettlementRatio")
    if csr is not None and csr < 90:
        return (f"Claim settlement ratio of {csr}% is below the 90% "
                f"market baseline")
    return None


def _r06(policy, ctx):
    if not ctx["flagged_diseases"]:
        return None
    covered = [d for d in ctx["flagged_diseases"]
               if d in policy.get("diseasesCovered", [])]
    return "Covers none of your flagged conditions" if not covered else None


ELIGIBILITY_RULES = [
    Rule("ELIG-01", "Policy explicitly excludes a condition the user is likely to have",
         "disqualifying", _r01),
    Rule("ELIG-02", "Waiting period exceeds 36 months for a likely pre-existing condition",
         "warning", _r02),
    Rule("ELIG-03", "Maximum sum insured is below the estimated treatment cost",
         "warning", _r03),
    Rule("ELIG-04", "Co-payment of 20% or more applies to every claim",
         "advisory", _r04),
    Rule("ELIG-05", "Claim settlement ratio below the 90% market baseline",
         "advisory", _r05),
    Rule("ELIG-06", "Policy covers none of the flagged conditions",
         "disqualifying", _r06),
]


def build_context(conditions, required_cover=0):
    """
    Build the deterministic context the rules operate on.
    This is the ONLY point where a model probability crosses into the rules
    layer, and it does so through one explicit, documented threshold.
    """
    displayed = apply_display_rules(conditions)
    return {
        "flagged_diseases": [c["disease"] for c in displayed],
        "likely_pre_existing": [c["disease"] for c in displayed
                                if c["probability"] >= PRE_EXISTING_THRESHOLD],
        "required_cover": required_cover or 0,
    }


def evaluate_eligibility(policy, ctx):
    """Run every rule against one policy. Returns a full audit trail."""
    findings = []
    for rule in ELIGIBILITY_RULES:
        detail = rule.evaluate(policy, ctx)
        if detail:
            findings.append({
                "rule_id": rule.id,
                "severity": rule.severity,
                "description": rule.description,
                "detail": detail,
            })

    disqualifying = [f for f in findings if f["severity"] == "disqualifying"]
    warnings = [f for f in findings if f["severity"] == "warning"]

    return {
        "eligible": len(disqualifying) == 0,
        "findings": findings,
        "disqualifying_count": len(disqualifying),
        "warning_count": len(warnings),
        "rules_version": RULES_VERSION,
        "rules_evaluated": len(ELIGIBILITY_RULES),
    }
