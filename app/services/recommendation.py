"""
CarePulse AI - INSURANCE RECOMMENDATION ENGINE
-----------------------------------------------
THE BRIDGE FROM "you may have Diabetes" TO "consider this policy".

THE HARD PROBLEM NOBODY THINKS ABOUT
If the model says a user is at high risk of diabetes, the naive answer is
"recommend the policy with the best diabetes coverage". That advice is WRONG
and would mislead a real person, because of the PRE-EXISTING DISEASE WAITING
PERIOD.

Insurance covers unexpected events. If a condition already exists when you
buy the policy, insurers impose a waiting period - typically 24 to 48 months
- before that condition is payable. So for a user who ALREADY shows diabetic
markers, a plan with a 48-month wait is nearly useless, while a plan with a
24-month wait is genuinely better even if its headline coverage looks weaker.

That is why the waiting period carries 25 of the 100 points, second only to
coverage itself.

WHY RULE-BASED AND NOT AN ML RANKER
Two reasons, and both matter. First, we have no click or purchase data, so
there is nothing to train a learning-to-rank model on. Second, this is
financial advice - the user deserves to know exactly WHY a plan was
suggested. A transparent scorecard can be explained line by line. A neural
ranker cannot.
"""

from .eligibility_rules import build_context, evaluate_eligibility, RULES_VERSION
from . import store

WEIGHTS = {
    "coverage": 40,
    "waiting": 25,
    "claim_ratio": 15,
    "sum_insured": 10,
    "co_pay": 10,
}


def _waiting_score(months):
    """24 months or less earns full marks; 48 earns zero; linear between."""
    if months is None:
        return WEIGHTS["waiting"] * 0.5
    m = max(0, min(months, 48))
    return WEIGHTS["waiting"] * max(0.0, min(1.0, (48 - m) / 24))


def _claim_ratio_score(ratio):
    if ratio is None:
        return WEIGHTS["claim_ratio"] * 0.5
    # 85% is the market baseline, 98% is best in class
    return WEIGHTS["claim_ratio"] * max(0.0, min(1.0, (ratio - 85) / 13))


def _sum_insured_score(options, required):
    if not options:
        return WEIGHTS["sum_insured"] * 0.5
    best = max(options)
    if not required:
        return WEIGHTS["sum_insured"] * 0.7
    if best >= required * 2:
        return WEIGHTS["sum_insured"]
    if best >= required:
        return WEIGHTS["sum_insured"] * 0.7
    return WEIGHTS["sum_insured"] * 0.2


def _co_pay_score(co_pay):
    return WEIGHTS["co_pay"] * max(0.0, 1 - (co_pay or 0) / 30)


def recommend_policies(predictions, limit=5):
    # The learned model produced probabilities. From here on, every decision
    # is made by the deterministic rules in eligibility_rules.py.
    preview = build_context(predictions, 0)
    diseases = preview["flagged_diseases"]

    if not diseases:
        general = sorted(store.get_policies(),
                         key=lambda p: -(p.get("claimSettlementRatio") or 0))
        return {
            "basis": "general",
            "message": "No significant risk detected. These are strong all-round plans.",
            "flagged_diseases": [],
            "estimated_treatment_exposure_inr": 0,
            "recommendations": [
                {"policy": p, "score": None, "matched_diseases": [],
                 "excluded_diseases": [], "reasons": [],
                 "eligibility": {"eligible": True, "findings": []}}
                for p in general[:limit]
            ],
            "rules_version": RULES_VERSION,
        }

    # Estimated financial exposure = treatment cost of the flagged diseases
    costs = store.get_treatment_costs(diseases)
    required_cover = sum(
        (c.get("hospitalisationCostINR") or c.get("avgAnnualCostINR") or 0)
        for c in costs)

    ctx = build_context(predictions, required_cover)
    candidates = store.get_policies(diseases)

    scored = []
    for policy in candidates:
        reasons = []
        score = 0.0

        # ---- DETERMINISTIC ELIGIBILITY GATE (before any scoring) ---------
        eligibility = evaluate_eligibility(policy, ctx)

        # 1. Coverage match (40)
        covered = [d for d in diseases if d in policy.get("diseasesCovered", [])]
        score += WEIGHTS["coverage"] * (len(covered) / len(diseases))
        reasons.append(f"Covers {len(covered)} of your {len(diseases)} flagged conditions")

        # 2. Waiting period (25)
        months = policy.get("preExistingWaitingMonths")
        score += _waiting_score(months)
        suffix = " (among the shortest available)" if months and months <= 24 else ""
        reasons.append(f"Pre-existing disease waiting period: {months} months{suffix}")

        # 3. Claim settlement ratio (15)
        csr = policy.get("claimSettlementRatio")
        score += _claim_ratio_score(csr)
        if csr:
            reasons.append(f"Claim settlement ratio: {csr}%")

        # 4. Sum insured adequacy (10)
        score += _sum_insured_score(policy.get("sumInsuredOptions"), required_cover)

        # 5. Co-pay burden (10)
        cp = policy.get("coPayPercent") or 0
        score += _co_pay_score(cp)
        if cp:
            reasons.append(f"Co-pay of {cp}% applies on every claim")

        # 6. Hard penalty for explicit exclusion
        excluded = [d for d in diseases if d in policy.get("diseasesExcluded", [])]
        if excluded:
            score -= 30 * len(excluded)
            reasons.append(f"WARNING: explicitly excludes {', '.join(excluded)}")

        scored.append({
            "policy": policy,
            "score": round(max(0.0, min(100.0, score)), 1),
            "matched_diseases": covered,
            "excluded_diseases": excluded,
            "reasons": reasons,
            "eligibility": eligibility,
        })

    # Ineligible policies sort below every eligible one, regardless of score.
    # A deterministic rule outranks a learned score by design.
    scored.sort(key=lambda r: (not r["eligibility"]["eligible"], -r["score"]))

    return {
        "basis": "risk",
        "flagged_diseases": diseases,
        "estimated_treatment_exposure_inr": required_cover,
        "recommendations": scored[:limit],
        "rules_version": RULES_VERSION,
        "decision_model": "Model estimates risk; deterministic rules decide eligibility.",
        "note": ("Recommendations weight the pre-existing disease waiting period "
                 "heavily, because a condition you already show markers for is "
                 "not payable until that period is complete."),
    }
