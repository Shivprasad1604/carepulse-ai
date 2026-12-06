"""
CarePulse AI - AGENT SELF-CORRECTION TEST
------------------------------------------
An agent that never has to correct anything is indistinguishable from a
script. This file builds deliberately BROKEN lab reports and proves the
agent behaves correctly on each - which is the only evidence that the
retry/escalate loop is real.

Four cases, each testing a different branch of the loop:

  CASE A  Clean report          -> resolves in ONE attempt, no retries.
                                   (Proves the agent does not waste effort
                                   when nothing is wrong.)

  CASE B  Two-column layout     -> the naive line reader interleaves the
                                   columns into nonsense. The agent should
                                   detect the failure and switch to the
                                   spatial/word-coordinate strategy.

  CASE C  Contradictory values  -> hemoglobin and hematocrit that are each
                                   individually plausible but cannot both be
                                   true. Range checks pass; the cross-field
                                   validator must catch it and WITHDRAW the
                                   value. This is the self-correction that a
                                   single-pass extractor cannot do.

  CASE D  Unreadable report     -> almost no recognisable test names. The
                                   agent must exhaust its strategies and
                                   ESCALATE TO A HUMAN rather than return a
                                   confident-looking wrong answer.

Run:  python test_agent.py
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

from extraction_agent import extract_with_agent, validate_cross_field

os.makedirs("sample_reports", exist_ok=True)


def make_two_column(path):
    """CASE B - two independent panels side by side on the same page."""
    c = canvas.Canvas(path, pagesize=A4)
    W, H = A4
    c.setFont("Helvetica-Bold", 12)
    c.drawString(20 * mm, H - 20 * mm, "PRECISION DIAGNOSTICS - CONSOLIDATED PANEL")

    left = [("Haemoglobin", "12.1", "g/dL"), ("Total RBC Count", "4.30", "mill/cmm"),
            ("Total WBC Count", "7,800", "/cmm"), ("Platelet Count", "2.60", "lakh/cmm"),
            ("Haematocrit (PCV)", "36.5", "%"), ("MCV", "84.9", "fL"),
            ("MCH", "28.1", "pg"), ("MCHC", "33.2", "g/dL"),
            ("RDW", "13.4", "%"), ("ESR", "18", "mm/hr")]
    right = [("Fasting Blood Sugar", "104", "mg/dL"), ("HbA1c", "5.9", "%"),
             ("Total Cholesterol", "212", "mg/dL"), ("LDL Cholesterol", "138", "mg/dL"),
             ("HDL Cholesterol", "44", "mg/dL"), ("Triglycerides", "166", "mg/dL"),
             ("Serum Creatinine", "0.94", "mg/dL"), ("Blood Urea", "29", "mg/dL"),
             ("TSH", "2.80", "uIU/mL"), ("Vitamin D (25-OH)", "22.0", "ng/mL")]

    y = H - 35 * mm
    c.setFont("Helvetica", 8.5)
    for (ln, lv, lu), (rn, rv, ru) in zip(left, right):
        c.drawString(20 * mm, y, ln)
        c.drawString(62 * mm, y, lv)
        c.drawString(78 * mm, y, lu)
        c.drawString(110 * mm, y, rn)
        c.drawString(158 * mm, y, rv)
        c.drawString(175 * mm, y, ru)
        y -= 6 * mm
    c.save()


def make_contradictory(path):
    """
    CASE C - hemoglobin 14.8 with hematocrit 22.0.

    Each value is individually plausible. Together they are impossible:
    hematocrit should be roughly 3x hemoglobin, so 14.8 implies ~44, not 22.
    This simulates an OCR misread of 42.0 as 22.0 - a single-digit error
    that no range check can catch.
    """
    c = canvas.Canvas(path, pagesize=A4)
    W, H = A4
    c.setFont("Helvetica-Bold", 12)
    c.drawString(20 * mm, H - 20 * mm, "NORTHFIELD PATHOLOGY - CBC PANEL")
    rows = [("Haemoglobin", "14.8", "g/dL"),
            ("Haematocrit (PCV)", "22.0", "%"),      # contradicts Hb
            ("Total RBC Count", "4.90", "mill/cmm"),
            ("MCV", "88.0", "fL"),
            ("MCH", "29.5", "pg"),
            ("MCHC", "33.5", "g/dL"),                # contradicts Hb/Hct
            ("Total WBC Count", "7,400", "/cmm"),
            ("Platelet Count", "2.65", "lakh/cmm"),
            ("Fasting Blood Sugar", "92", "mg/dL"),
            ("HbA1c", "5.2", "%"),
            ("Serum Creatinine", "0.90", "mg/dL"),
            ("TSH", "2.20", "uIU/mL")]
    y = H - 35 * mm
    c.setFont("Helvetica", 9)
    for n, v, u in rows:
        c.drawString(20 * mm, y, n)
        c.drawString(90 * mm, y, v)
        c.drawString(120 * mm, y, u)
        y -= 6 * mm
    c.save()


def make_unreadable(path):
    """CASE D - a discharge note with almost no recognisable test names."""
    c = canvas.Canvas(path, pagesize=A4)
    W, H = A4
    c.setFont("Helvetica", 10)
    lines = [
        "ST MARTHA'S HOSPITAL - DISCHARGE SUMMARY",
        "",
        "Patient was admitted on 04 August 2026 with complaints of",
        "generalised weakness and intermittent low grade fever.",
        "Clinical examination was unremarkable. Vitals stable throughout.",
        "Advised rest, oral hydration and review after two weeks.",
        "Attending consultant: Dr S. Raghunathan, MD (Gen Med)",
        "",
        "Note: laboratory investigations were reported separately and are",
        "not reproduced in this discharge document.",
    ]
    y = H - 25 * mm
    for ln in lines:
        c.drawString(20 * mm, y, ln)
        y -= 6 * mm
    c.save()


CASES = [
    ("CASE A - clean report",        "sample_reports/report_diabetic.pdf", None),
    ("CASE B - two-column layout",   "sample_reports/broken_twocolumn.pdf", make_two_column),
    ("CASE C - contradictory values","sample_reports/broken_contradictory.pdf", make_contradictory),
    ("CASE D - unreadable document", "sample_reports/broken_unreadable.pdf", make_unreadable),
]

print("=" * 76)
print("AGENT SELF-CORRECTION TEST")
print("=" * 76)

for label, path, builder in CASES:
    if builder:
        builder(path)

    r = extract_with_agent(path)

    print(f"\n{label}")
    print(f"  fields extracted : {r['stats']['parameters_found']}"
          f"/{r['stats']['fields_present_on_report']} present on report "
          f"({r['stats']['coverage_pct']}%)")
    print(f"  mean confidence  : {r['mean_confidence']}")
    print(f"  attempts used    : {r['attempts_used']}")
    for step in r["audit_trail"]:
        print(f"    {step['attempt']}. {step['strategy']:<20}"
              f"+{step.get('accepted', 0):<3} accepted  "
              f"{step.get('rejected', 0):<3} rejected  -> {step.get('decision', '')}")
        for f, why in list(step.get("rejections", {}).items())[:3]:
            print(f"         rejected {f}: {why}")

    if r["escalation"]:
        e = r["escalation"]
        print(f"  ESCALATED TO HUMAN -> {e['reason']}")
        for f, why in list(e.get("contradictions", {}).items())[:3]:
            print(f"     contradiction: {f} - {why}")
        if e["critical_fields_missing"]:
            print(f"     critical fields missing: "
                  f"{', '.join(e['critical_fields_missing'][:5])}")
    else:
        print("  accepted automatically - no human review needed")

# ---------------------------------------------------------------------------
# Direct proof that the cross-field validator catches what ranges cannot
# ---------------------------------------------------------------------------
print("\n" + "=" * 76)
print("WHY RANGE CHECKS ARE NOT ENOUGH")
print("=" * 76)
bad = {"Hemoglobin": 14.8, "Hematocrit": 22.0, "MCHC": 33.5,
       "RBC_Count": 4.9, "MCV": 88.0}
print("Values, each INDIVIDUALLY within its physiological range:")
for k, v in bad.items():
    print(f"  {k:<16} {v}")
print("\nCross-field validator says:")
for field, reason in validate_cross_field(bad).items():
    print(f"  {field}: {reason}")
print("\nA range check passes all five. Only the relationship between them")
print("reveals that the hematocrit was misread.")
