"""
CarePulse AI - SELF-CORRECTING EXTRACTION AGENT
------------------------------------------------
This is the file that makes the extraction layer agentic rather than a script.

THE PROBLEM IT SOLVES
The original extract_report.py is a single pass. If the regex grabbed the
reference range instead of the result, or OCR read "1.05" as "105", that bad
value flows silently into the model. The risk score is then computed on
garbage and NOBODY KNOWS. In a medical context that is the worst possible
failure mode: confident and wrong.

WHAT MAKES THIS AGENTIC (and be precise about this in interview)
A script executes a fixed sequence. An agent OBSERVES its own output,
JUDGES whether it is good enough, and CHOOSES what to do next. This file
runs a sense-plan-act loop:

    ┌──────────────────────────────────────────────┐
    │  EXTRACT with current strategy               │
    │      ↓                                       │
    │  VALIDATE  (range + cross-field + confidence)│
    │      ↓                                       │
    │  Any field failing?  ──no──▶ DONE            │
    │      │ yes                                   │
    │      ↓                                       │
    │  Strategies left?  ──no──▶ ESCALATE to human │
    │      │ yes                                   │
    │      ↓                                       │
    │  SELECT next strategy for THOSE fields only  │
    │      └──────────────── loop ─────────────────┘
    └──────────────────────────────────────────────┘

The loop decides which strategy to try and which fields to re-read, based on
what it observed. That decision is not in a fixed script - it depends on the
document.

THE ESCALATION PRINCIPLE
The agent is allowed to retry. It is NOT allowed to guess. When it exhausts
its strategies it stops and hands the case to a human WITH AN AUDIT TRAIL:
which field failed, what each attempt returned, and why each was rejected.
An agent that silently gives up and returns a bad number is worse than no
agent at all.
"""

import re
import json
import sys
import os

try:
    import fitz
except ImportError:
    fitz = None

from extract_report import (TEST_PATTERNS, SANITY_RANGE, NUMBER,
                            parse_parameters, _normalise_unit)


# ===========================================================================
# 1. VALIDATORS - how the agent judges its own output
# ===========================================================================

# Fields where a wrong value is most dangerous, because a single number
# drives a diagnosis. These get the strictest scrutiny.
CRITICAL_FIELDS = {
    "HbA1C", "Blood_Glucose_Fasting", "Creatinine", "Hemoglobin",
    "Platelet_Count", "WBC_Count", "eGFR", "TSH",
}


def validate_range(feature, value):
    """Level 1: is the value physiologically possible at all?"""
    lo, hi = SANITY_RANGE.get(feature, (-1e12, 1e12))
    if not (lo <= value <= hi):
        return f"outside physiological range {lo}-{hi}"
    return None


def validate_cross_field(params):
    """
    Level 2: do the values agree with each other?

    This is the check a rules table cannot fake and a single-pass extractor
    never does. Blood chemistry is internally constrained - if hemoglobin
    and hematocrit disagree, one of them was misread, even though BOTH are
    individually plausible. That is exactly the error a range check misses.
    """
    issues = {}

    hb  = params.get("Hemoglobin")
    hct = params.get("Hematocrit")
    if hb and hct:
        # Rule of three: hematocrit is roughly 3x hemoglobin
        if not (2.6 <= hct / hb <= 3.5):
            issues["Hematocrit"] = (
                f"hematocrit {hct} inconsistent with hemoglobin {hb} "
                f"(ratio {hct/hb:.2f}, expected 2.6-3.5)")

    mchc = params.get("MCHC")
    if hb and hct and mchc:
        # MCHC = (Hb / Hct) * 100
        computed = (hb / hct) * 100
        if abs(computed - mchc) > 4:
            issues["MCHC"] = (
                f"MCHC {mchc} does not match computed {computed:.1f} from Hb/Hct")

    mcv = params.get("MCV")
    rbc = params.get("RBC_Count")
    if hct and rbc and mcv and rbc > 0:
        # MCV = (Hct / RBC) * 10
        computed = (hct / rbc) * 10
        if abs(computed - mcv) > 12:
            issues["MCV"] = (
                f"MCV {mcv} does not match computed {computed:.1f} from Hct/RBC")

    # Differential white cell percentages should not wildly exceed 100
    diff = [params.get(k) for k in
            ("Neutrophils_Pct", "Lymphocytes_Pct", "Eosinophils_Pct")]
    if all(v is not None for v in diff):
        total = sum(diff)
        if total > 105:
            issues["Neutrophils_Pct"] = (
                f"differential percentages sum to {total:.0f}%, exceeding 100%")

    # Glycemic coherence: HbA1c and fasting glucose should broadly agree.
    # Estimated average glucose = 28.7 * HbA1c - 46.7
    a1c = params.get("HbA1C")
    fbs = params.get("Blood_Glucose_Fasting")
    if a1c and fbs:
        eag = 28.7 * a1c - 46.7
        if abs(eag - fbs) > 90:
            issues["HbA1C"] = (
                f"HbA1c {a1c} implies average glucose ~{eag:.0f} but fasting "
                f"glucose read as {fbs}")

    # LDL should not exceed total cholesterol
    tc, ldl = params.get("Total_Cholesterol"), params.get("LDL")
    if tc and ldl and ldl > tc:
        issues["LDL"] = f"LDL {ldl} exceeds total cholesterol {tc}"

    # Fasting glucose should not exceed post-prandial by a wide margin
    ppbs = params.get("Blood_Glucose_PP")
    if fbs and ppbs and fbs > ppbs + 40:
        issues["Blood_Glucose_PP"] = (
            f"fasting glucose {fbs} exceeds post-prandial {ppbs}")

    return issues


def score_confidence(feature, value, line, pattern):
    """
    Level 3: how confident are we in this single reading?
    Confidence is earned by evidence, not assumed.
    """
    score = 0.5

    # A long, specific pattern match is stronger evidence than \\bhb\\b
    score += 0.2 if len(pattern) > 12 else (0.1 if len(pattern) > 6 else -0.1)

    # A unit on the same line strongly suggests we found a real result row
    if re.search(r"(mg/dL|g/dL|mmHg|U/L|ng/mL|pg/mL|uIU/mL|%|/cmm|fL|pg|mm/hr)",
                 line, re.I):
        score += 0.2

    # Sitting comfortably inside the plausible range is reassuring
    lo, hi = SANITY_RANGE.get(feature, (0, 1e12))
    span = hi - lo
    if span > 0 and lo + span * 0.02 <= value <= hi - span * 0.02:
        score += 0.1

    # A value that is exactly a round reference-range bound is suspicious -
    # it is the classic signature of having grabbed the range, not the result
    if float(value).is_integer() and value in (100, 140, 200, 40, 150, 130):
        score -= 0.15

    return max(0.0, min(1.0, score))


# ===========================================================================
# 2. STRATEGIES - what the agent can try, cheapest first
# ===========================================================================

def strategy_text_lines(doc, targets=None):
    """S1: default. Line-based parsing of the PDF text layer. Fast, free."""
    text = "\n".join(p.get_text("text") for p in doc)
    params, _ = parse_parameters(text)
    return params, text


def strategy_spatial_words(doc, targets=None):
    """
    S2: table-aware. Reads word bounding boxes and rebuilds rows by their
    Y coordinate. This fixes multi-column layouts where the naive line
    reader interleaves two columns into nonsense.
    """
    rows = {}
    for page in doc:
        for x0, y0, x1, y1, word, *_ in page.get_text("words"):
            key = round(y0 / 4)          # cluster words on the same baseline
            rows.setdefault(key, []).append((x0, word))
    lines = []
    for key in sorted(rows):
        words = [w for _, w in sorted(rows[key])]
        lines.append(" ".join(words))
    text = "\n".join(lines)
    params, _ = parse_parameters(text)
    return params, text


def strategy_relaxed_regex(doc, targets=None):
    """
    S3: targeted and permissive. Only for fields that are still missing.
    Allows the value to appear anywhere on the line, and searches a window
    of following lines - handles reports that wrap a result onto a new row.
    """
    text = "\n".join(p.get_text("text") for p in doc)
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    params = {}

    for feature in (targets or TEST_PATTERNS.keys()):
        for pat in TEST_PATTERNS[feature]:
            found = False
            for i, line in enumerate(lines):
                if not re.search(pat, line.lower()):
                    continue
                window = " ".join(lines[i:i + 3])   # this line plus two after
                tail = window[re.search(pat, window.lower()).end():]
                for num in re.finditer(NUMBER, tail):
                    try:
                        val = float(num.group(1).replace(",", ""))
                    except ValueError:
                        continue
                    val = _normalise_unit(feature, val, window)
                    if validate_range(feature, val) is None:
                        params[feature] = round(val, 3)
                        found = True
                        break
                if found:
                    break
            if found:
                break
    return params, text


def strategy_ocr(doc, targets=None, dpi=300):
    """
    S4/S5: rasterise and run OCR. Expensive, so it is the last resort and
    only runs when cheaper strategies have failed.
    """
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return {}, ""

    chunks = []
    for page in doc:
        # Memory matters here: an A4 page at 600 DPI is ~35 megapixels.
        # Pixels are wrapped directly instead of a PNG encode/decode round
        # trip (identical pixels, two fewer full-page copies), and the 600 DPI
        # pass renders greyscale up front - a third of the size of RGB and,
        # once binarised, pixel-identical to RGB -> greyscale (verified on
        # every sample report). Together this keeps OCR inside a 512MB host.
        if dpi >= 600:
            pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
            img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            del pix
            img = img.point(lambda x: 0 if x < 160 else 255)   # binarise
        else:
            pix = page.get_pixmap(dpi=dpi)
            mode = "RGBA" if pix.alpha else "RGB"
            img = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
            del pix

        # Tesseract's plain image_to_string reads a table COLUMN BY COLUMN:
        # every test name first, then every value. Names and values therefore
        # never end up on the same line and nothing can be paired.
        # image_to_data gives per-word bounding boxes, so rows are rebuilt by
        # Y coordinate - the same spatial trick S2 uses on the text layer.
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        rows = {}
        for i, word in enumerate(data["text"]):
            if not word.strip():
                continue
            if int(data["conf"][i]) < 30:      # discard low-confidence OCR words
                continue
            key = round(data["top"][i] / (dpi / 25))   # cluster on the baseline
            rows.setdefault(key, []).append((data["left"][i], word))

        lines = []
        for key in sorted(rows):
            lines.append(" ".join(w for _, w in sorted(rows[key])))
        chunks.append("\n".join(lines))

    text = "\n".join(chunks)
    params, _ = parse_parameters(text)
    return params, text


STRATEGIES = [
    ("S1_text_lines",     strategy_text_lines,   "cheap"),
    ("S2_spatial_words",  strategy_spatial_words, "cheap"),
    ("S3_relaxed_regex",  strategy_relaxed_regex, "cheap"),
    ("S4_ocr_300dpi",     strategy_ocr,          "expensive"),
    ("S5_ocr_600dpi_bin", lambda d, t=None: strategy_ocr(d, t, dpi=600), "expensive"),
]


# ===========================================================================
# 3. THE AGENT LOOP
# ===========================================================================

MIN_CONFIDENCE = 0.55
MIN_FIELDS_REQUIRED = 5


def extract_with_agent(pdf_path, max_attempts=5, verbose=False):
    if fitz is None:
        raise RuntimeError("PyMuPDF not installed")

    doc = fitz.open(pdf_path)

    accepted = {}            # feature -> value we are confident in
    confidence = {}
    trail = []               # full audit trail of every attempt
    persistent_failures = {} # feature -> why, ACCUMULATED across all attempts
    contradictions = {}      # cross-field failures, tracked separately
    seen_in_document = set() # features whose NAME appears in the document
    last_contradiction_sig = None

    def note_present(text):
        """
        A field that is simply not on this report is NOT an extraction
        failure. Only fields whose name actually appears in the document
        can be said to have failed. Without this distinction the agent
        chases 18 tests that were never ordered.
        """
        low = text.lower()
        for feature, patterns in TEST_PATTERNS.items():
            if any(re.search(pat, low) for pat in patterns):
                seen_in_document.add(feature)

    for attempt, (name, fn, cost) in enumerate(STRATEGIES[:max_attempts], start=1):
        # DECIDE what this attempt should target. Early attempts read the
        # whole document; later ones target only what is still missing.
        missing = [f for f in (seen_in_document or TEST_PATTERNS)
                   if f not in accepted]
        if attempt > 1 and not missing:
            break

        step = {"attempt": attempt, "strategy": name, "cost": cost,
                "targeted_fields": len(missing)}

        try:
            params, text = fn(doc, missing if attempt >= 3 else None)
        except Exception as e:
            step["error"] = str(e)[:200]
            trail.append(step)
            continue

        note_present(text)

        # ---- OBSERVE: judge every candidate value -------------------------
        newly_accepted, rejected = {}, {}
        lines = {l.strip().lower(): l for l in text.split("\n") if l.strip()}

        for feature, value in params.items():
            if feature in accepted:
                continue

            reason = validate_range(feature, value)
            if reason:
                rejected[feature] = reason
                continue

            # find the source line so confidence can inspect its context
            src = ""
            for low, orig in lines.items():
                if any(re.search(p, low) for p in TEST_PATTERNS[feature]):
                    src = orig
                    break
            best_pat = max(TEST_PATTERNS[feature], key=len)
            conf = score_confidence(feature, value, src, best_pat)

            threshold = MIN_CONFIDENCE + (0.1 if feature in CRITICAL_FIELDS else 0)
            if conf < threshold:
                rejected[feature] = f"confidence {conf:.2f} below {threshold:.2f}"
                continue

            newly_accepted[feature] = value
            confidence[feature] = round(conf, 3)

        accepted.update(newly_accepted)

        # ---- OBSERVE: do the accepted values agree with each other? -------
        inconsistent = validate_cross_field(accepted)
        for feature, reason in inconsistent.items():
            # A value that contradicts its neighbours is withdrawn and
            # re-queued for a different strategy. This is the self-correction.
            accepted.pop(feature, None)
            confidence.pop(feature, None)
            rejected[feature] = f"cross-field: {reason}"
            contradictions[feature] = reason

        # Failures accumulate. A field resolved by a later strategy is
        # cleared; anything still here at the end is a genuine failure.
        persistent_failures.update(rejected)
        for f in list(persistent_failures):
            if f in accepted:
                persistent_failures.pop(f, None)
                contradictions.pop(f, None)

        step.update({
            "accepted": len(newly_accepted),
            "rejected": len(rejected),
            "rejections": {k: v for k, v in list(rejected.items())[:6]},
            "running_total": len(accepted),
            "fields_on_report": len(seen_in_document),
        })
        trail.append(step)

        if verbose:
            print(f"  [{name}] +{len(newly_accepted)} accepted, "
                  f"{len(rejected)} rejected, total {len(accepted)}")

        # ---- DECIDE: is this good enough to stop? ------------------------
        still_missing = [f for f in seen_in_document if f not in accepted]

        # "Nothing missing" only means success if we actually found something.
        # A scanned PDF has an empty text layer, so S1 returns no fields AND
        # detects no field names - which would otherwise look like "complete".
        # That bug silently skipped OCR on exactly the documents that need it.
        if accepted and not still_missing:
            step["decision"] = "complete - every field on this report resolved"
            break

        if not accepted and cost == "cheap":
            step["decision"] = ("no text recovered - likely a scan; "
                                "escalating to OCR")
            continue

        # A cross-field contradiction means the document itself disagrees
        # with itself. Re-reading the same text with a different parser will
        # return the same numbers, so more retries cannot help - only a human
        # can resolve which of the two values is the wrong one.
        contradiction_sig = tuple(sorted(contradictions))
        if contradictions and contradiction_sig == last_contradiction_sig:
            step["decision"] = ("halt - the same contradiction survived a "
                                "different parser, so it is in the document "
                                "rather than the parsing; escalating")
            break
        last_contradiction_sig = contradiction_sig

        if newly_accepted == {} and attempt >= 3:
            step["decision"] = "halt - last strategy added nothing; escalating"
            break

        step["decision"] = f"retry - {len(still_missing)} field(s) unresolved"

    doc.close()

    # ---- ESCALATE if the result is not trustworthy -----------------------
    low_conf = {f: c for f, c in confidence.items() if c < 0.65}
    critical_missing = [f for f in CRITICAL_FIELDS
                        if f in seen_in_document and f not in accepted]

    needs_human = (
        len(accepted) < MIN_FIELDS_REQUIRED
        or len(contradictions) > 0
        or len(persistent_failures) > 0
        or len(critical_missing) > 0
        or len(low_conf) > 3
    )

    escalation = None
    if needs_human:
        escalation = {
            "required": True,
            "reason": (
                "too few fields extracted" if len(accepted) < MIN_FIELDS_REQUIRED
                else "values on the report contradict each other" if contradictions
                else "a critical field could not be read" if critical_missing
                else "fields failed validation" if persistent_failures
                else "several fields have low confidence"
            ),
            "contradictions": contradictions,
            "failed_fields": persistent_failures,
            "low_confidence_fields": low_conf,
            "critical_fields_missing": critical_missing,
            "strategies_attempted": [s["strategy"] for s in trail],
            "message": ("Automated reading could not be verified. "
                        "Sent for manual review with the audit trail below."),
        }

    return {
        "success": True,
        "parameters": accepted,
        "confidence": confidence,
        "mean_confidence": round(
            sum(confidence.values()) / len(confidence), 3) if confidence else 0,
        "attempts_used": len(trail),
        "audit_trail": trail,
        "escalation": escalation,
        "stats": {
            "parameters_found": len(accepted),
            "fields_present_on_report": len(seen_in_document),
            "coverage_pct": round(
                len(accepted) / len(seen_in_document) * 100, 2)
            if seen_in_document else 0.0,
        },
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"success": False, "error": "No PDF path supplied"}))
        sys.exit(1)
    path = sys.argv[1]
    if not os.path.exists(path):
        print(json.dumps({"success": False, "error": f"File not found: {path}"}))
        sys.exit(1)
    try:
        print(json.dumps(extract_with_agent(path), indent=2))
    except Exception as e:
        print(json.dumps({"success": False, "error": str(e)}))
        sys.exit(1)
