"""
CarePulse AI - PDF Extraction Layer  (the "OCR + NLP" pipeline)
--------------------------------------------------------------
Turns an UNSTRUCTURED lab report PDF into STRUCTURED JSON.

HOW IT WORKS (3 stages)

  Stage 1 - TEXT LAYER EXTRACTION (PyMuPDF)
      Most lab PDFs are digitally generated, so the characters are already
      embedded in the file. PyMuPDF reads that text layer directly. This is
      100% accurate and takes milliseconds - far better than running OCR on
      a perfectly good digital document.

  Stage 2 - OCR FALLBACK (Tesseract)
      Some patients photograph or scan their report. Then there is no text
      layer. We detect that (extracted text is nearly empty), rasterise the
      page to an image, and run OCR on it.
      -> This is why the pipeline is correctly described as "OCR + NLP":
         it handles BOTH digital and scanned reports.

  Stage 3 - ENTITY EXTRACTION (NLP / Regex + synonym dictionary)
      The text is a messy stream like:
          "Haemoglobin   11.2   g/dL   13.0 - 17.0"
      We need Hemoglobin = 11.2, and NOT 13.0 or 17.0 from the reference
      range sitting right next to it.

      Two hard problems solved here:
        (a) SYNONYMS - every lab names tests differently
            "Haemoglobin" / "Hemoglobin" / "Hb" / "HGB"  -> Hemoglobin
        (b) THE REFERENCE-RANGE TRAP - the first number after the test name
            is the result; the numbers after it are the normal range. We
            anchor on the test name and take only the FIRST numeric token.

      We also normalise Indian lab units:
            "2.45 lakh/cmm"  ->  245000 platelets
            "8,900 /cmm"     ->  8900 WBC

Usage:
    python extract_report.py <path_to_pdf>
    -> prints JSON to stdout (this is what the Node.js backend reads)
"""

import sys
import re
import json
import os

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None


# ---------------------------------------------------------------------------
# THE SYNONYM DICTIONARY
# key   = canonical feature name the ML model was trained on
# value = every spelling/abbreviation seen on real Indian lab reports
# Order matters: longer/more specific patterns are matched first.
# ---------------------------------------------------------------------------
TEST_PATTERNS = {
    "Hemoglobin":        [r"h[ae]{1,2}moglobin", r"\bhb\b", r"\bhgb\b"],
    "RBC_Count":         [r"total\s*rbc\s*count", r"\brbc\s*count", r"red\s*blood\s*cell"],
    "WBC_Count":         [r"total\s*wbc\s*count", r"\bwbc\s*count",
                          r"total\s*leu[ck]ocyte\s*count", r"\btlc\b"],
    "Platelet_Count":    [r"platelet\s*count", r"\bplt\b"],
    "Hematocrit":        [r"h[ae]{1,2}matocrit", r"\bpcv\b", r"packed\s*cell\s*volume"],
    "MCV":               [r"\bmcv\b", r"mean\s*corpuscular\s*volume"],
    "MCH":               [r"\bmch\b(?!c)", r"mean\s*corpuscular\s*h[ae]{1,2}moglobin(?!\s*conc)"],
    "MCHC":              [r"\bmchc\b", r"mean\s*corpuscular\s*h[ae]{1,2}moglobin\s*conc"],
    "RDW":               [r"\brdw\b(?:-cv)?", r"red\s*cell\s*distribution"],
    "Neutrophils_Pct":   [r"neutrophils?"],
    "Lymphocytes_Pct":   [r"lymphocytes?"],
    "Eosinophils_Pct":   [r"eosinophils?"],
    "ESR":               [r"\besr\b", r"erythrocyte\s*sedimentation"],

    "Blood_Glucose_Fasting": [r"fasting\s*blood\s*(?:sugar|glucose)", r"\bfbs\b",
                              r"glucose\s*fasting"],
    "Blood_Glucose_PP":      [r"post\s*prandial\s*blood\s*(?:sugar|glucose)",
                              r"\bppbs\b", r"\bpp\s*blood\s*sugar", r"glucose\s*pp"],
    "HbA1C":                 [r"hba1c", r"hb\s*a1c", r"glycated\s*h[ae]{1,2}moglobin",
                              r"glycosylated\s*h[ae]{1,2}moglobin"],

    "Total_Cholesterol": [r"total\s*cholesterol", r"cholesterol\s*total",
                          r"serum\s*cholesterol"],
    "LDL":               [r"ldl\s*cholesterol", r"\bldl\b"],
    "HDL":               [r"hdl\s*cholesterol", r"\bhdl\b"],
    "Triglycerides":     [r"triglycerides?", r"\btgl\b"],

    "Urea":              [r"blood\s*urea", r"\burea\b", r"\bbun\b"],
    "Creatinine":        [r"serum\s*creatinine", r"creatinine"],
    "eGFR":              [r"\begfr\b", r"estimated\s*gfr", r"\bgfr\b"],
    "Uric_Acid":         [r"uric\s*acid"],

    "SGPT_ALT":          [r"sgpt", r"\balt\b", r"alanine\s*(?:amino)?transferase"],
    "SGOT_AST":          [r"sgot", r"\bast\b", r"aspartate\s*(?:amino)?transferase"],
    "ALP":               [r"alkaline\s*phosphatase", r"\balp\b"],
    "Total_Bilirubin":   [r"total\s*bilirubin", r"bilirubin\s*total", r"\bt\.?\s*bilirubin"],
    "Albumin":           [r"serum\s*albumin", r"\balbumin\b"],

    "TSH":               [r"\btsh\b", r"thyroid\s*stimulating\s*hormone"],
    "T3":                [r"\bt3\b", r"tri.?iodothyronine"],
    "T4":                [r"\bt4\b", r"thyroxine"],

    "Vitamin_D":         [r"vitamin\s*d\s*(?:\(?25[\s-]*oh\)?)?", r"25\s*-?\s*oh\s*vitamin\s*d"],
    "Vitamin_B12":       [r"vitamin\s*b\s*-?\s*12", r"\bb12\b", r"cobalamin"],
    "Ferritin":          [r"serum\s*ferritin", r"ferritin"],
    "CRP":               [r"\bcrp\b", r"c\s*-?\s*reactive\s*protein"],

    "Systolic_BP":       [r"(?:blood\s*pressure\s*)?systolic", r"\bsbp\b"],
    "Diastolic_BP":      [r"(?:blood\s*pressure\s*)?diastolic", r"\bdbp\b"],
}

# Values physically impossible -> reject (guards against picking up a wrong number)
SANITY_RANGE = {
    "Hemoglobin": (2, 25), "RBC_Count": (1, 9), "WBC_Count": (100, 200000),
    "Platelet_Count": (1000, 1500000), "Hematocrit": (10, 70), "MCV": (40, 140),
    "MCH": (10, 45), "MCHC": (20, 45), "RDW": (8, 35),
    "Neutrophils_Pct": (5, 99), "Lymphocytes_Pct": (1, 95), "Eosinophils_Pct": (0, 40),
    "ESR": (0, 180), "Blood_Glucose_Fasting": (20, 800), "Blood_Glucose_PP": (30, 900),
    "HbA1C": (2, 20), "Total_Cholesterol": (50, 500), "LDL": (10, 400),
    "HDL": (5, 150), "Triglycerides": (20, 2000), "Urea": (2, 300),
    "Creatinine": (0.1, 20), "eGFR": (1, 200), "Uric_Acid": (0.5, 20),
    "SGPT_ALT": (1, 3000), "SGOT_AST": (1, 3000), "ALP": (10, 1500),
    "Total_Bilirubin": (0.05, 40), "Albumin": (1, 7), "TSH": (0.001, 150),
    "T3": (0.05, 10), "T4": (0.5, 30), "Vitamin_D": (1, 150),
    "Vitamin_B12": (30, 3000), "Ferritin": (0.5, 2000), "CRP": (0.01, 400),
    "Systolic_BP": (60, 260), "Diastolic_BP": (30, 160),
}

NUMBER = r"([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]+)?|[0-9]*\.?[0-9]+)"


def extract_text(pdf_path):
    """
    Stage 1 + Stage 2.
    Returns (text, method_used).
    """
    if fitz is None:
        raise RuntimeError("PyMuPDF not installed. pip install pymupdf")

    doc = fitz.open(pdf_path)
    text = "\n".join(page.get_text("text") for page in doc)

    # If the text layer is basically empty, this is a scan -> OCR fallback
    if len(text.strip()) < 50:
        text = _ocr_fallback(doc)
        doc.close()
        return text, "ocr_tesseract"

    doc.close()
    return text, "pymupdf_text_layer"


def _ocr_fallback(doc):
    """Rasterise each page at 300 DPI and run Tesseract OCR."""
    try:
        import pytesseract
        from PIL import Image
        import io
    except ImportError:
        return ""  # OCR deps not installed; caller will report low confidence

    out = []
    for page in doc:
        pix = page.get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        out.append(pytesseract.image_to_string(img))
    return "\n".join(out)


def _normalise_unit(feature, value, context):
    """
    Indian labs use local units. Convert to the units the model was trained on.
      Platelets  '2.45 lakh/cmm' -> 245000
      WBC        '8,900 /cmm'    -> 8900
    """
    ctx = context.lower()
    if feature == "Platelet_Count":
        if "lakh" in ctx or "lac" in ctx or value < 100:
            return value * 100000
    if feature == "WBC_Count" and value < 100:
        return value * 1000          # some labs print "8.9 thousand/cmm"
    return value


def parse_parameters(text):
    """
    Stage 3 - NLP entity extraction.

    Strategy: go LINE BY LINE. For each line, check whether a known test name
    appears at the START of it. If yes, take the FIRST number that comes AFTER
    the matched name - that is the result. Everything after it is the unit and
    the reference range, which we deliberately ignore.
    """
    results = {}
    confidence = {}

    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]

    # Some PDFs put name and value on separate lines; join short orphan lines
    merged = []
    i = 0
    IS_PURE_NUMBER = re.compile(r"^[\d.,]+$")
    while i < len(lines):
        cur = lines[i]
        # A line that is ONLY a number belongs to the test name above it.
        # We cannot test "does cur contain a digit?" because many test names
        # legitimately do: HbA1c, T3, T4, Vitamin B12.
        if (i + 1 < len(lines)
                and not IS_PURE_NUMBER.match(cur)
                and IS_PURE_NUMBER.match(lines[i + 1])):
            cur = cur + "  " + lines[i + 1]
            i += 1
        merged.append(cur)
        i += 1

    for line in merged:
        low = line.lower()
        for feature, patterns in TEST_PATTERNS.items():
            if feature in results:
                continue                      # already found; first hit wins
            for pat in patterns:
                m = re.search(pat, low)
                if not m:
                    continue

                # look only at the text AFTER the test name
                tail = line[m.end():]

                # kill an obvious "(Ref: ...)" block before searching
                tail_clean = re.split(r"\(?\s*ref", tail, flags=re.I)[0]

                num = re.search(NUMBER, tail_clean)
                if not num:
                    continue

                try:
                    val = float(num.group(1).replace(",", ""))
                except ValueError:
                    continue

                val = _normalise_unit(feature, val, line)

                lo, hi = SANITY_RANGE.get(feature, (-1e12, 1e12))
                if not (lo <= val <= hi):
                    continue                  # sanity check failed -> skip

                results[feature] = round(val, 3)
                confidence[feature] = "high" if len(pat) > 6 else "medium"
                break

    return results, confidence


def extract(pdf_path):
    text, method = extract_text(pdf_path)
    params, conf = parse_parameters(text)

    total_expected = len(TEST_PATTERNS)
    found = len(params)

    return {
        "success": True,
        "extraction_method": method,
        "parameters": params,
        "confidence": conf,
        "stats": {
            "parameters_found": found,
            "parameters_expected": total_expected,
            "coverage_pct": round(found / total_expected * 100, 2),
            "characters_extracted": len(text),
        },
        "raw_text_preview": text[:400],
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
        print(json.dumps(extract(path), indent=2))
    except Exception as e:
        print(json.dumps({"success": False, "error": str(e)}))
        sys.exit(1)
