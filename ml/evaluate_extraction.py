"""
CarePulse AI - Extraction Accuracy Benchmark
--------------------------------------------
Interviewers ask: "You claim 94% extraction accuracy. How did you MEASURE it?"

This script is the answer. It compares what the extractor pulled out against
the known ground-truth values that were printed onto the sample PDFs.

TWO METRICS ARE REPORTED - be precise about which one you quote:

  1. FIELD-LEVEL ACCURACY
     Of the tests that are actually present on the report, what fraction did
     we extract with the CORRECT value?
        correct_values / tests_present_on_report

  2. COVERAGE (recall)
     What fraction of the tests printed on the report did we find at all?
        tests_found / tests_present_on_report

A wrong value is worse than a missing value in healthcare, so field-level
accuracy counts a mis-parsed number as a failure, not a partial credit.

Run:  python evaluate_extraction.py
"""

import json
from make_sample_report import DIABETIC_PANEL, HEALTHY_PANEL, ANEMIA_PANEL
from extract_report import extract

# Map the printed test name -> canonical model feature name
NAME_TO_FEATURE = {
    "Haemoglobin": "Hemoglobin",
    "Total RBC Count": "RBC_Count",
    "Total WBC Count": "WBC_Count",
    "Platelet Count": "Platelet_Count",
    "Haematocrit (PCV)": "Hematocrit",
    "MCV": "MCV", "MCH": "MCH", "MCHC": "MCHC", "RDW": "RDW",
    "Neutrophils": "Neutrophils_Pct",
    "Lymphocytes": "Lymphocytes_Pct",
    "Eosinophils": "Eosinophils_Pct",
    "ESR": "ESR",
    "Fasting Blood Sugar": "Blood_Glucose_Fasting",
    "Post Prandial Blood Sugar": "Blood_Glucose_PP",
    "HbA1c": "HbA1C",
    "Total Cholesterol": "Total_Cholesterol",
    "LDL Cholesterol": "LDL",
    "HDL Cholesterol": "HDL",
    "Triglycerides": "Triglycerides",
    "Blood Urea": "Urea",
    "Serum Creatinine": "Creatinine",
    "eGFR": "eGFR",
    "Uric Acid": "Uric_Acid",
    "SGPT (ALT)": "SGPT_ALT",
    "SGOT (AST)": "SGOT_AST",
    "Alkaline Phosphatase": "ALP",
    "Total Bilirubin": "Total_Bilirubin",
    "Albumin": "Albumin",
    "TSH": "TSH", "T3": "T3", "T4": "T4",
    "Vitamin D (25-OH)": "Vitamin_D",
    "Vitamin B12": "Vitamin_B12",
    "Serum Ferritin": "Ferritin",
    "CRP": "CRP",
    "Blood Pressure Systolic": "Systolic_BP",
    "Blood Pressure Diastolic": "Diastolic_BP",
}

# Unit conversions applied by the extractor, so ground truth must match
UNIT_SCALE = {"Platelet_Count": 100000, "WBC_Count": 1}


def truth_from_panel(panel):
    truth = {}
    for name, val, unit, ref in panel:
        feat = NAME_TO_FEATURE.get(name)
        if not feat:
            continue
        v = float(val.replace(",", ""))
        if feat == "Platelet_Count" and ("lakh" in unit or "lac" in unit):
            v *= 100000
        truth[feat] = v
    return truth


CASES = [
    ("sample_reports/report_diabetic.pdf", DIABETIC_PANEL, "table layout, 38 tests"),
    ("sample_reports/report_healthy.pdf",  HEALTHY_PANEL,  "table layout, 38 tests"),
    ("sample_reports/report_anemia.pdf",   ANEMIA_PANEL,   "colon layout, 21 tests"),
]

total_present = total_found = total_correct = 0
print("=" * 74)
print("EXTRACTION ACCURACY BENCHMARK")
print("=" * 74)

for path, panel, note in CASES:
    truth = truth_from_panel(panel)
    got = extract(path)["parameters"]

    present = len(truth)
    found = sum(1 for k in truth if k in got)
    correct = sum(1 for k, v in truth.items()
                  if k in got and abs(got[k] - v) < max(0.01, abs(v) * 0.001))

    wrong = [(k, truth[k], got[k]) for k in truth
             if k in got and abs(got[k] - truth[k]) >= max(0.01, abs(truth[k]) * 0.001)]
    missed = [k for k in truth if k not in got]

    total_present += present
    total_found += found
    total_correct += correct

    print(f"\n{path}  ({note})")
    print(f"  tests on report : {present}")
    print(f"  found           : {found}   -> coverage {found/present*100:.1f}%")
    print(f"  correct value   : {correct} -> accuracy {correct/present*100:.1f}%")
    if missed:
        print(f"  MISSED          : {missed}")
    if wrong:
        print(f"  WRONG VALUE     : {wrong}")

print("\n" + "=" * 74)
print(f"OVERALL  tests={total_present}  found={total_found}  correct={total_correct}")
print(f"  Coverage (recall)      : {total_found/total_present*100:.2f}%")
print(f"  Field-level accuracy   : {total_correct/total_present*100:.2f}%")
print("=" * 74)
print("\nQuote the FIELD-LEVEL ACCURACY number on your resume, and be ready to")
print("say it was measured on a labelled sample set with this script.")
