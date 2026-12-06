"""
Creates realistic sample lab-report PDFs so the extraction pipeline can be
demonstrated and tested end-to-end without needing a real patient report.

Three different layouts are produced on purpose, because real labs never
format reports the same way. The extractor must survive all three.

Run:  python make_sample_report.py
Out:  sample_reports/*.pdf
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

os.makedirs("sample_reports", exist_ok=True)

# (test name printed on report, value, unit, reference range)
DIABETIC_PANEL = [
    ("Haemoglobin",              "11.2",   "g/dL",    "13.0 - 17.0"),
    ("Total RBC Count",          "4.10",   "mill/cmm","4.5 - 5.5"),
    ("Total WBC Count",          "8,900",  "/cmm",    "4000 - 11000"),
    ("Platelet Count",           "2.45",   "lakh/cmm","1.5 - 4.1"),
    ("Haematocrit (PCV)",        "34.8",   "%",       "40 - 50"),
    ("MCV",                      "78.4",   "fL",      "83 - 101"),
    ("MCH",                      "26.1",   "pg",      "27 - 32"),
    ("MCHC",                     "32.9",   "g/dL",    "31.5 - 34.5"),
    ("RDW",                      "16.8",   "%",       "11.6 - 14.0"),
    ("Neutrophils",              "62",     "%",       "40 - 80"),
    ("Lymphocytes",              "29",     "%",       "20 - 40"),
    ("Eosinophils",              "3",      "%",       "1 - 6"),
    ("ESR",                      "28",     "mm/hr",   "0 - 15"),
    ("Fasting Blood Sugar",      "168",    "mg/dL",   "70 - 100"),
    ("Post Prandial Blood Sugar","262",    "mg/dL",   "< 140"),
    ("HbA1c",                    "8.4",    "%",       "4.0 - 5.6"),
    ("Total Cholesterol",        "241",    "mg/dL",   "< 200"),
    ("LDL Cholesterol",          "162",    "mg/dL",   "< 100"),
    ("HDL Cholesterol",          "36",     "mg/dL",   "> 40"),
    ("Triglycerides",            "228",    "mg/dL",   "< 150"),
    ("Blood Urea",               "31",     "mg/dL",   "15 - 40"),
    ("Serum Creatinine",         "1.05",   "mg/dL",   "0.6 - 1.3"),
    ("eGFR",                     "88",     "mL/min",  "> 90"),
    ("Uric Acid",                "6.1",    "mg/dL",   "3.5 - 7.2"),
    ("SGPT (ALT)",               "42",     "U/L",     "0 - 40"),
    ("SGOT (AST)",               "38",     "U/L",     "0 - 40"),
    ("Alkaline Phosphatase",     "96",     "U/L",     "40 - 130"),
    ("Total Bilirubin",          "0.9",    "mg/dL",   "0.2 - 1.2"),
    ("Albumin",                  "4.1",    "g/dL",    "3.5 - 5.2"),
    ("TSH",                      "3.10",   "uIU/mL",  "0.4 - 4.0"),
    ("T3",                       "1.20",   "ng/mL",   "0.8 - 2.0"),
    ("T4",                       "8.00",   "ug/dL",   "5.1 - 14.1"),
    ("Vitamin D (25-OH)",        "14.5",   "ng/mL",   "30 - 100"),
    ("Vitamin B12",              "410",    "pg/mL",   "200 - 900"),
    ("Serum Ferritin",           "18",     "ng/mL",   "30 - 400"),
    ("CRP",                      "6.8",    "mg/L",    "0 - 5"),
    ("Blood Pressure Systolic",  "148",    "mmHg",    "< 130"),
    ("Blood Pressure Diastolic", "94",     "mmHg",    "< 85"),
]

HEALTHY_PANEL = [(n, v, u, r) for n, v, u, r in [
    ("Haemoglobin", "14.6", "g/dL", "13.0 - 17.0"),
    ("Total RBC Count", "5.02", "mill/cmm", "4.5 - 5.5"),
    ("Total WBC Count", "7,200", "/cmm", "4000 - 11000"),
    ("Platelet Count", "2.80", "lakh/cmm", "1.5 - 4.1"),
    ("Haematocrit (PCV)", "43.1", "%", "40 - 50"),
    ("MCV", "89.0", "fL", "83 - 101"),
    ("MCH", "29.8", "pg", "27 - 32"),
    ("MCHC", "33.6", "g/dL", "31.5 - 34.5"),
    ("RDW", "13.0", "%", "11.6 - 14.0"),
    ("Neutrophils", "57", "%", "40 - 80"),
    ("Lymphocytes", "33", "%", "20 - 40"),
    ("Eosinophils", "2", "%", "1 - 6"),
    ("ESR", "9", "mm/hr", "0 - 15"),
    ("Fasting Blood Sugar", "91", "mg/dL", "70 - 100"),
    ("Post Prandial Blood Sugar", "118", "mg/dL", "< 140"),
    ("HbA1c", "5.2", "%", "4.0 - 5.6"),
    ("Total Cholesterol", "168", "mg/dL", "< 200"),
    ("LDL Cholesterol", "94", "mg/dL", "< 100"),
    ("HDL Cholesterol", "54", "mg/dL", "> 40"),
    ("Triglycerides", "112", "mg/dL", "< 150"),
    ("Blood Urea", "26", "mg/dL", "15 - 40"),
    ("Serum Creatinine", "0.88", "mg/dL", "0.6 - 1.3"),
    ("eGFR", "102", "mL/min", "> 90"),
    ("Uric Acid", "5.0", "mg/dL", "3.5 - 7.2"),
    ("SGPT (ALT)", "24", "U/L", "0 - 40"),
    ("SGOT (AST)", "22", "U/L", "0 - 40"),
    ("Alkaline Phosphatase", "86", "U/L", "40 - 130"),
    ("Total Bilirubin", "0.7", "mg/dL", "0.2 - 1.2"),
    ("Albumin", "4.4", "g/dL", "3.5 - 5.2"),
    ("TSH", "2.10", "uIU/mL", "0.4 - 4.0"),
    ("T3", "1.40", "ng/mL", "0.8 - 2.0"),
    ("T4", "8.60", "ug/dL", "5.1 - 14.1"),
    ("Vitamin D (25-OH)", "38.0", "ng/mL", "30 - 100"),
    ("Vitamin B12", "520", "pg/mL", "200 - 900"),
    ("Serum Ferritin", "140", "ng/mL", "30 - 400"),
    ("CRP", "1.4", "mg/L", "0 - 5"),
    ("Blood Pressure Systolic", "116", "mmHg", "< 130"),
    ("Blood Pressure Diastolic", "74", "mmHg", "< 85"),
]]

ANEMIA_PANEL = [(n, v, u, r) for n, v, u, r in [
    ("Haemoglobin", "8.9", "g/dL", "12.0 - 15.0"),
    ("Total RBC Count", "3.70", "mill/cmm", "3.8 - 4.8"),
    ("Total WBC Count", "6,400", "/cmm", "4000 - 11000"),
    ("Platelet Count", "3.10", "lakh/cmm", "1.5 - 4.1"),
    ("Haematocrit (PCV)", "28.4", "%", "36 - 46"),
    ("MCV", "70.2", "fL", "83 - 101"),
    ("MCH", "22.4", "pg", "27 - 32"),
    ("MCHC", "31.0", "g/dL", "31.5 - 34.5"),
    ("RDW", "18.2", "%", "11.6 - 14.0"),
    ("Neutrophils", "55", "%", "40 - 80"),
    ("Lymphocytes", "36", "%", "20 - 40"),
    ("Eosinophils", "3", "%", "1 - 6"),
    ("ESR", "34", "mm/hr", "0 - 20"),
    ("Fasting Blood Sugar", "94", "mg/dL", "70 - 100"),
    ("HbA1c", "5.4", "%", "4.0 - 5.6"),
    ("Serum Ferritin", "8", "ng/mL", "13 - 150"),
    ("Vitamin B12", "290", "pg/mL", "200 - 900"),
    ("Vitamin D (25-OH)", "19.0", "ng/mL", "30 - 100"),
    ("Serum Creatinine", "0.72", "mg/dL", "0.5 - 1.1"),
    ("Blood Urea", "22", "mg/dL", "15 - 40"),
    ("TSH", "2.60", "uIU/mL", "0.4 - 4.0"),
]]


def draw_report(path, patient, age, gender, panel, lab_name, layout="table"):
    c = canvas.Canvas(path, pagesize=A4)
    W, H = A4
    y = H - 20 * mm

    # --- Letterhead ---
    c.setFont("Helvetica-Bold", 16)
    c.drawString(20 * mm, y, lab_name)
    c.setFont("Helvetica", 8)
    y -= 5 * mm
    c.drawString(20 * mm, y, "NABL Accredited | Diagnostics & Pathology | Mumbai")
    y -= 4 * mm
    c.line(20 * mm, y, W - 20 * mm, y)

    # --- Patient block ---
    y -= 8 * mm
    c.setFont("Helvetica", 9)
    c.drawString(20 * mm, y, f"Patient Name : {patient}")
    c.drawString(120 * mm, y, "Report No : CP/2026/00841")
    y -= 5 * mm
    c.drawString(20 * mm, y, f"Age / Gender : {age} Yrs / {gender}")
    c.drawString(120 * mm, y, "Collected : 09-Aug-2026 08:15")
    y -= 5 * mm
    c.drawString(20 * mm, y, "Referred By  : Dr. A. Mehta, MD")
    c.drawString(120 * mm, y, "Reported  : 09-Aug-2026 17:40")

    y -= 6 * mm
    c.line(20 * mm, y, W - 20 * mm, y)
    y -= 8 * mm

    c.setFont("Helvetica-Bold", 11)
    c.drawString(20 * mm, y, "LABORATORY INVESTIGATION REPORT")
    y -= 8 * mm

    # --- Column headers ---
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(20 * mm, y, "TEST NAME")
    c.drawString(95 * mm, y, "RESULT")
    c.drawString(125 * mm, y, "UNIT")
    c.drawString(155 * mm, y, "REF. RANGE")
    y -= 2 * mm
    c.line(20 * mm, y, W - 20 * mm, y)
    y -= 5 * mm

    c.setFont("Helvetica", 8.5)
    for name, val, unit, ref in panel:
        if y < 30 * mm:
            c.showPage()
            y = H - 25 * mm
            c.setFont("Helvetica", 8.5)
        if layout == "table":
            c.drawString(20 * mm, y, name)
            c.drawString(95 * mm, y, val)
            c.drawString(125 * mm, y, unit)
            c.drawString(155 * mm, y, ref)
        else:  # colon layout, as some labs print it
            c.drawString(20 * mm, y, f"{name} : {val} {unit}   (Ref: {ref})")
        y -= 5 * mm

    y -= 6 * mm
    c.line(20 * mm, y, W - 20 * mm, y)
    y -= 6 * mm
    c.setFont("Helvetica-Oblique", 7.5)
    c.drawString(20 * mm, y, "This is a computer generated report. "
                             "Please correlate clinically.")
    c.save()
    print(f"  wrote {path}")


if __name__ == "__main__":
    draw_report("sample_reports/report_diabetic.pdf", "Rahul Sharma", 52, "Male",
                DIABETIC_PANEL, "SUNRISE DIAGNOSTIC LABORATORY", layout="table")
    draw_report("sample_reports/report_healthy.pdf", "Neha Kulkarni", 29, "Female",
                HEALTHY_PANEL, "CITYCARE PATHOLOGY LABS", layout="table")
    draw_report("sample_reports/report_anemia.pdf", "Priya Nair", 34, "Female",
                ANEMIA_PANEL, "METROLAB HEALTH SERVICES", layout="colon")
