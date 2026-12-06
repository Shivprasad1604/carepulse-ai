"""
CarePulse AI - RULES-BASED BASELINE
-----------------------------------
WHY THIS FILE EXISTS

An interviewer will ask: "You used a Random Forest to score risk. Would a
simple rules table have done the same job?"

The only honest way to answer that is to BUILD the rules table and measure it.
This file is that table. It encodes the published clinical diagnostic
thresholds a doctor actually uses - ADA criteria for diabetes, WHO criteria
for anemia, KDIGO for kidney disease, and so on.

No learning. No training data. Just thresholds anyone could look up.

Then compare_baseline.py runs this against the trained model on the SAME
held-out test set, and whichever wins, wins.

If the rules win, the honest answer is "ML was not necessary for scoring."
If the model wins, we can point at exactly which diseases it won on and why.

Either result is a good interview answer. Not knowing is the bad one.
"""

import numpy as np
import pandas as pd


def _g(row, key, default=np.nan):
    """Safe getter - a lab value may be missing."""
    v = row.get(key, default)
    return default if pd.isna(v) else v


def predict_rules(row):
    """
    Apply clinical diagnostic criteria to one patient.
    Returns a set of disease names.

    Every threshold below is a published cut-off, cited in the comment.
    Nothing here was tuned on the training data - that would be cheating,
    because it would quietly turn the "rules" baseline into a fitted model.
    """
    d = set()

    # ---- GLYCEMIC (American Diabetes Association criteria) ----------------
    hba1c = _g(row, "HbA1C")
    fbs   = _g(row, "Blood_Glucose_Fasting")
    ppbs  = _g(row, "Blood_Glucose_PP")

    if hba1c >= 6.5 or fbs >= 126 or ppbs >= 200:
        d.add("Diabetes")
    elif (5.7 <= hba1c < 6.5) or (100 <= fbs < 126) or (140 <= ppbs < 200):
        d.add("Prediabetes")

    # ---- BLOOD PRESSURE (ACC/AHA stage 2 hypertension) --------------------
    sbp = _g(row, "Systolic_BP")
    dbp = _g(row, "Diastolic_BP")
    if sbp >= 140 or dbp >= 90:
        d.add("Hypertension")

    # ---- LIPIDS (NCEP ATP III) -------------------------------------------
    tc   = _g(row, "Total_Cholesterol")
    ldl  = _g(row, "LDL")
    hdl  = _g(row, "HDL")
    tg   = _g(row, "Triglycerides")
    if tc >= 240 or ldl >= 160 or tg >= 200 or hdl < 40:
        d.add("Dyslipidemia")

    # ---- HEART DISEASE (composite risk, no single diagnostic lab) ---------
    # There is no blood test that diagnoses heart disease. A rules table has
    # to approximate with a risk composite - this is exactly the kind of
    # multi-factor judgement rules struggle with.
    heart_flags = 0
    if ldl >= 160: heart_flags += 1
    if hdl < 40: heart_flags += 1
    if tc >= 240: heart_flags += 1
    if _g(row, "CRP") >= 3: heart_flags += 1
    if sbp >= 140: heart_flags += 1
    if tg >= 200: heart_flags += 1
    if heart_flags >= 4:
        d.add("Heart Disease")

    # ---- ANEMIA (WHO: Hb <13 male, <12 female) ---------------------------
    hb = _g(row, "Hemoglobin")
    is_female = str(row.get("Gender", "")) == "Female"
    hb_cut = 12.0 if is_female else 13.0
    if hb < hb_cut:
        d.add("Anemia")

    # ---- IRON DEFICIENCY (ferritin <30 with microcytosis) ----------------
    ferritin = _g(row, "Ferritin")
    mcv      = _g(row, "MCV")
    if ferritin < 30 or (mcv < 80 and _g(row, "RDW") > 15):
        d.add("Iron Deficiency")

    # ---- THALASSEMIA (Mentzer index = MCV/RBC < 13) ----------------------
    rbc = _g(row, "RBC_Count")
    if rbc and rbc > 0 and not pd.isna(mcv):
        mentzer = mcv / rbc
        if mentzer < 13 and mcv < 75 and ferritin > 100:
            d.add("Thalassemia")

    # ---- VITAMIN DEFICIENCIES (Endocrine Society) ------------------------
    if _g(row, "Vitamin_D") < 20:
        d.add("Vitamin D Deficiency")
    if _g(row, "Vitamin_B12") < 200 or (mcv > 100 and _g(row, "Vitamin_B12") < 300):
        d.add("Vitamin B12 Deficiency")

    # ---- KIDNEY (KDIGO: eGFR <60 or creatinine elevated) -----------------
    egfr = _g(row, "eGFR")
    creat = _g(row, "Creatinine")
    urea  = _g(row, "Urea")
    if egfr < 60 or creat > 1.5:
        d.add("Chronic Kidney Disease")

    # ---- LIVER (AST/ALT >2x upper limit, or bilirubin elevated) ----------
    alt = _g(row, "SGPT_ALT")
    ast = _g(row, "SGOT_AST")
    bili = _g(row, "Total_Bilirubin")
    alb  = _g(row, "Albumin")
    if alt > 80 or ast > 80 or bili > 2.0 or alb < 3.5:
        d.add("Liver Disease")
    elif (40 < alt <= 80 or 40 < ast <= 80) and tg >= 150:
        d.add("Fatty Liver")

    # ---- THYROID (standard TSH reference range) --------------------------
    tsh = _g(row, "TSH")
    if tsh > 4.5:
        d.add("Hypothyroidism")
    elif tsh < 0.4:
        d.add("Hyperthyroidism")

    # ---- INFECTION -------------------------------------------------------
    wbc  = _g(row, "WBC_Count")
    neut = _g(row, "Neutrophils_Pct")
    lymph = _g(row, "Lymphocytes_Pct")
    crp  = _g(row, "CRP")
    plt  = _g(row, "Platelet_Count")

    if wbc > 11000 and neut > 75 and crp > 20:
        d.add("Bacterial Infection")
    elif wbc < 4000 and lymph > 45:
        d.add("Viral Infection")

    # ---- DENGUE (thrombocytopenia + leukopenia + haemoconcentration) -----
    if plt < 100000 and wbc < 4000 and _g(row, "Hematocrit") > 45:
        d.add("Dengue")

    # ---- MALARIA (thrombocytopenia + anemia + raised bilirubin) ----------
    if plt < 150000 and hb < 11 and bili > 1.5 and _g(row, "ESR") > 30:
        d.add("Malaria")

    # ---- GOUT (hyperuricaemia) -------------------------------------------
    if _g(row, "Uric_Acid") > 7.0:
        d.add("Gout")

    # ---- OBESITY RISK (metabolic syndrome proxy - no BMI available) ------
    metabolic = 0
    if tg >= 150: metabolic += 1
    if hdl < 40: metabolic += 1
    if fbs >= 100: metabolic += 1
    if sbp >= 130: metabolic += 1
    if metabolic >= 3:
        d.add("Obesity Risk")

    # ---- ALLERGY (eosinophilia) ------------------------------------------
    if _g(row, "Eosinophils_Pct") > 6:
        d.add("Allergy")

    # ---- LEUKEMIA RISK (marked leukocytosis with cytopenias) -------------
    if wbc > 30000 and plt < 100000 and hb < 10:
        d.add("Leukemia Risk")

    # ---- PANCREATITIS RISK (severe hypertriglyceridaemia) ----------------
    if tg > 500:
        d.add("Pancreatitis Risk")

    # ---- ELECTROLYTE IMBALANCE (no electrolyte panel - weak proxy) -------
    if urea > 45 and 1.2 < creat <= 1.8 and alb < 3.6:
        d.add("Electrolyte Imbalance")

    if not d:
        d.add("Healthy")

    return d


def predict_rules_frame(df):
    """Apply the rules to every row of a dataframe."""
    return [predict_rules(row) for _, row in df.iterrows()]
