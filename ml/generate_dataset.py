"""
CarePulse AI - Dataset Generator
--------------------------------
Creates a realistic multi-label clinical dataset of 5000 patients.

WHY THIS EXISTS
Real patient lab data cannot be shared publicly (HIPAA / DISHA privacy rules).
So we generate a clinically-grounded synthetic dataset:
  1. First decide WHICH diseases a patient has (sampled from real-world prevalence)
  2. THEN generate lab values that are consistent with those diseases

That ordering is important. If we generated random labs first and then labelled
them, the labels would be noise and no model could learn. By generating labs
FROM the disease, we embed genuine medical signal - exactly the way the real
relationship works (the disease causes the abnormal lab value, not the reverse).

We also deliberately inject data-quality problems (missing values, string
numbers, outliers) so the preprocessing pipeline has real work to do.

Run:  python generate_dataset.py
Out:  data/carepulse_dataset.csv
"""

import numpy as np
import pandas as pd
import os

RNG = np.random.default_rng(42)
N_PATIENTS = 5000

# ----------------------------------------------------------------------------
# 1. THE 38 LABORATORY FEATURES
#    Each entry: (healthy_mean, healthy_std, min_possible, max_possible)
# ----------------------------------------------------------------------------
LAB_REFERENCE = {
    # --- Complete Blood Count (CBC) ---
    "Hemoglobin":        (14.2, 1.1,  4.0, 22.0),
    "RBC_Count":         (4.9,  0.4,  1.5, 8.0),
    "WBC_Count":         (7400, 1500, 800, 90000),
    "Platelet_Count":    (265000, 45000, 8000, 900000),
    "Hematocrit":        (42.0, 3.5,  15.0, 65.0),
    "MCV":               (88.0, 4.5,  50.0, 120.0),
    "MCH":               (29.5, 2.0,  12.0, 40.0),
    "MCHC":              (33.5, 1.2,  25.0, 38.0),
    "RDW":               (13.2, 0.9,  10.0, 28.0),
    "Neutrophils_Pct":   (58.0, 7.0,  20.0, 95.0),
    "Lymphocytes_Pct":   (32.0, 6.0,  5.0,  70.0),
    "Eosinophils_Pct":   (2.5,  1.2,  0.0,  25.0),
    "ESR":               (12.0, 5.0,  1.0,  140.0),
    # --- Glycemic ---
    "Blood_Glucose_Fasting": (92.0, 8.0, 45.0, 500.0),
    "Blood_Glucose_PP":      (120.0, 15.0, 60.0, 600.0),
    "HbA1C":                 (5.2, 0.35, 3.5, 16.0),
    # --- Lipid profile ---
    "Total_Cholesterol": (172.0, 25.0, 90.0, 400.0),
    "LDL":               (98.0, 22.0, 30.0, 300.0),
    "HDL":               (52.0, 9.0,  15.0, 100.0),
    "Triglycerides":     (118.0, 35.0, 40.0, 900.0),
    # --- Renal ---
    "Urea":              (28.0, 6.0,  8.0,  220.0),
    "Creatinine":        (0.9,  0.15, 0.3,  12.0),
    "eGFR":              (98.0, 10.0, 5.0,  140.0),
    "Uric_Acid":         (5.2,  1.0,  1.5,  15.0),
    # --- Hepatic ---
    "SGPT_ALT":          (26.0, 8.0,  5.0,  900.0),
    "SGOT_AST":          (24.0, 7.0,  5.0,  900.0),
    "ALP":               (88.0, 20.0, 30.0, 600.0),
    "Total_Bilirubin":   (0.8,  0.25, 0.1,  25.0),
    "Albumin":           (4.3,  0.35, 1.5,  6.0),
    # --- Thyroid ---
    "TSH":               (2.2,  0.8,  0.005, 90.0),
    "T3":                (1.4,  0.25, 0.2,  6.0),
    "T4":                (8.2,  1.3,  1.0,  25.0),
    # --- Vitamins / inflammation / vitals ---
    "Vitamin_D":         (34.0, 9.0,  3.0,  100.0),
    "Vitamin_B12":       (480.0, 130.0, 60.0, 1500.0),
    "Ferritin":          (120.0, 45.0, 2.0,  1200.0),
    "CRP":               (2.0,  1.5,  0.1,  300.0),
    "Systolic_BP":       (118.0, 9.0,  80.0, 230.0),
    "Diastolic_BP":      (76.0, 6.0,  45.0, 140.0),
}
FEATURES = list(LAB_REFERENCE.keys())
assert len(FEATURES) == 38, f"Expected 38 features, got {len(FEATURES)}"

# ----------------------------------------------------------------------------
# 2. THE 25 DISEASES + real-world prevalence in our simulated population
#    (counts approximately match what the project reports)
# ----------------------------------------------------------------------------
DISEASE_PREVALENCE = {
    "Diabetes":                 0.130,
    "Prediabetes":              0.095,
    "Heart Disease":            0.076,
    "Hypertension":             0.115,
    "Dyslipidemia":             0.105,
    "Anemia":                   0.120,
    "Iron Deficiency":          0.070,
    "Vitamin D Deficiency":     0.140,
    "Vitamin B12 Deficiency":   0.065,
    "Chronic Kidney Disease":   0.045,
    "Liver Disease":            0.050,
    "Fatty Liver":              0.060,
    "Hypothyroidism":           0.055,
    "Hyperthyroidism":          0.020,
    "Bacterial Infection":      0.055,
    "Viral Infection":          0.050,
    "Dengue":                   0.018,
    "Malaria":                  0.012,
    "Gout":                     0.028,
    "Obesity Risk":             0.070,
    "Allergy":                  0.038,
    "Leukemia Risk":            0.008,
    "Thalassemia":              0.005,
    "Pancreatitis Risk":        0.010,
    "Electrolyte Imbalance":    0.022,
}
DISEASES = list(DISEASE_PREVALENCE.keys())

# ----------------------------------------------------------------------------
# 3. DISEASE -> LAB EFFECT MAP
#    "if the patient has disease D, shift these labs like this"
#    Format: feature -> (new_mean, new_std)
# ----------------------------------------------------------------------------
DISEASE_EFFECTS = {
    "Diabetes": {
        "HbA1C": (7.8, 1.1), "Blood_Glucose_Fasting": (158, 30),
        "Blood_Glucose_PP": (245, 45), "Triglycerides": (185, 50),
    },
    "Prediabetes": {
        "HbA1C": (6.0, 0.2), "Blood_Glucose_Fasting": (113, 6),
        "Blood_Glucose_PP": (165, 12),
    },
    "Heart Disease": {
        "LDL": (168, 28), "Total_Cholesterol": (248, 30), "HDL": (34, 6),
        "CRP": (9.5, 4.0), "Triglycerides": (210, 55), "Systolic_BP": (146, 12),
    },
    "Hypertension": {
        "Systolic_BP": (152, 13), "Diastolic_BP": (96, 8),
    },
    "Dyslipidemia": {
        "Total_Cholesterol": (242, 25), "LDL": (158, 22),
        "Triglycerides": (230, 60), "HDL": (36, 6),
    },
    "Anemia": {
        "Hemoglobin": (9.6, 1.2), "Hematocrit": (30.5, 3.0),
        "RBC_Count": (3.9, 0.35), "MCH": (24.0, 2.5),
    },
    "Iron Deficiency": {
        "Ferritin": (11.0, 5.0), "MCV": (72.0, 5.0), "RDW": (17.5, 1.8),
        "Hemoglobin": (10.4, 1.2),
    },
    "Vitamin D Deficiency": {"Vitamin_D": (13.0, 4.5)},
    "Vitamin B12 Deficiency": {"Vitamin_B12": (155, 45), "MCV": (103, 5.0)},
    "Chronic Kidney Disease": {
        "Creatinine": (2.9, 1.1), "Urea": (78, 22), "eGFR": (38, 12),
        "Hemoglobin": (10.8, 1.2), "Uric_Acid": (8.2, 1.3),
    },
    "Liver Disease": {
        "SGPT_ALT": (168, 70), "SGOT_AST": (152, 65),
        "Total_Bilirubin": (3.1, 1.4), "Albumin": (3.0, 0.4), "ALP": (185, 55),
    },
    "Fatty Liver": {
        "SGPT_ALT": (72, 20), "SGOT_AST": (58, 16), "Triglycerides": (205, 50),
    },
    "Hypothyroidism": {"TSH": (14.5, 7.0), "T4": (4.6, 1.1), "T3": (0.75, 0.2)},
    "Hyperthyroidism": {"TSH": (0.06, 0.04), "T4": (16.8, 2.6), "T3": (3.4, 0.7)},
    "Bacterial Infection": {
        "WBC_Count": (16500, 3500), "Neutrophils_Pct": (82, 6),
        "CRP": (58, 25), "ESR": (52, 18), "Lymphocytes_Pct": (15, 4),
    },
    "Viral Infection": {
        "WBC_Count": (3600, 900), "Lymphocytes_Pct": (52, 8),
        "Neutrophils_Pct": (36, 6), "CRP": (12, 6),
    },
    "Dengue": {
        "Platelet_Count": (62000, 22000), "WBC_Count": (2900, 800),
        "Hematocrit": (49, 4),
    },
    "Malaria": {
        "Platelet_Count": (98000, 28000), "Hemoglobin": (10.2, 1.3),
        "Total_Bilirubin": (2.4, 0.9), "ESR": (48, 15),
    },
    "Gout": {"Uric_Acid": (9.4, 1.2)},
    "Obesity Risk": {
        "Triglycerides": (198, 45), "HDL": (38, 6),
        "Blood_Glucose_Fasting": (108, 10), "Systolic_BP": (134, 10),
    },
    "Allergy": {"Eosinophils_Pct": (12.5, 4.0), "WBC_Count": (9800, 1800)},
    "Leukemia Risk": {
        "WBC_Count": (62000, 18000), "Platelet_Count": (72000, 25000),
        "Hemoglobin": (8.4, 1.3), "Neutrophils_Pct": (28, 8),
    },
    "Thalassemia": {
        "MCV": (63.0, 3.5), "MCH": (19.5, 1.8), "RBC_Count": (6.1, 0.4),
        "Hemoglobin": (9.2, 1.0), "RDW": (15.5, 1.5), "Ferritin": (280, 90),
    },
    "Pancreatitis Risk": {
        "Triglycerides": (620, 140), "SGPT_ALT": (98, 30), "CRP": (42, 15),
    },
    "Electrolyte Imbalance": {
        "Urea": (52, 14), "Creatinine": (1.5, 0.4), "Albumin": (3.3, 0.4),
    },
}

# ----------------------------------------------------------------------------
# 4. CATEGORICAL / TEXT FIELDS (justify One-Hot Encoding in preprocessing)
# ----------------------------------------------------------------------------
MORPHOLOGY = ["Normocytic Normochromic", "Microcytic Hypochromic",
              "Macrocytic", "Anisocytosis", "Normal"]
ECG = ["Normal Sinus Rhythm", "ST Depression", "T Wave Inversion",
       "Left Ventricular Hypertrophy", "Not Performed"]
CT_SCAN = ["Normal", "Fatty Infiltration", "Not Performed", "Mild Hepatomegaly"]
REMARKS = ["Routine Checkup", "Follow Up", "Symptomatic", "Pre-Employment",
           "Insurance Screening"]


def sample_lab(feature, mean=None, std=None):
    """Draw one lab value, clipped to physiologically possible limits."""
    base_mean, base_std, lo, hi = LAB_REFERENCE[feature]
    m = base_mean if mean is None else mean
    s = base_std if std is None else std
    return float(np.clip(RNG.normal(m, s), lo, hi))


def assign_diseases():
    """Sample the disease set for one patient using prevalence probabilities."""
    have = [d for d, p in DISEASE_PREVALENCE.items() if RNG.random() < p]

    # Medical co-morbidity logic: some diseases travel together
    if "Diabetes" in have and RNG.random() < 0.35 and "Hypertension" not in have:
        have.append("Hypertension")
    if "Heart Disease" in have and RNG.random() < 0.45 and "Dyslipidemia" not in have:
        have.append("Dyslipidemia")
    if "Iron Deficiency" in have and "Anemia" not in have and RNG.random() < 0.7:
        have.append("Anemia")
    if "Chronic Kidney Disease" in have and "Anemia" not in have and RNG.random() < 0.5:
        have.append("Anemia")

    # Mutually exclusive pairs
    if "Hypothyroidism" in have and "Hyperthyroidism" in have:
        have.remove("Hyperthyroidism")
    if "Diabetes" in have and "Prediabetes" in have:
        have.remove("Prediabetes")

    return have if have else ["Healthy"]


def build_patient(idx):
    diseases = assign_diseases()

    # Start from a healthy baseline, then apply each disease's effect
    effects = {}
    for d in diseases:
        for feat, (m, s) in DISEASE_EFFECTS.get(d, {}).items():
            if feat in effects:  # two diseases hit the same lab -> average them
                pm, ps = effects[feat]
                effects[feat] = ((pm + m) / 2, max(ps, s))
            else:
                effects[feat] = (m, s)

    row = {}
    for f in FEATURES:
        m, s = effects.get(f, (None, None))
        row[f] = round(sample_lab(f, m, s), 2)

    # Identifiers (will be DROPPED in preprocessing - they add zero signal)
    row["Patient_ID"] = f"CP{100000 + idx}"
    row["Patient_Name"] = f"Patient_{idx}"

    row["Age"] = int(np.clip(RNG.normal(43, 15), 18, 88))
    row["Gender"] = RNG.choice(["Male", "Female"])

    # Categorical clinical observations, loosely tied to the true condition
    if "Iron Deficiency" in diseases or "Thalassemia" in diseases:
        row["Morphology"] = "Microcytic Hypochromic"
    elif "Vitamin B12 Deficiency" in diseases:
        row["Morphology"] = "Macrocytic"
    elif "Anemia" in diseases:
        row["Morphology"] = "Normocytic Normochromic"
    else:
        row["Morphology"] = RNG.choice(MORPHOLOGY, p=[.25, .1, .05, .1, .5])

    row["ECG_Findings"] = (RNG.choice(ECG[:4]) if "Heart Disease" in diseases
                           else RNG.choice(ECG, p=[.55, .05, .05, .05, .30]))
    row["CT_Scan"] = ("Fatty Infiltration" if "Fatty Liver" in diseases
                      else RNG.choice(CT_SCAN, p=[.35, .05, .5, .1]))
    row["Remarks"] = RNG.choice(REMARKS)

    row["Condition"] = ", ".join(diseases)
    return row


def inject_data_quality_issues(df):
    """
    Deliberately dirty the data so the preprocessing phase is meaningful.
    This mirrors what real lab exports actually look like.
    """
    n = len(df)

    # (a) ~4% missing values scattered across lab columns
    for f in FEATURES:
        idx = RNG.choice(n, size=int(n * RNG.uniform(0.01, 0.06)), replace=False)
        df.loc[idx, f] = np.nan

    # (b) numbers stored as text  -> forces pd.to_numeric() in preprocessing
    df["Blood_Glucose_Fasting"] = df["Blood_Glucose_Fasting"].astype(object)
    idx = RNG.choice(n, size=int(n * 0.03), replace=False)
    df.loc[idx, "Blood_Glucose_Fasting"] = [
        f"{v}" if pd.notna(v) else v for v in df.loc[idx, "Blood_Glucose_Fasting"]
    ]

    # (c) junk strings that must become NaN
    df["Creatinine"] = df["Creatinine"].astype(object)
    idx = RNG.choice(n, size=40, replace=False)
    df.loc[idx, "Creatinine"] = list(RNG.choice(["N/A", "--", "Not Done", "pending"], size=40))

    # (d) impossible outliers -> justifies the outlier-removal step
    idx = RNG.choice(n, size=12, replace=False)
    df.loc[idx, "HbA1C"] = RNG.uniform(28, 42, size=12).round(1)   # HbA1c of 35% is impossible

    # (e) duplicate records
    dupes = df.sample(25, random_state=7)
    df = pd.concat([df, dupes], ignore_index=True)
    return df


if __name__ == "__main__":
    print("Generating patients...")
    rows = [build_patient(i) for i in range(N_PATIENTS)]
    df = pd.DataFrame(rows)

    column_order = (["Patient_ID", "Patient_Name", "Age", "Gender"] + FEATURES +
                    ["Morphology", "ECG_Findings", "CT_Scan", "Remarks", "Condition"])
    df = df[column_order]

    df = inject_data_quality_issues(df)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/carepulse_dataset.csv", index=False)

    print(f"Saved data/carepulse_dataset.csv  shape={df.shape}")
    print("\nDisease frequency (label counts):")
    counts = {}
    for c in df["Condition"]:
        for d in str(c).split(", "):
            counts[d] = counts.get(d, 0) + 1
    for d, c in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {d:<26} {c}")
