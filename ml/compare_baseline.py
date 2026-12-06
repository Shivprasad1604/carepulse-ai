"""
CarePulse AI - BASELINE vs MODEL
--------------------------------
The twenty minutes of work that answers "was ML actually necessary?"

Runs the hand-written clinical rules and the trained Random Forest against
the SAME held-out test set, using the SAME metrics, and prints a per-disease
comparison so we can see exactly where each one wins.

CRITICAL FAIRNESS RULES observed here:
  1. Both are evaluated on the identical 1,000-patient test split
     (same random_state=42, same 80/20 boundary as train_model.py).
  2. The rules NEVER saw the training data - no threshold was tuned on it.
     Tuning thresholds on training data would silently turn the "rules"
     baseline into a fitted model and make the comparison meaningless.
  3. The rules are applied to the RAW, UNSCALED values, because that is how
     a real rules engine would run in production.

Run:  python compare_baseline.py
"""

import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             hamming_loss, accuracy_score, classification_report)

from baseline_rules import predict_rules_frame

DATA = "data/carepulse_dataset.csv"
CATEGORICAL = ["Gender", "Morphology", "ECG_Findings", "CT_Scan", "Remarks"]
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Rebuild the dataset EXACTLY as train_model.py did, so the split matches
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA).drop_duplicates().reset_index(drop=True)
df = df.drop(columns=["Patient_ID", "Patient_Name"])

numeric_cols = [c for c in df.columns if c not in CATEGORICAL + ["Condition"]]
for c in numeric_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

PHYS = {"HbA1C": (3.0, 20.0), "Hemoglobin": (3.0, 22.0), "Creatinine": (0.1, 15.0),
        "Platelet_Count": (5000, 1_000_000), "WBC_Count": (500, 100_000),
        "Systolic_BP": (70, 250), "Diastolic_BP": (40, 150)}
for col, (lo, hi) in PHYS.items():
    df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

# Keep a RAW copy for the rules engine before any encoding/scaling
raw = df.copy()

# Fill missing the same way the model pipeline does, so neither side gets an
# unfair advantage from missing data handling
meta = json.load(open("models/metadata.json"))
for c in meta["median_columns"]:
    raw[c] = raw[c].fillna(meta["medians"][c])
knn = joblib.load("models/knn_imputer.pkl")
raw[meta["knn_columns"]] = knn.transform(raw[meta["knn_columns"]])

# Model-side features
enc = pd.get_dummies(raw, columns=CATEGORICAL, drop_first=True, dtype=int)
y_raw = enc["Condition"].apply(lambda s: [x.strip() for x in str(s).split(",")])
mlb_ref = joblib.load("models/label_binarizer.pkl")
Y = mlb_ref.transform(y_raw)
X = enc.drop(columns=["Condition"])[meta["feature_names"]]

idx = np.arange(len(X))
_, idx_test, _, Y_test = train_test_split(
    idx, Y, test_size=0.20, random_state=RANDOM_STATE)

X_test = X.iloc[idx_test]
raw_test = raw.iloc[idx_test]

print(f"Test set: {len(idx_test)} patients\n")

# ---------------------------------------------------------------------------
# 1. RULES BASELINE
# ---------------------------------------------------------------------------
rule_sets = predict_rules_frame(raw_test)
# Restrict to labels the model knows, so the comparison is like for like
known = set(mlb_ref.classes_)
rule_sets = [s & known if (s & known) else {"Healthy"} for s in rule_sets]
Y_rules = mlb_ref.transform(rule_sets)

# ---------------------------------------------------------------------------
# 2. RANDOM FOREST
# ---------------------------------------------------------------------------
model = joblib.load("models/risk_model.pkl")
scaler = joblib.load("models/scaler.pkl")
Y_model = model.predict(scaler.transform(X_test))


def score(name, Yt, Yp):
    return {
        "name": name,
        "label_acc": (1 - hamming_loss(Yt, Yp)) * 100,
        "exact": accuracy_score(Yt, Yp) * 100,
        "p_micro": precision_score(Yt, Yp, average="micro", zero_division=0) * 100,
        "r_micro": recall_score(Yt, Yp, average="micro", zero_division=0) * 100,
        "f1_micro": f1_score(Yt, Yp, average="micro", zero_division=0) * 100,
        "p_macro": precision_score(Yt, Yp, average="macro", zero_division=0) * 100,
        "r_macro": recall_score(Yt, Yp, average="macro", zero_division=0) * 100,
        "f1_macro": f1_score(Yt, Yp, average="macro", zero_division=0) * 100,
    }


rules_s = score("Rules baseline", Y_test, Y_rules)
model_s = score("Random Forest", Y_test, Y_model)

print("=" * 78)
print("HEAD TO HEAD  (same 1,000 held-out patients)")
print("=" * 78)
hdr = f"{'Metric':<34}{'Rules':>12}{'Random Forest':>16}{'Delta':>12}"
print(hdr)
print("-" * 78)
for key, label in [
    ("label_acc", "Label-wise accuracy"),
    ("exact",     "Exact-match accuracy"),
    ("p_micro",   "Precision (micro)"),
    ("r_micro",   "Recall (micro)"),
    ("f1_micro",  "F1 (micro)"),
    ("p_macro",   "Precision (macro)"),
    ("r_macro",   "Recall (macro)"),
    ("f1_macro",  "F1 (macro)"),
]:
    r, m = rules_s[key], model_s[key]
    print(f"{label:<34}{r:>11.2f}%{m:>15.2f}%{m-r:>+11.2f}")

# ---------------------------------------------------------------------------
# 3. PER-DISEASE: where does each approach win?
# ---------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PER-DISEASE F1  (which approach wins each label)")
print("=" * 78)
print(f"{'Disease':<26}{'Support':>8}{'Rules':>9}{'Model':>9}{'Delta':>9}  Winner")
print("-" * 78)

rows = []
for i, disease in enumerate(mlb_ref.classes_):
    support = int(Y_test[:, i].sum())
    fr = f1_score(Y_test[:, i], Y_rules[:, i], zero_division=0) * 100
    fm = f1_score(Y_test[:, i], Y_model[:, i], zero_division=0) * 100
    rows.append((disease, support, fr, fm))

for disease, support, fr, fm in sorted(rows, key=lambda x: -(x[3] - x[2])):
    delta = fm - fr
    winner = "MODEL" if delta > 3 else ("rules" if delta < -3 else "tie")
    print(f"{disease:<26}{support:>8}{fr:>8.1f}{fm:>9.1f}{delta:>+9.1f}  {winner}")

model_wins = sum(1 for _, _, fr, fm in rows if fm - fr > 3)
rule_wins  = sum(1 for _, _, fr, fm in rows if fr - fm > 3)
ties       = len(rows) - model_wins - rule_wins

print("-" * 78)
print(f"Model wins: {model_wins}   Rules win: {rule_wins}   Tie (<3 F1 apart): {ties}")

# ---------------------------------------------------------------------------
# 4. THE VERDICT
# ---------------------------------------------------------------------------
gap = model_s["f1_micro"] - rules_s["f1_micro"]
print("\n" + "=" * 78)
print("VERDICT")
print("=" * 78)
print(f"Micro-F1 gap: {gap:+.2f} points in favour of "
      f"{'the model' if gap > 0 else 'the rules'}.")
if gap < 5:
    print("The gap is small. Be honest in interview: for this feature set the")
    print("rules-based score performs comparably, and ML is not strictly")
    print("necessary for the SCORING layer.")
else:
    print("The gap is substantial. The model earns its place - point at the")
    print("per-disease table above to show exactly which labels it won on.")

json.dump({"rules": rules_s, "model": model_s,
           "per_disease": [{"disease": d, "support": s, "rules_f1": fr,
                            "model_f1": fm} for d, s, fr, fm in rows]},
          open("models/baseline_comparison.json", "w"), indent=2)
print("\nSaved -> models/baseline_comparison.json")
