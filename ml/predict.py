"""
CarePulse AI - Prediction Service
---------------------------------
Takes the STRUCTURED parameters produced by extract_report.py and returns
disease risk probabilities.

THE GOLDEN RULE OF INFERENCE:
Whatever transformation was applied during training must be applied here in
the SAME ORDER with the SAME fitted objects. That is why train_model.py saves
the scaler, the imputer, the label binarizer AND the exact column order.
If the column order differs by even one position, every prediction is garbage.

A real report will rarely contain all 38 tests (a patient may only do a CBC).
Missing tests are filled with the TRAINING median - not zero. Zero would mean
"this patient has a haemoglobin of 0", which is a corpse, not a missing value.

Usage:
    python predict.py '{"Hemoglobin": 11.2, "HbA1C": 8.4, ...}'
    python predict.py --file params.json
    -> prints JSON to stdout (read by the Node.js backend)
"""

import sys
import json
import os
import functools
import numpy as np
import pandas as pd
import joblib

from baseline_rules import predict_rules

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")

# A prediction below this probability is not shown to the user at all.
REPORT_THRESHOLD = 0.30

RISK_BANDS = [
    (0.75, "Critical"),
    (0.55, "High"),
    (0.35, "Moderate"),
    (0.00, "Low"),
]


@functools.lru_cache(maxsize=1)
def load_artifacts():
    """Loaded once per process and reused: the forest is ~50MB on disk and
    several times that in memory, so reloading it per request doubles peak
    memory and adds seconds of latency."""
    model  = joblib.load(os.path.join(MODEL_DIR, "risk_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    mlb    = joblib.load(os.path.join(MODEL_DIR, "label_binarizer.pkl"))
    with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
        meta = json.load(f)
    return model, scaler, mlb, meta


def build_feature_row(params, meta):
    """
    Rebuild the exact 1-row feature frame the model expects.

    params: dict of {canonical_lab_name: value} from extract_report.py
            (may also contain Age / Gender / Morphology / ECG_Findings /
             CT_Scan / Remarks)
    """
    feature_names = meta["feature_names"]
    medians = meta["medians"]

    row = {}
    filled_from_median = []

    for col in feature_names:
        if col in params and params[col] is not None:
            row[col] = float(params[col])
            continue

        # One-hot columns look like "Gender_Male" or "Morphology_Macrocytic"
        if "_" in col and any(col.startswith(c + "_") for c in meta["categorical"]):
            base, _, category = col.partition("_")
            # find which categorical prefix this belongs to
            for c in meta["categorical"]:
                if col.startswith(c + "_"):
                    base, category = c, col[len(c) + 1:]
                    break
            row[col] = 1 if str(params.get(base, "")).strip() == category else 0
            continue

        # A genuine lab value the report did not contain
        row[col] = medians.get(col, 0.0)
        filled_from_median.append(col)

    X = pd.DataFrame([row])[feature_names]
    return X, filled_from_median


def band_for(p):
    for cutoff, name in RISK_BANDS:
        if p >= cutoff:
            return name
    return "Low"


def cross_check(params, model_conditions):
    """
    SAFETY NET: run the deterministic clinical rules alongside the model and
    report where they disagree.

    WHY THIS EXISTS
    The rules baseline scored 22 F1 points below the model overall, so it is
    not good enough to make decisions. But it is completely independent of
    the model, so it is a genuine second opinion. Two disagreement types
    matter for different reasons:

      MODEL_MISSED  - a hard diagnostic threshold was crossed (e.g. HbA1c
                      above 6.5) but the model did not flag the disease.
                      This is the dangerous direction in healthcare, so it
                      is surfaced to the user as a prompt to see a doctor.

      RULES_ONLY    - the rules fired but the model did not. Usually the
                      rules over-firing on a value that just crossed a line
                      while the rest of the panel disagrees. Logged, not
                      shown, because the rules' precision is only 57.6%.

    This layer never overrides the model. It annotates.
    """
    try:
        rule_set = predict_rules(pd.Series(params))
    except Exception:
        return {"available": False}

    rule_set.discard("Healthy")
    model_set = {c["disease"] for c in model_conditions}

    return {
        "available": True,
        "rules_flagged": sorted(rule_set),
        "agreement": sorted(rule_set & model_set),
        "model_missed": sorted(rule_set - model_set),
        "model_only": sorted(model_set - rule_set),
        "note": ("Deterministic clinical thresholds run as an independent "
                 "second opinion. They do not override the model."),
    }


def predict(params):
    model, scaler, mlb, meta = load_artifacts()
    X, imputed = build_feature_row(params, meta)
    X_scaled = scaler.transform(X)

    # MultiOutputClassifier.predict_proba returns a list of (n,2) arrays,
    # one per disease. We want column 1 = P(has disease).
    proba_list = model.predict_proba(X_scaled)
    probs = np.array([p[0][1] for p in proba_list])

    diseases = list(mlb.classes_)

    all_scores = []
    for d, p in zip(diseases, probs):
        all_scores.append({
            "disease": d,
            "probability": round(float(p), 4),
            "risk_percent": round(float(p) * 100, 1),
            "risk_band": band_for(float(p)),
        })
    all_scores.sort(key=lambda x: -x["probability"])

    flagged = [s for s in all_scores
               if s["probability"] >= REPORT_THRESHOLD and s["disease"] != "Healthy"]

    healthy_score = next((s for s in all_scores if s["disease"] == "Healthy"), None)
    checks = cross_check(params, flagged)

    return {
        "success": True,
        "predicted_conditions": flagged,
        "rules_cross_check": checks,
        "top_5_all": all_scores[:5],
        "healthy_probability": healthy_score["probability"] if healthy_score else None,
        "parameters_used": len(params),
        "parameters_imputed": len(imputed),
        "imputed_features": imputed[:10],
        "threshold": REPORT_THRESHOLD,
        "model_metrics": meta["metrics"],
        "disclaimer": ("This is an AI-generated preliminary risk assessment, "
                       "not a medical diagnosis. Consult a qualified doctor."),
    }


if __name__ == "__main__":
    try:
        if len(sys.argv) >= 3 and sys.argv[1] == "--file":
            with open(sys.argv[2]) as f:
                payload = json.load(f)
        elif len(sys.argv) >= 2:
            payload = json.loads(sys.argv[1])
        else:
            payload = json.loads(sys.stdin.read())

        # accept either {"parameters": {...}} or a flat dict
        params = payload.get("parameters", payload)
        print(json.dumps(predict(params), indent=2))
    except Exception as e:
        print(json.dumps({"success": False, "error": str(e)}))
        sys.exit(1)
