"""
CarePulse AI - Streamlit interface
-----------------------------------
Replaces the React frontend. Pure Python, no build step, no npm.

WHY STREAMLIT RATHER THAN REACT
For a data application whose entire job is "upload a file, show a result",
React was a lot of machinery for very little interaction. Streamlit gives
the same three screens in a fraction of the code, and - the part that
matters - it is the same language as the model, so there is one toolchain
to install and one to deploy.

The honest trade-off, and say it in interview: Streamlit is right for an
internal tool, a demo or an analyst-facing app. If this were a consumer
product with custom branding, offline support and fine-grained interaction,
React would be the correct choice. Picking Streamlit here is a judgement
about what the application actually is, not a claim that it is always better.

Run:  streamlit run ui/app.py
"""

import os
import sys
import tempfile
import uuid
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ml"))

from extraction_agent import extract_with_agent          # noqa: E402
import predict as risk_model                              # noqa: E402
from app.services import store                            # noqa: E402
from app.services.recommendation import recommend_policies  # noqa: E402
from app.services.narrator import narrate_all             # noqa: E402

st.set_page_config(page_title="CarePulse", page_icon="●", layout="centered")

# Reference ranges for the result table. Shown so a number becomes an answer.
REFERENCE = {
    "Hemoglobin": (13.0, 17.0, "g/dL"), "RBC_Count": (4.5, 5.5, "mill/cmm"),
    "WBC_Count": (4000, 11000, "/cmm"), "Platelet_Count": (150000, 410000, "/cmm"),
    "Hematocrit": (40, 50, "%"), "MCV": (83, 101, "fL"), "MCH": (27, 32, "pg"),
    "MCHC": (31.5, 34.5, "g/dL"), "RDW": (11.6, 14.0, "%"),
    "Neutrophils_Pct": (40, 80, "%"), "Lymphocytes_Pct": (20, 40, "%"),
    "Eosinophils_Pct": (1, 6, "%"), "ESR": (0, 15, "mm/hr"),
    "Blood_Glucose_Fasting": (70, 100, "mg/dL"), "Blood_Glucose_PP": (70, 140, "mg/dL"),
    "HbA1C": (4.0, 5.6, "%"), "Total_Cholesterol": (0, 200, "mg/dL"),
    "LDL": (0, 100, "mg/dL"), "HDL": (40, 100, "mg/dL"),
    "Triglycerides": (0, 150, "mg/dL"), "Urea": (15, 40, "mg/dL"),
    "Creatinine": (0.6, 1.3, "mg/dL"), "eGFR": (90, 140, "mL/min"),
    "Uric_Acid": (3.5, 7.2, "mg/dL"), "SGPT_ALT": (0, 40, "U/L"),
    "SGOT_AST": (0, 40, "U/L"), "ALP": (40, 130, "U/L"),
    "Total_Bilirubin": (0.2, 1.2, "mg/dL"), "Albumin": (3.5, 5.2, "g/dL"),
    "TSH": (0.4, 4.0, "uIU/mL"), "T3": (0.8, 2.0, "ng/mL"), "T4": (5.1, 14.1, "ug/dL"),
    "Vitamin_D": (30, 100, "ng/mL"), "Vitamin_B12": (200, 900, "pg/mL"),
    "Ferritin": (30, 400, "ng/mL"), "CRP": (0, 5, "mg/L"),
    "Systolic_BP": (90, 130, "mmHg"), "Diastolic_BP": (60, 85, "mmHg"),
}

LABEL = {
    "Blood_Glucose_Fasting": "Fasting glucose", "Blood_Glucose_PP": "Post-prandial glucose",
    "Platelet_Count": "Platelet count", "WBC_Count": "WBC count", "RBC_Count": "RBC count",
    "Neutrophils_Pct": "Neutrophils", "Lymphocytes_Pct": "Lymphocytes",
    "Eosinophils_Pct": "Eosinophils", "SGPT_ALT": "SGPT (ALT)", "SGOT_AST": "SGOT (AST)",
    "Total_Bilirubin": "Total bilirubin", "Total_Cholesterol": "Total cholesterol",
    "Systolic_BP": "Systolic BP", "Diastolic_BP": "Diastolic BP",
    "Vitamin_D": "Vitamin D", "Vitamin_B12": "Vitamin B12", "Uric_Acid": "Uric acid",
    "HbA1C": "HbA1c",
}

BAND_COLOR = {"Critical": "#A33227", "High": "#C2542B",
              "Moderate": "#A97400", "Low": "#0E6E62"}


API_URL = os.environ.get("CAREPULSE_API_URL", "").rstrip("/")


@st.cache_resource
def boot():
    """
    Load the model once per process, not once per interaction.
    With CAREPULSE_API_URL set (as in the Docker image) the UI is a thin
    client of the FastAPI service and loads no model at all, so a deployment
    holds exactly one copy of the forest in memory.
    """
    if not API_URL:
        store.init_db()
        risk_model.load_artifacts()
    return True


def _analyse_local(pdf_bytes, age, gender):
    """Run the pipeline in-process (standalone mode: streamlit run ui/app.py)."""
    tmp = Path(tempfile.gettempdir()) / f"carepulse_{uuid.uuid4().hex}.pdf"
    tmp.write_bytes(pdf_bytes)
    try:
        extraction = extract_with_agent(str(tmp))
    finally:
        tmp.unlink(missing_ok=True)   # the PDF never persists

    if extraction.get("escalation"):
        return {"status": "escalated", "extraction": extraction}

    params = extraction["parameters"]
    if len(params) < 5:
        return {"status": "error",
                "message": f"Only {len(params)} test values could be read. "
                           f"Please upload a complete pathology report."}

    params["Age"] = age
    if gender:
        params["Gender"] = gender

    prediction = risk_model.predict(params)
    insurance = recommend_policies(prediction["predicted_conditions"])
    if insurance.get("recommendations"):
        insurance["recommendations"] = narrate_all(insurance["recommendations"])
    return {"status": "ok", "extraction": extraction,
            "prediction": prediction, "insurance": insurance}


def _analyse_remote(pdf_bytes, filename, age, gender):
    """Send the PDF to the FastAPI service and adapt its response."""
    try:
        r = requests.post(
            f"{API_URL}/api/reports/analyse",
            files={"report": (filename or "report.pdf", pdf_bytes, "application/pdf")},
            data={"age": age, "gender": gender or ""},
            timeout=300,
        )
        body = r.json()
    except (requests.RequestException, ValueError):
        return {"status": "error",
                "message": "The analysis service is unavailable. Please try again shortly."}

    if r.status_code == 202:
        return {"status": "escalated", "extraction": {
            "escalation": {"reason": body.get("reason", ""),
                           "contradictions": body.get("contradictions", {})},
            "audit_trail": body.get("audit_trail", []),
        }}
    if r.status_code != 200:
        return {"status": "error",
                "message": body.get("error") or body.get("detail")
                           or f"The report could not be processed (HTTP {r.status_code})."}

    ex, a = body["extraction"], body["assessment"]
    return {
        "status": "ok",
        "extraction": {
            "parameters": ex["parameters"],
            "stats": {"parameters_found": ex["parameters_found"]},
            "attempts_used": ex["attempts_used"],
            "mean_confidence": ex["mean_confidence"],
            "audit_trail": ex["audit_trail"],
        },
        "prediction": {
            "predicted_conditions": a["conditions"],
            "rules_cross_check": a.get("rules_cross_check") or {},
            "disclaimer": body["disclaimer"],
        },
        "insurance": body["insurance"],
    }


def analyse(pdf_bytes, filename, age, gender):
    if API_URL:
        return _analyse_remote(pdf_bytes, filename, age, gender)
    return _analyse_local(pdf_bytes, age, gender)


def fmt_inr(n):
    if not n:
        return "-"
    if n >= 10_000_000:
        return f"Rs {n/10_000_000:.2f} Cr"
    if n >= 100_000:
        return f"Rs {n/100_000:.1f} L"
    return f"Rs {n:,}"


boot()

st.title("CarePulse")
st.caption("Read your lab report. See what it means. Find cover that fits.")

uploaded = st.file_uploader("Your lab report (PDF)", type=["pdf"])

c1, c2 = st.columns(2)
age = c1.number_input("Age", min_value=1, max_value=120, value=45)
gender = c2.selectbox("Sex", ["", "Male", "Female"])

if uploaded and st.button("Read my report", type="primary"):
    with st.spinner("Reading the report and assessing risk..."):
        result = analyse(uploaded.getvalue(), uploaded.name, age, gender)

    if result["status"] == "error":
        st.error(result["message"])
        st.stop()

    extraction = result["extraction"]

    # ---- The agent asked for a human -----------------------------------
    if result["status"] == "escalated":
        esc = extraction["escalation"]
        st.error("This report has been sent for manual review.")
        st.write(f"**Why:** {esc['reason']}")

        for field, why in esc.get("contradictions", {}).items():
            st.warning(f"**{field}** — {why}")

        with st.expander("What the system tried"):
            for step in extraction["audit_trail"]:
                st.write(f"{step['attempt']}. `{step['strategy']}` — "
                         f"{step.get('accepted', 0)} accepted, "
                         f"{step.get('rejected', 0)} rejected → "
                         f"{step.get('decision', '')}")
        st.stop()

    params = extraction["parameters"]
    prediction = result["prediction"]
    insurance = result["insurance"]

    # ---- Extraction summary ----------------------------------------
    m1, m2, m3 = st.columns(3)
    m1.metric("Values read", extraction["stats"]["parameters_found"])
    m2.metric("Attempts", extraction["attempts_used"])
    m3.metric("Mean confidence", f"{extraction['mean_confidence']:.0%}")

    # ---- Assessment -------------------------------------------------
    st.subheader("Assessment")
    conditions = prediction["predicted_conditions"]

    if not conditions:
        st.success("Nothing crossed the reporting threshold in this report.")
    else:
        for c in conditions:
            col_a, col_b = st.columns([3, 1])
            colour = BAND_COLOR.get(c["risk_band"], "#545C60")
            col_a.markdown(
                f"<span style='border-left:3px solid {colour};padding-left:8px'>"
                f"{c['disease']}</span>", unsafe_allow_html=True)
            col_b.markdown(f"**{c['risk_percent']}%** · {c['risk_band']}")
            st.progress(min(1.0, c["probability"]))

    # ---- Independent rules cross-check ------------------------------
    cc = prediction.get("rules_cross_check", {})
    if cc.get("available") and cc.get("model_missed"):
        st.info(
            "**Second opinion:** deterministic clinical thresholds also "
            f"flagged **{', '.join(cc['model_missed'])}**, which the model "
            "did not. Worth raising with a doctor."
        )

    # ---- Parameter table --------------------------------------------
    st.subheader("What your report says")
    rows = []
    for key, value in params.items():
        if key not in REFERENCE:
            continue
        low, high, unit = REFERENCE[key]
        state = "Low" if value < low else ("High" if value > high else "Normal")
        rows.append({
            "Test": LABEL.get(key, key.replace("_", " ")),
            "Result": f"{value:,g} {unit}",
            "Normal range": f"{low}-{high}",
            "Status": state,
        })
    flagged = sum(1 for r in rows if r["Status"] != "Normal")
    st.caption(f"{flagged} of {len(rows)} values fall outside the normal range")
    st.dataframe(rows, use_container_width=True, hide_index=True)

    # ---- Insurance ---------------------------------------------------
    st.subheader("Cover that fits these risks")
    if insurance.get("estimated_treatment_exposure_inr"):
        st.caption("Estimated treatment exposure for the flagged conditions: "
                   + fmt_inr(insurance["estimated_treatment_exposure_inr"]))

    for i, rec in enumerate(insurance.get("recommendations", []), start=1):
        p = rec["policy"]
        elig = rec["eligibility"]
        with st.container(border=True):
            head, score = st.columns([3, 1])
            head.markdown(f"**{p['policyName']}**  \n{p['insurer']} · {p.get('planType','')}")
            if rec["score"] is not None:
                score.metric("Suitability", f"{rec['score']}/100")

            if rec.get("explanation"):
                st.write(rec["explanation"]["text"])

            f1, f2, f3, f4 = st.columns(4)
            f1.caption(f"**Waiting**  \n{p.get('preExistingWaitingMonths')} months")
            f2.caption(f"**Cover to**  \n{fmt_inr(max(p.get('sumInsuredOptions') or [0]))}")
            f3.caption(f"**Claims**  \n{p.get('claimSettlementRatio')}%")
            f4.caption(f"**Co-pay**  \n{p.get('coPayPercent') or 0}%")

            if not elig["eligible"]:
                st.warning("An adviser will review this one before anything is decided.")

            if elig["findings"]:
                with st.expander(f"Why — {len(elig['findings'])} rule(s) applied"):
                    for f in elig["findings"]:
                        st.write(f"`{f['rule_id']}` ({f['severity']}) — {f['detail']}")

    st.caption(prediction["disclaimer"])

    with st.expander("How the report was read"):
        for step in extraction["audit_trail"]:
            st.write(f"{step['attempt']}. `{step['strategy']}` — "
                     f"{step.get('accepted', 0)} accepted, "
                     f"{step.get('rejected', 0)} rejected → "
                     f"{step.get('decision', '')}")


st.divider()
st.caption("CarePulse is a study project, not a medical device. "
           "Uploaded PDFs are deleted immediately after processing.")
