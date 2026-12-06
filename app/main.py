"""
CarePulse AI - FastAPI application
-----------------------------------
WHY FASTAPI, AND WHY THIS IS BETTER THAN THE NODE VERSION

The earlier design was Node/Express calling Python through subprocess.spawn().
That worked, but it carried real costs:

  - Every request paid ~200ms of interpreter startup
  - The model was reloaded from disk on EVERY prediction
  - Data crossed a process boundary as JSON and had to be re-parsed
  - Failures had to be inferred from exit codes and stderr scraping
  - Two runtimes to install, deploy and monitor

Because the ML layer is Python and the web layer is now Python, all of that
disappears. The API imports the model directly. Artefacts load ONCE at
startup and stay in memory. A failure is a normal Python exception with a
real traceback, not an exit code.

This is the single biggest architectural improvement in the project, and it
came from removing a component rather than adding one.

WHAT FASTAPI GIVES US OVER FLASK
  - Automatic request validation through Pydantic
  - Interactive API documentation at /docs, generated from the code
  - Async request handling
  - Type hints that are actually enforced at the boundary

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""

import os
import sys
import time
import uuid
import shutil
import tempfile
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

# The ML layer is imported directly - no subprocess, no serialisation
ML_DIR = Path(__file__).resolve().parent.parent / "ml"
sys.path.insert(0, str(ML_DIR))

from extraction_agent import extract_with_agent          # noqa: E402
import predict as risk_model                              # noqa: E402

from .services import store                               # noqa: E402
from .services.recommendation import recommend_policies   # noqa: E402
from .services.narrator import narrate_all                # noqa: E402

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "10"))
MIN_PARAMETERS_REQUIRED = 5

_artifacts: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the model ONCE at startup rather than on every request.
    Under the old subprocess design this was impossible - each spawned
    process had to re-read 50MB of pickles from disk before it could
    predict anything.
    """
    backend = store.init_db()
    print(f"[startup] data backend: {backend}")

    t0 = time.time()
    model, scaler, mlb, meta = risk_model.load_artifacts()
    _artifacts.update(model=model, scaler=scaler, mlb=mlb, meta=meta)
    print(f"[startup] model loaded in {time.time()-t0:.2f}s "
          f"({len(meta['diseases'])} diseases, "
          f"{len(meta['feature_names'])} features)")
    yield
    _artifacts.clear()


app = FastAPI(
    title="CarePulse AI",
    description="Reads a pathology report, estimates health risk, and matches "
                "insurance cover. The model estimates; deterministic rules decide.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.environ.get("CORS_ORIGIN", "*")],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===========================================================================
# Schemas - FastAPI validates these automatically, so no hand-written checks
# ===========================================================================
class ParameterRequest(BaseModel):
    parameters: Dict[str, float] = Field(
        ..., description="Lab values keyed by canonical feature name")
    age: Optional[int] = Field(None, ge=1, le=120)
    gender: Optional[str] = None


# ===========================================================================
# Upload validation - the same six layers the Node version had
# ===========================================================================
def _validate_pdf(upload: UploadFile, raw: bytes):
    """
    1. extension  2. MIME type  3. magic number  4. size cap
    The magic-number check matters most: an attacker can rename evil.exe to
    evil.pdf and spoof the Content-Type header, but cannot fake the %PDF-
    file signature without the file actually being a PDF.
    """
    if not (upload.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF lab reports are accepted.")
    if upload.content_type not in ("application/pdf", "application/x-pdf"):
        raise HTTPException(400, "Only PDF lab reports are accepted.")
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"That file is too large. Maximum is {MAX_UPLOAD_MB}MB.")
    if not raw.startswith(b"%PDF-"):
        raise HTTPException(400, "That file is not a valid PDF.")


@app.get("/api/health")
def health():
    return {
        "success": True,
        "service": "carepulse-ai",
        "model_loaded": "model" in _artifacts,
        "data_backend": store.backend(),
    }


@app.post("/api/reports/analyse")
async def analyse_report(
    report: UploadFile = File(...),
    age: Optional[int] = Form(None),
    gender: Optional[str] = Form(None),
):
    """
    The full pipeline:
      1. validate the upload
      2. agentic extraction (validates itself, retries, escalates)
      3. guard: escalation or too few parameters -> stop
      4. risk estimation
      5. deterministic eligibility rules + policy ranking
      6. LLM narration of the decisions already made
      7. delete the PDF, always
    """
    started = time.time()
    raw = await report.read()
    _validate_pdf(report, raw)

    # Randomised filename - never trust the client-supplied one, because
    # "../../etc/passwd" is a valid string
    tmp_dir = Path(tempfile.gettempdir()) / "carepulse"
    tmp_dir.mkdir(exist_ok=True)
    tmp_path = tmp_dir / f"{uuid.uuid4().hex}.pdf"

    try:
        tmp_path.write_bytes(raw)

        # ---- STEP 2: agentic extraction ---------------------------------
        extraction = extract_with_agent(str(tmp_path))
        parameters = extraction["parameters"]
        found = len(parameters)

        # ---- STEP 3a: the agent asked for a human -----------------------
        # We do NOT score an unverified report. A risk assessment built on
        # unverified values is worse than no assessment, because it looks
        # authoritative.
        if extraction.get("escalation"):
            esc = extraction["escalation"]
            return JSONResponse(status_code=202, content={
                "success": False,
                "status": "manual_review",
                "error": "We could not verify some values on this report, so it "
                         "has been sent for manual review.",
                "reason": esc["reason"],
                "contradictions": esc.get("contradictions", {}),
                "failed_fields": esc.get("failed_fields", {}),
                "strategies_attempted": esc["strategies_attempted"],
                "parameters_found": found,
                "audit_trail": extraction["audit_trail"],
            })

        # ---- STEP 3b: not enough data to be responsible -----------------
        if found < MIN_PARAMETERS_REQUIRED:
            return JSONResponse(status_code=422, content={
                "success": False,
                "error": f"We could only read {found} test values from this "
                         f"report, which is not enough for a reliable "
                         f"assessment. Please upload a complete pathology report.",
                "parameters_found": found,
            })

        if age:
            parameters["Age"] = age
        if gender:
            parameters["Gender"] = gender

        # ---- STEP 4: risk estimation (in-process, model already loaded) --
        prediction = risk_model.predict(parameters)

        # ---- STEP 5: deterministic rules decide -------------------------
        try:
            insurance = recommend_policies(prediction["predicted_conditions"])
        except Exception as e:
            # A data problem must not destroy the health assessment the user
            # already waited for. Degrade gracefully.
            print(f"[analyse] recommendation failed: {e}")
            insurance = {"basis": "unavailable", "recommendations": [],
                         "message": "Policy suggestions are temporarily unavailable."}

        # ---- STEP 6: narrate the decisions, never make them -------------
        if insurance.get("recommendations"):
            try:
                insurance["recommendations"] = narrate_all(insurance["recommendations"])
            except Exception as e:
                print(f"[analyse] narration failed: {e}")

        elapsed_ms = int((time.time() - started) * 1000)

        store.save_report({
            "file_name": report.filename,
            "parameters_found": found,
            "parameters": parameters,
            "predictions": prediction["predicted_conditions"],
            "processing_time_ms": elapsed_ms,
        })

        return {
            "success": True,
            "extraction": {
                "parameters_found": found,
                "fields_present_on_report": extraction["stats"]["fields_present_on_report"],
                "coverage_pct": extraction["stats"]["coverage_pct"],
                "attempts_used": extraction["attempts_used"],
                "mean_confidence": extraction["mean_confidence"],
                "audit_trail": extraction["audit_trail"],
                "parameters": parameters,
                "confidence": extraction["confidence"],
            },
            "assessment": {
                "conditions": prediction["predicted_conditions"],
                "healthy_probability": prediction["healthy_probability"],
                "parameters_imputed": prediction["parameters_imputed"],
                "rules_cross_check": prediction.get("rules_cross_check"),
                "model_metrics": prediction["model_metrics"],
            },
            "insurance": insurance,
            "processing_time_ms": elapsed_ms,
            "disclaimer": prediction["disclaimer"],
        }

    finally:
        # ALWAYS delete the uploaded medical document, on both the success
        # and the failure path. Privacy first, disk space second.
        tmp_path.unlink(missing_ok=True)


@app.post("/api/reports/predict")
def predict_from_values(req: ParameterRequest):
    """Score raw lab values without a PDF - useful for testing and demos."""
    params = dict(req.parameters)
    if req.age:
        params["Age"] = req.age
    if req.gender:
        params["Gender"] = req.gender

    prediction = risk_model.predict(params)
    insurance = recommend_policies(prediction["predicted_conditions"])
    if insurance.get("recommendations"):
        insurance["recommendations"] = narrate_all(insurance["recommendations"])
    return {"success": True, "assessment": prediction, "insurance": insurance}


@app.get("/api/insurance/policies")
def list_policies(disease: Optional[str] = None, limit: int = 50):
    policies = store.get_policies([disease] if disease else None)
    policies.sort(key=lambda p: -(p.get("claimSettlementRatio") or 0))
    return {"success": True, "count": len(policies), "policies": policies[:limit]}


@app.get("/api/insurance/treatment-costs")
def list_costs():
    costs = store.get_treatment_costs()
    costs.sort(key=lambda c: -c["avgAnnualCostINR"])
    return {"success": True, "costs": costs}


@app.get("/api/rules")
def list_rules():
    """
    Expose the eligibility rules themselves. If a decision must be auditable,
    the rule table has to be inspectable.
    """
    from .services.eligibility_rules import (ELIGIBILITY_RULES, RULES_VERSION,
                                             RISK_BANDS, PRE_EXISTING_THRESHOLD)
    return {
        "success": True,
        "rules_version": RULES_VERSION,
        "pre_existing_threshold": PRE_EXISTING_THRESHOLD,
        "risk_bands": [{"id": i, "min_probability": m, "band": b}
                       for i, m, b in RISK_BANDS],
        "eligibility_rules": [
            {"id": r.id, "description": r.description, "severity": r.severity}
            for r in ELIGIBILITY_RULES
        ],
    }
