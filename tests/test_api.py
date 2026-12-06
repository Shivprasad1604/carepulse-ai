"""
API contract tests. Need trained artefacts in ml/models/ (run ml/train_model.py).
Run:  pytest -q
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

SAMPLES = Path(__file__).resolve().parent.parent / "ml" / "sample_reports"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:   # context manager runs the lifespan (model load)
        yield c


def _upload(client, name, content_type="application/pdf", raw=None):
    data = raw if raw is not None else (SAMPLES / name).read_bytes()
    return client.post("/api/reports/analyse",
                       files={"report": (name, data, content_type)})


def test_health_reports_model_loaded(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["success"] and body["model_loaded"]


@pytest.mark.parametrize("name", ["report_diabetic.pdf", "report_healthy.pdf",
                                  "report_anemia.pdf"])
def test_clean_reports_are_analysed(client, name):
    r = _upload(client, name)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["success"]
    assert body["extraction"]["parameters_found"] >= 5
    assert "assessment" in body and "insurance" in body


@pytest.mark.parametrize("name", ["broken_unreadable.pdf", "broken_contradictory.pdf"])
def test_broken_reports_escalate_without_a_score(client, name):
    r = _upload(client, name)
    assert r.status_code == 202, r.text
    assert "assessment" not in r.json()


def test_rejects_non_pdf_extension(client):
    r = _upload(client, "evil.exe", "application/pdf", raw=b"%PDF-1.4 fake")
    assert r.status_code == 400


def test_rejects_spoofed_pdf_without_magic_bytes(client):
    r = _upload(client, "evil.pdf", "application/pdf", raw=b"MZ\x90\x00not a pdf")
    assert r.status_code == 400


def test_predict_from_values_flags_diabetic_markers(client):
    r = client.post("/api/reports/predict", json={
        "parameters": {"HbA1C": 9.1, "Blood_Glucose_Fasting": 182,
                       "Blood_Glucose_PP": 265},
        "age": 52, "gender": "Male"})
    assert r.status_code == 200, r.text
    names = [c["disease"] if isinstance(c, dict) else c
             for c in r.json()["assessment"]["predicted_conditions"]]
    assert any("Diabet" in str(n) for n in names), names


@pytest.mark.parametrize("route", ["/api/insurance/policies",
                                   "/api/insurance/treatment-costs",
                                   "/api/rules"])
def test_reference_routes(client, route):
    r = client.get(route)
    assert r.status_code == 200 and r.json()["success"]
