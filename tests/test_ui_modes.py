"""
The UI has two ways to run the pipeline: in-process (standalone) and as a thin
client of the API (the Docker deployment). Both must show the user the same
result for the same report.
"""
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app as api

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "ml" / "sample_reports"


@pytest.fixture(scope="module")
def ui():
    # Executing the script outside `streamlit run` is "bare mode": widgets
    # return their defaults, so nothing is uploaded and only the helper
    # functions are defined.
    spec = importlib.util.spec_from_file_location("carepulse_ui", ROOT / "ui" / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def client():
    with TestClient(api) as c:
        yield c


def _remote(ui, client, monkeypatch, pdf, age, gender):
    def fake_post(url, files=None, data=None, timeout=None):
        return client.post(url.replace("http://api", ""), files=files, data=data)

    monkeypatch.setattr(ui, "API_URL", "http://api")
    monkeypatch.setattr(ui.requests, "post", fake_post)
    return ui.analyse(pdf, "report.pdf", age, gender)


def test_both_modes_agree_on_a_clean_report(ui, client, monkeypatch):
    pdf = (SAMPLES / "report_diabetic.pdf").read_bytes()
    local = ui._analyse_local(pdf, 52, "Male")
    remote = _remote(ui, client, monkeypatch, pdf, 52, "Male")

    assert local["status"] == remote["status"] == "ok"
    assert local["extraction"]["parameters"] == remote["extraction"]["parameters"]
    assert (local["prediction"]["predicted_conditions"]
            == remote["prediction"]["predicted_conditions"])
    assert ([r["policy"]["policyName"] for r in local["insurance"]["recommendations"]]
            == [r["policy"]["policyName"] for r in remote["insurance"]["recommendations"]])


def test_both_modes_escalate_an_unreadable_report(ui, client, monkeypatch):
    pdf = (SAMPLES / "broken_unreadable.pdf").read_bytes()
    local = ui._analyse_local(pdf, 45, "")
    remote = _remote(ui, client, monkeypatch, pdf, 45, "")

    assert local["status"] == remote["status"] == "escalated"
    assert remote["extraction"]["escalation"]["reason"]
    assert remote["extraction"]["audit_trail"]


def test_remote_mode_reports_an_unreachable_api(ui, monkeypatch):
    monkeypatch.setattr(ui, "API_URL", "http://127.0.0.1:9")   # nothing listens
    out = ui.analyse(b"%PDF-1.4", "x.pdf", 40, "")
    assert out["status"] == "error" and "unavailable" in out["message"]
