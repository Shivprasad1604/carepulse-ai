"""
CarePulse AI - DATA LAYER
--------------------------
Two backends behind one interface.

  MongoDB   - used when MONGO_URI is reachable. Chosen because insurance
              policies have wildly irregular shapes: one plan has maternity
              sub-limits and a room-rent cap, another has three critical-
              illness riders, a third has a disease-wise waiting-period table.
              Relationally that means twenty mostly-NULL columns or half a
              dozen join tables. As documents, each policy holds exactly the
              fields it has, and arrays like diseasesCovered are native
              instead of needing a junction table.

  JSON file - automatic fallback so the project runs with zero
              infrastructure. Same interface, so nothing above this layer
              changes.

The trade-off worth admitting: we give up JOINs and database-level schema
enforcement. We compensate with validation at the application layer.
"""

import os
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
POLICIES_FILE = DATA_DIR / "policies.json"
COSTS_FILE = DATA_DIR / "treatment_costs.json"

_mongo_db = None
_backend = "json"


def init_db():
    """Try MongoDB; fall back to JSON silently."""
    global _mongo_db, _backend
    uri = os.environ.get("MONGO_URI")
    if uri:
        try:
            from pymongo import MongoClient
            client = MongoClient(uri, serverSelectionTimeoutMS=1500)
            client.admin.command("ping")
            _mongo_db = client.get_database("carepulse")
            _backend = "mongodb"
        except Exception as e:
            print(f"[db] MongoDB unavailable ({e}); using JSON store")
            _backend = "json"
    return _backend


def backend():
    return _backend


def _load_json(path):
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def get_policies(diseases=None):
    """
    Fetch policies, optionally only those covering at least one of `diseases`.
    In MongoDB this uses the diseasesCovered index, so it is not a full
    collection scan on every report upload.
    """
    if _backend == "mongodb":
        query = {"diseasesCovered": {"$in": diseases}} if diseases else {}
        return list(_mongo_db.policies.find(query, {"_id": 0}))

    policies = _load_json(POLICIES_FILE)
    if not diseases:
        return policies
    return [p for p in policies
            if any(d in p.get("diseasesCovered", []) for d in diseases)]


def get_treatment_costs(diseases=None):
    if _backend == "mongodb":
        query = {"disease": {"$in": diseases}} if diseases else {}
        return list(_mongo_db.treatment_costs.find(query, {"_id": 0}))

    costs = _load_json(COSTS_FILE)
    if not diseases:
        return costs
    return [c for c in costs if c["disease"] in diseases]


def save_report(record):
    """
    Persist the RESULT, never the uploaded PDF. Storing raw medical documents
    creates a far larger privacy burden for no functional benefit.
    """
    if _backend == "mongodb":
        _mongo_db.reports.insert_one(record)
        return True
    return False   # JSON mode does not persist reports
