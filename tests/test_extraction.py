"""
Extraction accuracy must stay at 100% on the labelled sample reports.
Wraps ml/evaluate_extraction.py so the documented benchmark gates CI.
"""
import re
import subprocess
import sys
from pathlib import Path

ML = Path(__file__).resolve().parent.parent / "ml"


def test_field_level_accuracy_is_100_percent():
    out = subprocess.run([sys.executable, "evaluate_extraction.py"], cwd=ML,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    m = re.search(r"Field-level accuracy\s*:\s*([\d.]+)%", out.stdout)
    assert m, out.stdout
    assert float(m.group(1)) == 100.0, out.stdout
