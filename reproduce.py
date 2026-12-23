"""Reproduces all the numerical results of the paper:  python reproduce.py

1. scripts/paper_results.py : calibration, numerical study and figures   -> results/
2. scripts/make_tables.py   : LaTeX tables                                -> results/*.tex
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for script in ("paper_results.py", "make_tables.py"):
    print(f"=== {script}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True)
print("All results written in", ROOT / "results")
