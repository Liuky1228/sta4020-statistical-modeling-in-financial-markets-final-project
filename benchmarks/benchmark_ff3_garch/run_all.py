"""Run the full FF3-fixed + GARCH(1,1) benchmark pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_ff3_garch.run_benchmark import main as run_benchmark
from benchmark_ff3_garch.run_garch import main as run_garch
from benchmark_ff3_garch.run_phase1 import main as run_phase1


if __name__ == "__main__":
    run_phase1()
    run_garch()
    run_benchmark()
