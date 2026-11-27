"""Frozen configuration for the FF3 + GARCH(1,1) benchmark."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"
OUT = ROOT / "benchmark_ff3_garch" / "outputs"

FACTOR_DIR = ROOT / "CSI800_Monthly_Factor_Data_201001_202610(1)"
FACTOR_FILE = FACTOR_DIR / "monthly_factors.csv"
PANEL_DIR = DATA / "csi800_completion" / "model_inputs"
MEMBERSHIP_FILE = DATA / "csi800_completion" / "downloaded" / "csi800_membership_daily.parquet"

TRAIN_START = "2010-01-01"
TRAIN_END = "2019-12-31"
TEST_START = "2020-01-01"
TEST_END = "2026-12-31"

MIN_TRAIN_MONTHS = 36
USE_ALPHA = True

# Rolling FF3 variant: 60-month window, at least 36 valid monthly observations.
ROLLING_WINDOW_MONTHS = 60
ROLLING_MIN_MONTHS = 36

# Daily panel years needed to build monthly returns from 2010 onward.
PANEL_START_YEAR = 2009
PANEL_END_YEAR = 2026
