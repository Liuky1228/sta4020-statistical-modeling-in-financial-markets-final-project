"""Build the 60-month rolling FF3 forecast as a robustness comparator."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_ff3_garch.config import OUT, ROLLING_MIN_MONTHS, ROLLING_WINDOW_MONTHS
from benchmark_ff3_garch.data import (
    load_daily_panel,
    load_factors,
    load_membership_by_date,
    monthly_close_matrix,
    monthly_returns_from_closes,
    save_json,
)
from benchmark_ff3_garch.ff3 import validate_yhat
from benchmark_ff3_garch.ff3_rolling import build_yhat_rolling


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    factors = load_factors()
    factor_dates = pd.DatetimeIndex(factors["date"])
    daily = load_daily_panel()
    closes = monthly_close_matrix(daily, factor_dates)
    returns = monthly_returns_from_closes(closes)
    membership = load_membership_by_date()

    print(f"Rolling FF3: window={ROLLING_WINDOW_MONTHS} months, min={ROLLING_MIN_MONTHS}")
    yhat, betas = build_yhat_rolling(returns, factors, membership)
    if yhat.empty:
        raise RuntimeError("No rolling Yhat rows")
    validation = validate_yhat(yhat)
    yhat.to_parquet(OUT / "yhat_ff3_rolling.parquet", index=False)
    betas.to_parquet(OUT / "ff3_betas_rolling.parquet", index=False)
    save_json(OUT / "ff3_validation_rolling.json", validation)

    meta = {
        "variant": "FF3-rolling",
        "window_months": ROLLING_WINDOW_MONTHS,
        "min_months": ROLLING_MIN_MONTHS,
        "yhat_rows": int(len(yhat)),
        "yhat_dates": int(yhat["date"].nunique()),
        "beta_rows": int(len(betas)),
        "first_date": str(yhat["date"].min().date()),
        "last_date": str(yhat["date"].max().date()),
        "validation": validation["summary"],
    }
    save_json(OUT / "rolling_validation.json", meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
