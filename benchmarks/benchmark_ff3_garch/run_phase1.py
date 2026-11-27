"""Phase 1: build fixed FF3 betas and 2020-2026 Yhat."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_ff3_garch.config import OUT
from benchmark_ff3_garch.data import (
    load_daily_panel,
    load_factors,
    load_membership_by_date,
    long_monthly_returns,
    monthly_close_matrix,
    monthly_returns_from_closes,
    save_json,
)
from benchmark_ff3_garch.ff3 import build_yhat, estimate_betas, factor_premia, test_dates, train_dates, validate_yhat


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    print("Loading factor file...")
    factors = load_factors()
    factor_dates = pd.DatetimeIndex(factors["date"])
    print(f"  {len(factors)} months: {factor_dates.min().date()} to {factor_dates.max().date()}")

    print("Loading daily panels and building monthly closes...")
    daily = load_daily_panel()
    closes = monthly_close_matrix(daily, factor_dates)
    returns = monthly_returns_from_closes(closes)
    print(f"  daily rows={len(daily):,}; monthly matrix={closes.shape}")

    print("Loading historical membership...")
    membership = load_membership_by_date()

    print("Estimating fixed FF3 betas on 2010-2019...")
    betas = estimate_betas(returns, factors)
    print(f"  beta rows={len(betas):,}; median months={betas['n_months'].median():.0f}")

    print("Building 2020-2026 Yhat...")
    yhat = build_yhat(betas, factors, returns, membership)
    print(f"  yhat rows={len(yhat):,}; dates={yhat['date'].nunique()}")

    print("Validating...")
    validation = validate_yhat(yhat)

    monthly_long = long_monthly_returns(closes, returns)
    monthly_long = monthly_long.dropna(subset=["ret"]).reset_index(drop=True)

    monthly_long.to_parquet(OUT / "monthly_returns.parquet", index=False)
    betas.reset_index().to_parquet(OUT / "ff3_betas_fixed.parquet", index=False)
    yhat.to_parquet(OUT / "yhat_ff3_fixed.parquet", index=False)
    factor_premia(factors).rename("value").to_csv(OUT / "factor_premia.csv")

    meta = {
        "factor_file": str(Path("CSI800_Monthly_Factor_Data_201001_202610(1)/monthly_factors.csv")),
        "factor_months": int(len(factors)),
        "factor_start": str(factor_dates.min().date()),
        "factor_end": str(factor_dates.max().date()),
        "train_start": str(train_dates(factors).min().date()),
        "train_end": str(train_dates(factors).max().date()),
        "test_start": str(test_dates(factors).min().date()),
        "test_end": str(test_dates(factors).max().date()),
        "beta_rows": int(len(betas)),
        "yhat_rows": int(len(yhat)),
        "yhat_dates": int(yhat["date"].nunique()),
        "use_alpha": True,
        "validation": validation["summary"],
    }
    save_json(OUT / "ff3_validation.json", {"meta": meta, "monthly": validation["monthly"]})

    print("\nDone.")
    print(json.dumps(meta, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
