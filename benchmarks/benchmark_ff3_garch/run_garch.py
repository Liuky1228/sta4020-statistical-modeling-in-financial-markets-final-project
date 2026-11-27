"""Phase 2: fit annual GARCH(1,1) models and save next-day variance forecasts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_ff3_garch.config import DATA, OUT
from benchmark_ff3_garch.data import save_json
from benchmark_ff3_garch.garch import fit_and_forecast


def load_daily_returns() -> pd.DataFrame:
    frames = []
    for path in sorted((DATA / "processed_v1" / "risk").glob("risk_execution_*.parquet")):
        year = int(path.stem.split("_")[-1])
        if year < 2009 or year > 2026:
            continue
        d = pd.read_parquet(path, columns=["date", "symbol", "one_day_log_return"])
        frames.append(d)
    daily = pd.concat(frames, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"])
    wide = daily.pivot(index="date", columns="symbol", values="one_day_log_return").sort_index()
    return wide


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    yhat = pd.read_parquet(OUT / "yhat_ff3_fixed.parquet", columns=["symbol"])
    symbols = sorted(yhat["symbol"].unique().tolist())
    returns = load_daily_returns()
    print(f"daily return matrix: {returns.shape}; symbols with Yhat: {len(symbols)}")

    calendar = returns.index
    all_params = []
    all_h = []
    for year in range(2020, 2027):
        fit_date = calendar[calendar.searchsorted(pd.Timestamp(f"{year}-01-01"))]
        forecast_start = calendar[calendar.searchsorted(pd.Timestamp(f"{year}-01-01"))]
        if year == 2026:
            forecast_end = calendar[-1]
        else:
            forecast_end = calendar[calendar.searchsorted(pd.Timestamp(f"{year+1}-01-01")) - 1]
        print(f"GARCH {year}: fit_date={fit_date.date()} forecast={forecast_start.date()}..{forecast_end.date()}")
        params, h = fit_and_forecast(
            returns,
            symbols,
            fit_date=fit_date,
            forecast_start=forecast_start,
            forecast_end=forecast_end,
        )
        if not params.empty:
            all_params.append(params)
            all_h.append(h)
        print(f"  fitted={len(params):,}; h rows={len(h):,}")

    if not all_params:
        raise RuntimeError("No GARCH fits")
    params = pd.concat(all_params, ignore_index=True)
    h = pd.concat(all_h, ignore_index=True)
    params.to_parquet(OUT / "garch_params.parquet", index=False)
    h.to_parquet(OUT / "garch_h_next.parquet", index=False)
    meta = {
        "rows_params": int(len(params)),
        "rows_h": int(len(h)),
        "symbols": int(params["symbol"].nunique()),
        "fit_years": [2020, 2026],
        "persistence_median": float(params["persistence"].median()),
        "alpha_median": float(params["alpha"].median()),
        "beta_median": float(params["beta"].median()),
    }
    save_json(OUT / "garch_validation.json", meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
