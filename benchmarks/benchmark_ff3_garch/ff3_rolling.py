"""Rolling-window Fama-French three-factor estimation and prediction.

At each forecast month t, estimate stock betas and factor premia from the
previous `window` monthly observations only. No data from month t or later is
used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    ROLLING_MIN_MONTHS,
    ROLLING_WINDOW_MONTHS,
    TEST_END,
    TEST_START,
    USE_ALPHA,
)
from .ff3 import FACTOR_COLUMNS, test_dates, validate_yhat


def _fit_one(y: pd.Series, rf: pd.Series, x: pd.DataFrame, min_months: int):
    excess = y - rf
    valid = excess.notna() & x.notna().all(axis=1)
    n = int(valid.sum())
    if n < min_months:
        return None
    xv = x.loc[valid, FACTOR_COLUMNS].to_numpy(float)
    yv = excess.loc[valid].to_numpy(float)
    design = np.column_stack([np.ones(n), xv])
    coef, *_ = np.linalg.lstsq(design, yv, rcond=None)
    resid = yv - design @ coef
    ss_res = float(resid @ resid)
    centered = yv - yv.mean()
    ss_tot = float(centered @ centered)
    return {
        "alpha": float(coef[0]),
        "beta_mkt": float(coef[1]),
        "beta_smb": float(coef[2]),
        "beta_hml": float(coef[3]),
        "resid_std": float(np.sqrt(ss_res / max(n - 4, 1))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "n_months": n,
    }


def build_yhat_rolling(
    monthly_returns: pd.DataFrame,
    factors: pd.DataFrame,
    membership: dict[pd.Timestamp, set[str]],
    window: int = ROLLING_WINDOW_MONTHS,
    min_months: int = ROLLING_MIN_MONTHS,
    use_alpha: bool = USE_ALPHA,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    factors = factors.reset_index(drop=True)
    dates = list(factors["date"])
    pos_by_date = {date: i for i, date in enumerate(dates)}
    f = factors.set_index("date")
    rf_prev = f["RF"].shift(1)
    yhat_rows = []
    beta_rows = []

    for date in test_dates(factors):
        if date < pd.Timestamp(TEST_START) or date > pd.Timestamp(TEST_END):
            continue
        pos = pos_by_date[date]
        start = max(0, pos - window)
        window_dates = dates[start:pos]
        if len(window_dates) < min_months:
            continue
        window_factors = f.loc[window_dates, FACTOR_COLUMNS + ["RF"]]
        premia = window_factors[FACTOR_COLUMNS].mean()
        formation_date = pd.Timestamp(f.at[date, "formation_date"])
        universe = membership.get(formation_date, set())
        if not universe:
            continue

        for symbol in sorted(universe):
            if symbol not in monthly_returns.columns:
                continue
            fit = _fit_one(
                monthly_returns.loc[window_dates, symbol],
                window_factors["RF"],
                window_factors,
                min_months,
            )
            if fit is None:
                continue
            alpha = fit["alpha"] if use_alpha else 0.0
            yhat = (
                float(rf_prev.loc[date])
                + alpha
                + fit["beta_mkt"] * premia["MKT"]
                + fit["beta_smb"] * premia["SMB3"]
                + fit["beta_hml"] * premia["HML"]
            )
            realized = (
                float(monthly_returns.at[date, symbol])
                if date in monthly_returns.index and symbol in monthly_returns.columns
                else np.nan
            )
            yhat_rows.append(
                {
                    "date": date,
                    "formation_date": formation_date,
                    "symbol": symbol,
                    "yhat": yhat,
                    "alpha": alpha,
                    "beta_mkt": fit["beta_mkt"],
                    "beta_smb": fit["beta_smb"],
                    "beta_hml": fit["beta_hml"],
                    "ret_realized": realized,
                }
            )
            beta_rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "train_start": window_dates[0],
                    "train_end": window_dates[-1],
                    "window_months": len(window_dates),
                    **fit,
                }
            )

    out = pd.DataFrame(yhat_rows)
    betas = pd.DataFrame(beta_rows)
    if out.empty:
        return out, betas
    out["date"] = pd.to_datetime(out["date"])
    out["formation_date"] = pd.to_datetime(out["formation_date"])

    grouped = out.groupby("date", sort=False)["yhat"]
    q01 = grouped.transform(lambda s: s.quantile(0.01))
    q99 = grouped.transform(lambda s: s.quantile(0.99))
    out["yhat_winsor"] = out["yhat"].clip(lower=q01, upper=q99)
    mean = out.groupby("date", sort=False)["yhat_winsor"].transform("mean")
    std = out.groupby("date", sort=False)["yhat_winsor"].transform("std")
    out["yhat_z"] = (out["yhat_winsor"] - mean) / std.replace(0, np.nan)
    betas["date"] = pd.to_datetime(betas["date"])
    betas["train_start"] = pd.to_datetime(betas["train_start"])
    betas["train_end"] = pd.to_datetime(betas["train_end"])
    return out, betas
