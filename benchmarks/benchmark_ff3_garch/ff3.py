"""Fixed-sample Fama-French three-factor estimation and prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MIN_TRAIN_MONTHS, TEST_END, TEST_START, TRAIN_END, TRAIN_START, USE_ALPHA

FACTOR_COLUMNS = ["MKT", "SMB3", "HML"]


def train_dates(factors: pd.DataFrame) -> pd.DatetimeIndex:
    mask = factors["date"].between(pd.Timestamp(TRAIN_START), pd.Timestamp(TRAIN_END))
    dates = pd.DatetimeIndex(factors.loc[mask, "date"])
    if len(dates) < MIN_TRAIN_MONTHS:
        raise ValueError("Not enough training months")
    return dates


def test_dates(factors: pd.DataFrame) -> pd.DatetimeIndex:
    mask = factors["date"].between(pd.Timestamp(TEST_START), pd.Timestamp(TEST_END))
    return pd.DatetimeIndex(factors.loc[mask, "date"])


def estimate_betas(
    monthly_returns: pd.DataFrame,
    factors: pd.DataFrame,
    min_months: int = MIN_TRAIN_MONTHS,
) -> pd.DataFrame:
    """OLS of excess stock returns on MKT, SMB3, HML over the fixed training window."""
    dates = train_dates(factors)
    f = factors.set_index("date").loc[dates, FACTOR_COLUMNS + ["RF"]]
    y_all = monthly_returns.reindex(dates)
    records: list[dict] = []

    for symbol in y_all.columns:
        y = y_all[symbol] - f["RF"]
        valid = y.notna() & f[FACTOR_COLUMNS].notna().all(axis=1)
        n = int(valid.sum())
        if n < min_months:
            continue
        x = f.loc[valid, FACTOR_COLUMNS].to_numpy(float)
        yv = y.loc[valid].to_numpy(float)
        design = np.column_stack([np.ones(n), x])
        coef, *_ = np.linalg.lstsq(design, yv, rcond=None)
        resid = yv - design @ coef
        ss_res = float(resid @ resid)
        centered = yv - yv.mean()
        ss_tot = float(centered @ centered)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        records.append(
            {
                "symbol": symbol,
                "alpha": float(coef[0]),
                "beta_mkt": float(coef[1]),
                "beta_smb": float(coef[2]),
                "beta_hml": float(coef[3]),
                "resid_std": float(np.sqrt(ss_res / max(n - 4, 1))),
                "r2": float(r2),
                "n_months": n,
                "train_start": dates.min(),
                "train_end": dates.max(),
            }
        )
    out = pd.DataFrame.from_records(records).set_index("symbol").sort_index()
    if out.empty:
        raise ValueError("No stocks have enough training observations")
    return out


def factor_premia(factors: pd.DataFrame) -> pd.Series:
    dates = train_dates(factors)
    return factors.set_index("date").loc[dates, FACTOR_COLUMNS].mean()


def build_yhat(
    betas: pd.DataFrame,
    factors: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    membership: dict[pd.Timestamp, set[str]],
    use_alpha: bool = USE_ALPHA,
) -> pd.DataFrame:
    """Predict each test month using fixed 2010-2019 coefficients and premia."""
    premia = factor_premia(factors)
    f = factors.set_index("date")
    dates = test_dates(factors)
    rows: list[pd.DataFrame] = []

    for date in dates:
        formation_date = pd.Timestamp(f.at[date, "formation_date"])
        universe = membership.get(formation_date, set())
        if not universe:
            continue
        stocks = betas.index.intersection(pd.Index(sorted(universe)))
        if len(stocks) == 0:
            continue
        b = betas.loc[stocks]
        rf_prev = float(f["RF"].shift(1).loc[date]) if date != f.index.min() else np.nan
        alpha = b["alpha"].to_numpy(float) if use_alpha else np.zeros(len(b))
        yhat = (
            rf_prev
            + alpha
            + b["beta_mkt"].to_numpy(float) * premia["MKT"]
            + b["beta_smb"].to_numpy(float) * premia["SMB3"]
            + b["beta_hml"].to_numpy(float) * premia["HML"]
        )
        realized = monthly_returns.reindex([date]).iloc[0].reindex(stocks).to_numpy(float)
        rows.append(
            pd.DataFrame(
                {
                    "date": date,
                    "formation_date": formation_date,
                    "symbol": stocks.to_numpy(),
                    "yhat": yhat,
                    "alpha": alpha,
                    "beta_mkt": b["beta_mkt"].to_numpy(float),
                    "beta_smb": b["beta_smb"].to_numpy(float),
                    "beta_hml": b["beta_hml"].to_numpy(float),
                    "ret_realized": realized,
                }
            )
        )

    out = pd.concat(rows, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out["formation_date"] = pd.to_datetime(out["formation_date"])

    # Cross-sectional winsorization and z-score; keep raw values for audit.
    grouped = out.groupby("date", sort=False)["yhat"]
    q01 = grouped.transform(lambda s: s.quantile(0.01))
    q99 = grouped.transform(lambda s: s.quantile(0.99))
    out["yhat_winsor"] = out["yhat"].clip(lower=q01, upper=q99)
    mean = out.groupby("date", sort=False)["yhat_winsor"].transform("mean")
    std = out.groupby("date", sort=False)["yhat_winsor"].transform("std")
    out["yhat_z"] = (out["yhat_winsor"] - mean) / std.replace(0, np.nan)
    return out


def validate_yhat(yhat: pd.DataFrame) -> dict:
    valid = yhat.dropna(subset=["yhat", "ret_realized"]).copy()
    per_date = []
    for date, group in valid.groupby("date", sort=True):
        if len(group) < 20:
            continue
        ic = group["yhat"].corr(group["ret_realized"])
        rank_ic = group["yhat"].rank().corr(group["ret_realized"].rank())
        mse = float(((group["yhat"] - group["ret_realized"]) ** 2).mean())
        mae = float((group["yhat"] - group["ret_realized"]).abs().mean())
        per_date.append(
            {
                "date": date,
                "n": len(group),
                "ic": float(ic) if pd.notna(ic) else np.nan,
                "rank_ic": float(rank_ic) if pd.notna(rank_ic) else np.nan,
                "mse": mse,
                "mae": mae,
            }
        )
    detail = pd.DataFrame(per_date)
    summary = {
        "months": int(len(detail)),
        "mean_ic": float(detail["ic"].mean()) if len(detail) else None,
        "mean_rank_ic": float(detail["rank_ic"].mean()) if len(detail) else None,
        "mean_mse": float(detail["mse"].mean()) if len(detail) else None,
        "mean_mae": float(detail["mae"].mean()) if len(detail) else None,
        "median_names_per_month": float(detail["n"].median()) if len(detail) else None,
        "first_date": str(detail["date"].min().date()) if len(detail) else None,
        "last_date": str(detail["date"].max().date()) if len(detail) else None,
    }
    return {"summary": summary, "monthly": detail.to_dict("records")}
