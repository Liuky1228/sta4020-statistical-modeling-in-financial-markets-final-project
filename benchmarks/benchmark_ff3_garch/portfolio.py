"""Covariance, constrained optimizer, execution ledger and performance."""
from __future__ import annotations

import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import DATA, OUT

FEE = 0.001
RISK_AVERSION = 2.0
TURNOVER_PENALTY = 0.0005
MAX_POSITION = 0.03
INDUSTRY_EXTRA = 0.10
ES_MULTIPLIER = 2.0615  # normal 95% ES / sigma
MAX_CANDIDATES = 150
TOP_PER_INDUSTRY = 5


def load_market():
    meta = json.loads((DATA / "processed_v1" / "metadata.json").read_text("utf-8"))
    calendar = pd.DatetimeIndex(meta["calendar"])
    symbols = np.asarray(meta["symbols"])
    matrices = {}
    for name in [
        "adjusted_close",
        "valuation_adjusted_close",
        "can_buy",
        "can_sell",
        "inference_eligible",
        "membership",
        "industry_id",
    ]:
        matrices[name] = np.load(DATA / "processed_v1" / "matrices" / f"{name}.npy", mmap_mode="r")
    return calendar, symbols, matrices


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
    return daily.pivot(index="date", columns="symbol", values="one_day_log_return").sort_index()


def load_factor_yhat(filename: str = "yhat_ff3_fixed.parquet") -> tuple[list[pd.Timestamp], dict[pd.Timestamp, pd.Series]]:
    y = pd.read_parquet(OUT / filename, columns=["date", "formation_date", "symbol", "yhat_winsor"])
    y["formation_date"] = pd.to_datetime(y["formation_date"])
    groups = {
        date: group.set_index("symbol")["yhat_winsor"].astype(float)
        for date, group in y.groupby("formation_date", sort=True)
    }
    return sorted(groups), groups


def load_garch_h() -> dict[pd.Timestamp, pd.Series]:
    h = pd.read_parquet(OUT / "garch_h_next.parquet", columns=["date", "symbol", "h_next"])
    h["date"] = pd.to_datetime(h["date"])
    return {
        date: group.set_index("symbol")["h_next"].astype(float)
        for date, group in h.groupby("date", sort=True)
    }


def load_rf() -> pd.Series:
    rf = pd.read_parquet(
        DATA / "csi800_completion" / "model_inputs" / "risk_free_proxy_daily.parquet",
        columns=["trade_date", "rf_proxy_return"],
    )
    rf["trade_date"] = pd.to_datetime(rf["trade_date"])
    return rf.set_index("trade_date")["rf_proxy_return"].astype(float).sort_index()


def latest_yhat(
    yhat_dates: list[pd.Timestamp],
    yhat_groups: dict[pd.Timestamp, pd.Series],
    decision_date: pd.Timestamp,
) -> pd.Series | None:
    pos = bisect_right(yhat_dates, decision_date) - 1
    if pos < 0:
        return None
    return yhat_groups[yhat_dates[pos]]


def estimate_constant_correlation(returns: pd.DataFrame) -> float:
    if returns.shape[1] < 3:
        return 0.25
    corr = returns.corr(min_periods=60)
    values = corr.to_numpy(float)
    upper = values[np.triu_indices_from(values, k=1)]
    upper = upper[np.isfinite(upper)]
    if len(upper) < 10:
        return 0.25
    return float(np.clip(np.nanmean(upper), 0.0, 0.95))


def covariance_21(
    symbols: list[str],
    h_next: pd.Series,
    returns: pd.DataFrame,
    decision_date: pd.Timestamp,
) -> tuple[np.ndarray, float]:
    hist = returns.loc[:decision_date].tail(252)
    hist = hist.reindex(columns=symbols)
    rho = estimate_constant_correlation(hist)
    h = h_next.reindex(symbols).astype(float)
    median_h = float(np.nanmedian(h.to_numpy(float)))
    h = h.fillna(median_h).clip(lower=1e-10)
    sigma = np.sqrt(h.to_numpy(float))
    cov_daily = (1.0 - rho) * np.diag(sigma**2) + rho * np.outer(sigma, sigma)
    return 21.0 * cov_daily, rho


def _project_weights(w: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Project onto sum=1, lower<=w<=upper by water filling."""
    w = np.clip(np.asarray(w, float), lower, upper)
    for _ in range(20):
        gap = 1.0 - w.sum()
        if abs(gap) < 1e-10:
            break
        if gap > 0:
            room = upper - w
            room[room < 0] = 0
            if room.sum() <= 1e-14:
                break
            w += gap * room / room.sum()
        else:
            room = w - lower
            room[room < 0] = 0
            if room.sum() <= 1e-14:
                break
            w -= (-gap) * room / room.sum()
        w = np.clip(w, lower, upper)
    return w


def optimize_weights(
    mu: pd.Series,
    cov: np.ndarray,
    symbols: list[str],
    current_weights: pd.Series,
    eligible: set[str],
    can_buy_exec: set[str],
    can_sell_exec: set[str],
    industry: pd.Series,
    ew_industry: pd.Series,
    es_limit: float,
) -> tuple[pd.Series, dict]:
    n = len(symbols)
    if n == 0:
        return pd.Series(dtype=float), {"status": "empty"}
    mu_v = mu.reindex(symbols).fillna(0.0).to_numpy(float)
    mu_v = mu_v - mu_v.mean()
    w_prev = current_weights.reindex(symbols).fillna(0.0).to_numpy(float)
    w_prev = np.maximum(w_prev, 0.0)

    lower = np.zeros(n)
    upper = np.full(n, MAX_POSITION)
    frozen = np.zeros(n, dtype=bool)
    for j, s in enumerate(symbols):
        held = w_prev[j] > 1e-10
        if held and s not in can_sell_exec:
            frozen[j] = True
            lower[j] = upper[j] = w_prev[j]
        elif held and s not in eligible:
            upper[j] = max(w_prev[j], 1e-8)
        elif s not in eligible:
            upper[j] = 0.0
    # Only an infeasible frozen block prevents rebalancing. A normal invested
    # book (w_prev.sum() ~= 1) must still be optimized.
    if frozen.any() and w_prev[frozen].sum() >= 1.0 - 1e-10:
        w0 = w_prev / w_prev.sum()
        return pd.Series(w0, index=symbols), {"status": "frozen_only", "rho_note": "no_rebalance"}
    w0 = _project_weights(w_prev, lower, upper)

    industries = industry.reindex(symbols).fillna("UNKNOWN").astype(str)
    ind_names = sorted(industries.unique())
    G = np.zeros((len(ind_names), n))
    for k, name in enumerate(ind_names):
        G[k, industries.to_numpy() == name] = 1.0
    cap = []
    for name in ind_names:
        base = float(ew_industry.get(name, 0.0)) + INDUSTRY_EXTRA
        frozen_exp = float(w_prev[(industries == name).to_numpy()].sum())
        cap.append(max(base, frozen_exp))
    cap = np.asarray(cap, float)
    es_var_limit = max(es_limit, 0.0) ** 2

    def objective(w):
        return (
            -float(mu_v @ w)
            + 0.5 * RISK_AVERSION * float(w @ cov @ w)
            + TURNOVER_PENALTY * float(np.abs(w - w_prev).sum())
        )

    constraints = [
        {"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
        {"type": "ineq", "fun": lambda w: float(es_var_limit - w @ cov @ w)},
        {"type": "ineq", "fun": lambda w: cap - G @ w},
    ]
    bounds = list(zip(lower, upper))
    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 300, "ftol": 1e-8, "disp": False},
    )
    if result.success and np.isfinite(result.x).all():
        w = _project_weights(result.x, lower, upper)
        status = "ok"
    else:
        # Fallback: equal-weight the eligible, non-frozen names under the caps.
        raw = np.zeros(n)
        free = (~frozen) & (upper > 0)
        if free.any():
            raw[free] = 1.0
        w = _project_weights(raw, lower, upper)
        status = "fallback"
    return pd.Series(w, index=symbols), {
        "status": status,
        "success": bool(result.success),
        "message": str(result.message),
        "objective": float(objective(w)),
    }


def execute_target(
    units: np.ndarray,
    cash: float,
    target: pd.Series,
    symbols: np.ndarray,
    price_exec: np.ndarray,
    price_mark: np.ndarray,
    can_buy: np.ndarray,
    can_sell: np.ndarray,
) -> tuple[np.ndarray, float, dict]:
    units = units.copy()
    mark = np.where(np.isfinite(price_mark) & (price_mark > 0), price_mark, np.nan)
    nav_before = float(cash + np.nansum(np.where(units > 0, units * mark, 0.0)))
    current = np.where(units > 0, units * np.where(np.isfinite(price_exec), price_exec, 0.0), 0.0)
    target_dollars = target.reindex(symbols).fillna(0.0).to_numpy(float) * nav_before

    sell_notional = 0.0
    buy_notional = 0.0
    for j in range(len(symbols)):
        p = price_exec[j]
        if not np.isfinite(p) or p <= 0:
            continue
        if target_dollars[j] < current[j] and can_sell[j] and units[j] > 0:
            sell = min(current[j] - target_dollars[j], current[j])
            sell_units = sell / p
            units[j] -= sell_units
            cash += sell * (1.0 - FEE)
            sell_notional += sell

    desired = np.zeros(len(symbols))
    for j in range(len(symbols)):
        p = price_exec[j]
        if not np.isfinite(p) or p <= 0 or not can_buy[j]:
            continue
        desired[j] = max(target_dollars[j] - units[j] * p, 0.0)
    total_desired = desired.sum()
    if total_desired > 0:
        budget = max(cash, 0.0) / (1.0 + FEE)
        scale = min(1.0, budget / total_desired)
        for j in np.flatnonzero(desired > 0):
            p = price_exec[j]
            buy = desired[j] * scale
            units[j] += buy / p
            cash -= buy * (1.0 + FEE)
            buy_notional += buy

    nav_after = float(cash + np.nansum(np.where(units > 0, units * mark, 0.0)))
    return units, max(cash, 0.0), {
        "nav_before": nav_before,
        "nav_after": nav_after,
        "sell_notional": float(sell_notional),
        "buy_notional": float(buy_notional),
        "fees": float((sell_notional + buy_notional) * FEE),
    }


def performance(nav: pd.Series) -> dict:
    nav = nav.dropna().sort_index()
    ret = nav.pct_change().dropna()
    if len(ret) < 2:
        return {}
    ann_return = float((nav.iloc[-1] / nav.iloc[0]) ** (252.0 / len(ret)) - 1.0)
    ann_vol = float(ret.std(ddof=1) * np.sqrt(252.0))
    sharpe = float(ret.mean() / ret.std(ddof=1) * np.sqrt(252.0)) if ret.std(ddof=1) > 0 else np.nan
    wealth = nav / nav.iloc[0]
    drawdown = wealth / wealth.cummax() - 1.0
    return {
        "start": str(nav.index.min().date()),
        "end": str(nav.index.max().date()),
        "days": int(len(ret)),
        "annualized_return": ann_return,
        "annualized_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": float(drawdown.min()),
        "total_return": float(nav.iloc[-1] / nav.iloc[0] - 1.0),
    }
