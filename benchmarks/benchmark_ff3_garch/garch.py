"""Fast variance-targeted GARCH(1,1) grid fit for the benchmark.

This is intentionally simpler than a full MLE implementation: variance
targeting plus a grid over persistence and the alpha share. It is deterministic,
fast enough for the full CSI 800 panel, and keeps the GARCH(1,1) recursion
explicit. Missing one-day returns are excluded from the likelihood and use the
previous conditional variance as the next shock in the forecast path.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

PERSISTENCE_GRID = np.round(np.arange(0.80, 0.996, 0.01), 3)
ALPHA_SHARE_GRID = np.array([0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35])


def _filter_variance(y: np.ndarray, omega: float, alpha: float, beta: float, initial: float) -> np.ndarray:
    """h_t = omega + alpha*y_{t-1}^2 + beta*h_{t-1}; missing shock = 0."""
    n = len(y)
    if n == 0:
        return np.empty(0)
    y2 = np.where(np.isfinite(y), y * y, 0.0)
    x = np.empty(n, dtype=float)
    x[0] = initial
    if n > 1:
        x[1:] = omega + alpha * y2[:-1]
    h = lfilter([1.0], [1.0, -beta], x)
    return np.maximum(h, 1e-12)


def fit_garch_grid(y: np.ndarray) -> dict:
    """Fit a variance-targeted GARCH(1,1) by grid search."""
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(y)
    if valid.sum() < 100:
        raise ValueError("Not enough finite observations")
    var = float(np.nanvar(y[valid], ddof=1))
    if not np.isfinite(var) or var <= 0:
        raise ValueError("Invalid unconditional variance")

    best = None
    for persistence in PERSISTENCE_GRID:
        omega = var * (1.0 - persistence)
        for share in ALPHA_SHARE_GRID:
            alpha = persistence * share
            beta = persistence - alpha
            h = _filter_variance(y, omega, alpha, beta, var)
            if not np.isfinite(h).all():
                continue
            ll = 0.5 * np.sum(np.log(h[valid]) + (y[valid] ** 2) / h[valid])
            if best is None or ll < best[0]:
                best = (ll, omega, alpha, beta, persistence, share)
    if best is None:
        raise ValueError("GARCH grid failed")
    ll, omega, alpha, beta, persistence, share = best
    return {
        "omega": float(omega),
        "alpha": float(alpha),
        "beta": float(beta),
        "persistence": float(alpha + beta),
        "alpha_share": float(share),
        "loglik": float(ll),
        "unconditional_var": var,
        "n_obs": int(valid.sum()),
    }


def forecast_variance_path(y: np.ndarray, params: dict) -> np.ndarray:
    """Filter variance through the full path, treating missing shocks as h_{t-1}."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    h = np.empty(n, dtype=float)
    if n == 0:
        return h
    h[0] = params["unconditional_var"]
    omega = params["omega"]
    alpha = params["alpha"]
    beta = params["beta"]
    for i in range(1, n):
        shock = y[i - 1] ** 2 if np.isfinite(y[i - 1]) else h[i - 1]
        h[i] = max(omega + alpha * shock + beta * h[i - 1], 1e-12)
    return h


def fit_and_forecast(
    returns: pd.DataFrame,
    symbols: list[str],
    fit_date: pd.Timestamp,
    forecast_start: pd.Timestamp,
    forecast_end: pd.Timestamp,
    lookback: int = 1260,
    min_obs: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit GARCH(1,1) at fit_date and return h at each trading date in the forecast window."""
    history = returns.loc[returns.index < fit_date].tail(lookback)
    forecast = returns.loc[(returns.index >= forecast_start) & (returns.index <= forecast_end)]
    if history.empty or forecast.empty:
        return pd.DataFrame(), pd.DataFrame()

    params_rows = []
    h_rows = []
    for symbol in symbols:
        if symbol not in returns.columns:
            continue
        y_hist = history[symbol].to_numpy(float)
        if np.isfinite(y_hist).sum() < min_obs:
            continue
        try:
            params = fit_garch_grid(y_hist)
        except ValueError:
            continue
        # Re-filter from the start of the history through the forecast end.
        full_y = returns.loc[returns.index <= forecast_end, symbol].to_numpy(float)
        h_full = forecast_variance_path(full_y, params)
        h_series = pd.Series(h_full, index=returns.loc[returns.index <= forecast_end].index)
        # h[t] is the variance for day t using information through t-1.
        # At the close of decision date t we need the variance for t+1.
        h_next = h_series.shift(-1).reindex(forecast.index)
        params_rows.append({"symbol": symbol, "fit_date": fit_date, **params})
        h_rows.append(
            pd.DataFrame(
                {
                    "date": forecast.index,
                    "symbol": symbol,
                    "h_next": h_next.to_numpy(float),
                }
            )
        )
    return pd.DataFrame(params_rows), pd.concat(h_rows, ignore_index=True) if h_rows else pd.DataFrame()
