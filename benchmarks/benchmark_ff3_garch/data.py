"""Data loading and monthly panel construction for the FF3 benchmark."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    FACTOR_FILE,
    MEMBERSHIP_FILE,
    PANEL_DIR,
    PANEL_END_YEAR,
    PANEL_START_YEAR,
    OUT,
)


def load_factors() -> pd.DataFrame:
    factors = pd.read_csv(FACTOR_FILE, parse_dates=["date", "formation_date"])
    factors = factors.sort_values("date").reset_index(drop=True)
    required = ["date", "formation_date", "MKT", "RF", "SMB3", "HML"]
    missing = [c for c in required if c not in factors.columns]
    if missing:
        raise ValueError(f"Missing factor columns: {missing}")
    if factors[required].isna().any().any():
        raise ValueError("Factor file contains missing values in required columns")
    if not factors["formation_date"].lt(factors["date"]).all():
        raise ValueError("formation_date must be strictly before date")
    return factors


def load_daily_panel() -> pd.DataFrame:
    """Load only the columns needed for monthly adjusted-close returns."""
    paths = sorted(PANEL_DIR.glob("daily_panel_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No daily panels under {PANEL_DIR}")
    chunks = []
    for path in paths:
        try:
            year = int(path.stem.split("_")[-1])
        except ValueError:
            continue
        if year < PANEL_START_YEAR or year > PANEL_END_YEAR:
            continue
        frame = pd.read_parquet(
            path,
            columns=["symbol", "trade_date", "adjusted_close"],
        )
        chunks.append(frame)
    if not chunks:
        raise FileNotFoundError("No daily panel files in the configured year range")
    daily = pd.concat(chunks, ignore_index=True)
    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    daily = daily.dropna(subset=["adjusted_close"])
    daily = daily[daily["adjusted_close"] > 0].copy()
    return daily


def monthly_close_matrix(daily: pd.DataFrame, factor_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Last genuine adjusted close per stock-month, aligned to factor dates."""
    d = daily[["symbol", "trade_date", "adjusted_close"]].copy()
    d["month"] = d["trade_date"].dt.to_period("M")
    d = d.sort_values(["symbol", "trade_date"])
    d = d.groupby(["symbol", "month"], as_index=False, sort=False).tail(1)
    wide = d.pivot(index="month", columns="symbol", values="adjusted_close").sort_index()

    month_index = pd.PeriodIndex(pd.to_datetime(factor_dates), freq="M")
    wide = wide.reindex(month_index)
    wide.index = pd.DatetimeIndex(factor_dates)
    wide.index.name = "date"
    return wide


def monthly_returns_from_closes(closes: pd.DataFrame) -> pd.DataFrame:
    """Consecutive-month simple returns; do not bridge missing months."""
    present = closes.notna()
    returns = closes / closes.shift(1) - 1.0
    returns = returns.where(present & present.shift(1).fillna(False))
    return returns


def long_monthly_returns(closes: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    out = (
        returns.stack()
        .rename("ret")
        .reset_index()
        .rename(columns={"level_0": "date", "level_1": "symbol"})
    )
    close_long = (
        closes.stack()
        .rename("adjusted_close")
        .reset_index()
        .rename(columns={"level_0": "date", "level_1": "symbol"})
    )
    out = out.merge(close_long, on=["date", "symbol"], how="left")
    return out


def load_membership_by_date() -> dict[pd.Timestamp, set[str]]:
    m = pd.read_parquet(MEMBERSHIP_FILE, columns=["trade_date", "symbol"])
    m["trade_date"] = pd.to_datetime(m["trade_date"])
    return {date: set(group["symbol"]) for date, group in m.groupby("trade_date", sort=False)}


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), "utf-8")
