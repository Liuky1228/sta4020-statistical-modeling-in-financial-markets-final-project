"""Phase 3/4: constrained FF3 benchmark and 1/N ledger."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark_ff3_garch.config import DATA, OUT
from benchmark_ff3_garch.data import save_json
from benchmark_ff3_garch.portfolio import (
    MAX_CANDIDATES,
    TOP_PER_INDUSTRY,
    covariance_21,
    execute_target,
    latest_yhat,
    load_daily_returns,
    load_factor_yhat,
    load_garch_h,
    load_market,
    load_rf,
    optimize_weights,
    performance,
)


def candidate_set(
    yhat: pd.Series,
    eligible: set[str],
    held: set[str],
    industry: pd.Series,
) -> list[str]:
    base = yhat[yhat.index.isin(eligible)].dropna().sort_values(ascending=False)
    names = list(base.head(MAX_CANDIDATES).index)
    names += list(held)
    ind = industry.reindex(base.index).fillna("UNKNOWN").astype(str)
    for _, group in base.groupby(ind, sort=False):
        names += list(group.head(TOP_PER_INDUSTRY).index)
    # Keep order, drop duplicates.
    return list(dict.fromkeys(names))


def run_ledger(
    mode: str = "ff3",
    limit: int | None = None,
    yhat_file: str = "yhat_ff3_fixed.parquet",
    tag: str | None = None,
) -> dict:
    tag = tag or ("ff3" if mode == "ff3" else "1n")
    calendar, symbols, matrices = load_market()
    returns = load_daily_returns()
    yhat_dates, yhat_groups = load_factor_yhat(yhat_file)
    h_map = load_garch_h()
    rf = load_rf()

    schedule = pd.read_parquet(DATA / "processed_v1" / "execution" / "rebalance_schedule.parquet")
    schedule["decision_date"] = pd.to_datetime(schedule["decision_date"])
    schedule["execution_date"] = pd.to_datetime(schedule["execution_date"])
    if limit:
        schedule = schedule.head(limit)

    n_assets = len(symbols)
    units = np.zeros(n_assets)
    cash = 1.0
    nav_rows = []
    weight_rows = []
    trade_rows = []
    diag_rows = []

    # Initial cash date before the first execution.
    if len(schedule):
        first_decision = pd.Timestamp(schedule.iloc[0]["decision_date"])
        nav_rows.append({"date": first_decision, "nav": cash, "cash": cash, "mode": tag})

    for i, row in schedule.iterrows():
        decision_date = pd.Timestamp(row["decision_date"])
        execution_date = pd.Timestamp(row["execution_date"])
        t = int(row["decision_index"])
        te = int(calendar.searchsorted(execution_date))
        if te >= len(calendar):
            continue

        mark = np.asarray(matrices["valuation_adjusted_close"][te], float)
        mark = np.where(np.isfinite(mark) & (mark > 0), mark, np.nan)
        nav_before = float(cash + np.nansum(np.where(units > 0, units * mark, 0.0)))
        if nav_before <= 0:
            continue
        current_w = pd.Series(np.where(units > 0, units * np.nan_to_num(mark, nan=0.0), 0.0) / nav_before, index=symbols)

        eligible = set(np.asarray(symbols)[np.asarray(matrices["inference_eligible"][t], bool)])
        h_next = h_map.get(decision_date)
        if h_next is None:
            h_next = h_map.get(pd.Timestamp(calendar[t]))
        if h_next is None:
            h_next = pd.Series(dtype=float)

        if mode == "1n":
            # Correct 1/N: every current CSI 800 member gets exactly 1/800.
            # Do not filter on GARCH availability or inference eligibility.
            members = set(np.asarray(symbols)[np.asarray(matrices["membership"][t], bool)])
            names = sorted(members)
            target = pd.Series(1.0 / len(names), index=names) if names else pd.Series(dtype=float)
            diag = {"status": "equal_weight_800", "n": len(names), "rho": np.nan, "es_limit": np.nan}
        else:
            yhat = latest_yhat(yhat_dates, yhat_groups, decision_date)
            if yhat is None:
                continue
            names = candidate_set(
                yhat,
                eligible,
                set(current_w[current_w > 1e-10].index),
                pd.Series(np.asarray(matrices["industry_id"][t]), index=symbols),
            )
            names = [s for s in names if s in set(h_next.index)]
            if len(names) < 5:
                names = sorted(eligible & set(h_next.index) & set(yhat.index))
            if len(names) < 2:
                continue
            mu = yhat.reindex(names)
            cov, rho = covariance_21(names, h_next, returns, decision_date)
            industry = pd.Series(np.asarray(matrices["industry_id"][t]), index=symbols).astype(str)

            # Reference equal-weight basket: same eligible pool, ordinary GARCH.
            ew_names = sorted(eligible & set(h_next.index))
            if len(ew_names) < 5:
                continue
            ew_w = pd.Series(1.0 / len(ew_names), index=ew_names)
            cov_ew, _ = covariance_21(ew_names, h_next, returns, decision_date)
            sigma_ew = float(np.sqrt(ew_w.to_numpy() @ cov_ew @ ew_w.to_numpy()))
            es_limit = 1.25 * sigma_ew  # normal ES95 / sigma = 2.0615 cancels
            ew_industry = industry.reindex(ew_names).value_counts(normalize=True)

            can_buy_exec = set(np.asarray(symbols)[np.asarray(matrices["can_buy"][te], bool)])
            can_sell_exec = set(np.asarray(symbols)[np.asarray(matrices["can_sell"][te], bool)])
            target, diag = optimize_weights(
                mu,
                cov,
                names,
                current_w,
                eligible,
                can_buy_exec,
                can_sell_exec,
                industry,
                ew_industry,
                es_limit,
            )
            diag.update({"n": len(names), "rho": rho, "es_limit": es_limit, "sigma_ew": sigma_ew})

        target = target.reindex(symbols).fillna(0.0)
        price_exec = np.asarray(matrices["adjusted_close"][te], float)
        can_buy = np.asarray(matrices["can_buy"][te], bool)
        can_sell = np.asarray(matrices["can_sell"][te], bool)
        units, cash, trade = execute_target(units, cash, target, symbols, price_exec, mark, can_buy, can_sell)
        nav_after = trade["nav_after"]
        if nav_after <= 0:
            raise RuntimeError("Non-positive NAV")
        weights_after = pd.Series(units * np.nan_to_num(mark, nan=0.0) / nav_after, index=symbols)
        nav_rows.append({"date": execution_date, "nav": nav_after, "cash": cash / nav_after, "mode": tag})
        for s in weights_after[weights_after > 1e-8].index:
            weight_rows.append(
                {"date": execution_date, "symbol": s, "weight": float(weights_after[s]), "mode": tag}
            )
        trade_rows.append(
            {
                "decision_date": decision_date,
                "execution_date": execution_date,
                "nav_before": trade["nav_before"],
                "nav_after": nav_after,
                "cash_weight": cash / nav_after,
                "buy_notional": trade["buy_notional"],
                "sell_notional": trade["sell_notional"],
                "turnover": (trade["buy_notional"] + trade["sell_notional"]) / trade["nav_before"],
                "fees": trade["fees"],
                "n_holdings": int((weights_after > 1e-8).sum()),
                "mode": tag,
            }
        )
        diag_rows.append({"decision_date": decision_date, "mode": tag, **diag})

        # Daily marks until the next execution date.
        next_te = len(calendar)
        if i + 1 < len(schedule):
            next_te = int(calendar.searchsorted(pd.Timestamp(schedule.iloc[i + 1]["execution_date"])))
        for k in range(te + 1, next_te):
            day = pd.Timestamp(calendar[k])
            daily_rf = float(rf.get(day, 0.0))
            if np.isfinite(daily_rf):
                cash *= 1.0 + daily_rf
            day_mark = np.asarray(matrices["valuation_adjusted_close"][k], float)
            day_mark = np.where(np.isfinite(day_mark) & (day_mark > 0), day_mark, np.nan)
            nav = float(cash + np.nansum(np.where(units > 0, units * day_mark, 0.0)))
            nav_rows.append({"date": day, "nav": nav, "cash": cash / nav if nav > 0 else np.nan, "mode": tag})

    nav = pd.DataFrame(nav_rows)
    nav["date"] = pd.to_datetime(nav["date"])
    nav = nav.sort_values("date").drop_duplicates("date", keep="last").set_index("date")["nav"]
    nav.to_frame("nav").to_parquet(OUT / f"nav_{tag}.parquet")

    weights = pd.DataFrame(weight_rows)
    trades = pd.DataFrame(trade_rows)
    diag = pd.DataFrame(diag_rows)
    if not weights.empty:
        weights.to_parquet(OUT / f"weights_{tag}.parquet", index=False)
    if not trades.empty:
        trades.to_parquet(OUT / f"trades_{tag}.parquet", index=False)
    if not diag.empty:
        diag.to_parquet(OUT / f"optimizer_diagnostics_{tag}.parquet", index=False)

    perf = performance(nav)
    perf["mode"] = tag
    return {"performance": perf, "nav": nav, "trades": trades, "weights": weights, "diag": diag}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["ff3", "1n", "both"], default="both")
    parser.add_argument("--limit", type=int, default=None, help="optional number of rebalance dates for a pilot")
    parser.add_argument("--yhat", default="yhat_ff3_fixed.parquet", help="Yhat parquet file under outputs/")
    parser.add_argument("--tag", default=None, help="output tag; defaults to ff3 or 1n")
    args = parser.parse_args()

    results = {}
    modes = ["ff3", "1n"] if args.mode == "both" else [args.mode]
    for mode in modes:
        tag = args.tag if mode == "ff3" and args.tag else ("ff3" if mode == "ff3" else "1n")
        print(f"Running {mode} -> {tag}...")
        result = run_ledger(mode, limit=args.limit, yhat_file=args.yhat, tag=tag)
        results[tag] = result["performance"]
        print(json.dumps(result["performance"], indent=2, default=str))

    perf = pd.DataFrame(results).T.reset_index().rename(columns={"index": "mode"})
    perf = perf.loc[:, ~perf.columns.duplicated()]
    suffix = args.tag or ("ff3" if args.mode == "ff3" else "all")
    perf.to_csv(OUT / f"performance_{suffix}.csv", index=False)
    save_json(OUT / f"performance_{suffix}.json", results)


if __name__ == "__main__":
    main()
