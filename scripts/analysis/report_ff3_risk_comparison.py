"""Validate and compare matched FF3 risk workflows."""

from backtest_ff3_risk_comparison import (
    FACTOR_MODEL, MODELS, OUT, FactorRisk, backtest, core, estimate_monthly_moments, ff, load_signals, shared,
)
from report_csi800_fama_french import plot_atlas
from risk_model.evaluate import coverage_tests, fz0, joint_tail_moment_test
import numpy as np
import pandas as pd

COLORS = {"Transformer + GARCH-X": "#574284", "FF3 + GARCH-X": "#208276",
          "FF3 + Factor Covariance": "#B17D32"}
NAMES = list(COLORS)


def paths(phase):
    variants = (("garch", MODELS["garch"]), ("factor", FACTOR_MODEL))
    return dict(zip(NAMES, [shared.BASE / f"backtests/{phase}/GARCH_X_lambda2",
                            *[OUT / key / f"backtests/{phase}/{model}_lambda2" for key, model in variants]]))


def paired_intervals(left, right, period):
    n = len(left)
    rng = np.random.default_rng(40205130)
    blocks = rng.integers(0, n, (2000, (n + 62) // 63))
    indices = ((blocks[..., None] + np.arange(63)) % n).reshape(2000, -1)[:, :n]
    returns = np.column_stack((left.net_return, right.net_return))
    excess = returns - left.rf_return.to_numpy()[:, None]
    draws = excess[indices]
    sharpe = draws.mean(axis=1) / draws.std(axis=1, ddof=1) * np.sqrt(252)
    wealth = np.prod(1 + returns[indices], axis=1)
    if period != "confirmation":
        wealth = wealth**(252 / n)
    return {"period": period, "direction": "FF3 factor covariance minus FF3 GARCH-X",
            "Sharpe_difference_CI95": np.quantile(sharpe[:, 0] - sharpe[:, 1], [.025, .975]).tolist(),
            "net_return_difference_CI95": np.quantile(wealth[:, 0] - wealth[:, 1], [.025, .975]).tolist(),
            "daily_observations": n, "block_sessions": 63, "draws": 2000}


def fixed_holdings_tail():
    core.OUT = OUT / "factor"
    data = core.Inputs()
    data.mu = load_signals(data)
    moments, _ = estimate_monthly_moments(data)
    risk = FactorRisk(data, None, moments, {})
    ledger = paths("test")[NAMES[1]]
    reference = pd.read_parquet(ledger / "daily_actual_holdings_risk.parquet")
    holdings = pd.read_parquet(ledger / "holdings.parquet").groupby("date")
    nav = pd.read_parquet(ledger / "nav.parquet").set_index("date")
    rows = []
    for row in reference.itertuples(index=False):
        t = data.cal.get_loc(row.decision_date)
        weights = np.zeros(data.N)
        if row.decision_date in holdings.groups:
            stock = holdings.get_group(row.decision_date)
            weights[stock.symbol.map(data.ids).to_numpy()] = stock.weight
        result = risk.actual_daily_forecast(t, FACTOR_MODEL, weights, None, nav.loc[row.decision_date, "cash_weight"])
        result.update(actual_market_loss=row.actual_market_loss, outcome_complete=row.outcome_complete)
        rows.append(result)
    result = pd.DataFrame(rows)
    assert result.decision_date.equals(reference.decision_date)
    np.testing.assert_array_equal(result.actual_market_loss, reference.actual_market_loss)
    core.write_frame(OUT / "factor_risk_on_fixed_garch_holdings.parquet", result)
    return result


def tail_metrics(frame, calendar, name, book, period, start, end):
    use = frame.loc[frame.outcome_complete & frame.equity_weight.gt(1e-8)
                    & frame.decision_date.dt.year.between(start, end)]
    loss = use.actual_market_loss.to_numpy()
    days = calendar.get_indexer(use.decision_date)
    for level in (95, 99):
        q = level / 100
        var, es = use[f"raw_VaR{level}"].to_numpy(), use[f"raw_ES{level}"].to_numpy()
        assert np.isfinite(var).all() and np.isfinite(es).all() and (es >= var).all()
        yield {"period": period, "model": name, "holdings": book, "level": level,
               "mean_VaR": float(var.mean()), "mean_ES": float(es.mean()), "mean_FZ0": float(np.nanmean(fz0(loss, var, es, q))),
               **coverage_tests(loss > var, days, q),
               **joint_tail_moment_test(loss, var, es, days, q)}


def main():
    calendar, _ = core.metadata()
    fixed = fixed_holdings_tail()
    metrics, curve, paired, tails, checks = [], [], [], [], {}
    for period, (start, end) in ff.PERIODS.items():
        phase = "development" if period == "development" else "test"
        frames = {}
        decisions = []
        for name, folder in paths(phase).items():
            nav = pd.read_parquet(folder / "nav.parquet")
            part = nav.loc[nav.date.dt.year.between(start, end)]
            if part.index[0] == 0:
                assert part.iloc[0].nav == 1 and part.iloc[0].net_return == 0
                part = part.iloc[1:]
            frames[name] = part.set_index("date")
            metrics.append({"period": period, "model": name, **backtest.performance(part)})
            curve.append(pd.DataFrame({"period": period, "model": name, "date": part.date,
                                       "wealth": (1 + part.net_return).cumprod()}))
            actual = pd.read_parquet(folder / "daily_actual_holdings_risk.parquet")
            tails.extend(tail_metrics(actual, calendar, name, "own strategy", period, start, end))
            if name != NAMES[0]:
                log = pd.read_parquet(folder / "decisions.parquet")
                log = log.loc[log.decision_date.dt.year.between(start, end)]
                assert (log.execution_date > log.decision_date).all()
                assert (log.forecast_unexpected_ES95 <= log.common_ES95_budget + log.ES_budget_slack + 2.1e-6).all()
                decisions.append(log)
                checks[f"{period} | {name}"] = {"rebalances": log.reason.value_counts().to_dict(),
                                               "maximum_ES_slack": float(log.ES_budget_slack.max())}
        a, b = frames[NAMES[1]], frames[NAMES[2]]
        assert a.index.equals(b.index) and a.index.equals(frames[NAMES[0]].index)
        np.testing.assert_array_equal(a.rf_return, b.rf_return)
        budgets = decisions[0][["decision_date", "common_ES95_budget"]].merge(
            decisions[1][["decision_date", "common_ES95_budget"]], on="decision_date", suffixes=("_a", "_b"),
            validate="one_to_one"
        )
        assert len(budgets) > 0
        np.testing.assert_array_equal(budgets.common_ES95_budget_a, budgets.common_ES95_budget_b)
        checks[f"{period} | equal budgets on matching decision dates"] = len(budgets)
        paired.append(paired_intervals(b, a, period))
        if phase == "test":
            tails.extend(tail_metrics(fixed, calendar, NAMES[2], "FF3 GARCH-X holdings", period, start, end))
    result, wealth = pd.DataFrame(metrics), pd.concat(curve, ignore_index=True)
    result.to_csv(OUT / "portfolio_comparison.csv", index=False)
    wealth.to_csv(OUT / "wealth_by_period.csv", index=False)
    core.write_json(OUT / "paired_tests.json", paired)
    core.write_json(OUT / "VaR_ES_calibration.json", tails)
    core.write_json(OUT / "validation.json", checks)
    plot_atlas(wealth, output=OUT, colors=COLORS, title="CSI 800 FF3 strategies under two risk models",
               source_paths=[p / "nav.parquet" for phase in ("development", "test") for p in paths(phase).values()])
    print(result[["period", "model", "total_return", "annualized_return", "annualized_volatility", "Sharpe",
                  "maximum_drawdown", "annualized_gross_turnover"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
