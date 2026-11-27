"""Compare a monthly three-factor forecast with the existing CSI 800 strategies."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "4"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from portfolio_model import backtest, core, scenarios

BASE = ROOT / "output/portfolio_v1"
OUT = ROOT / "output/three_factor_quick_check_20261111"
FACTOR_PATH = ROOT / "data/professor/raw/FF5.csv"
FACTOR_NAMES = ["MKT", "SMB", "HML"]
TEST_START = pd.Timestamp("2020-01-02")
LOOKBACK_MONTHS = 60
MIN_MONTHS = 36


class SharedRiskScenarios(scenarios.Risks):
    def __init__(self, data, temporary_folder):
        self.d = data
        self.folder = temporary_folder
        self.reused = 0
        self.generated = 0
        self.config_hash = core.sha256(core.CONFIG)

    def get(self, t):
        name = f"{self.d.cal[t].date()}.npz"
        saved_folders = (
            BASE / "risk_cache",
            ROOT / "output/linear_signal_comparison_20261110/scratch_shared_risk_cache",
        )
        for folder in saved_folders:
            path = folder / name
            if not path.is_file() or not path.with_suffix(".json").is_file():
                continue
            meta = core.read(path.with_suffix(".json"))
            assert meta["config_sha256"] == self.config_hash
            assert meta["universe_policy"] == "all_previously_quoted_codes"
            with np.load(path) as stored:
                result = {key: stored[key] for key in stored.files}
            self.reused += 1
            break
        else:
            result = super().get(t)
            (self.folder / name).unlink()
            (self.folder / name).with_suffix(".json").unlink()
            self.generated += 1
        eligible = self.d.eligible(t)[result["idx"]]
        assert int(result["history_end"]) == t
        np.testing.assert_allclose(result["reference_weight"], eligible / eligible.sum())
        return result


def monthly_panel(data):
    factors = pd.read_csv(FACTOR_PATH, parse_dates=["date"]).set_index("date")[FACTOR_NAMES]
    factors.index = factors.index.to_period("M")
    assert factors.index.is_unique and factors.index.is_monotonic_increasing
    assert np.isfinite(factors.to_numpy()).all()

    periods = data.cal.to_period("M")
    ends = np.flatnonzero(np.r_[periods[:-1] != periods[1:], True])
    # The last month in the daily panel can be incomplete.
    ends = ends[periods[ends] <= factors.index[-1]]
    close = np.asarray(data.a("adjusted_close")[ends], dtype=float)
    close[~data.a("observed")[ends] | (close <= 0)] = np.nan
    rf = pd.Series(data.rf, index=periods).add(1).groupby(level=0).prod().sub(1)
    months = periods[ends[1:]]
    excess = close[1:] / close[:-1] - 1 - rf.reindex(months).to_numpy()[:, None]
    x = factors.reindex(months).to_numpy(float)
    assert np.isfinite(x).all()
    return months, x, excess, data.cal[ends[-1]]


def fit_signals(data, months, factors, excess, last):
    common = np.isfinite(data.mu)
    result = np.full_like(data.mu, np.nan)
    audit = []
    periods = data.cal.to_period("M")
    month_first = np.flatnonzero(np.r_[True, periods[1:] != periods[:-1]])
    for start, stop in zip(month_first, np.r_[month_first[1:], data.T]):
        if not common[start:stop].any():
            continue
        month = periods[start]
        end = months.searchsorted(month)
        begin = max(0, end - LOOKBACK_MONTHS)
        assert end > 0 and months[end - 1] < month
        x = factors[begin:end]
        premia = x.mean(axis=0)
        design = np.column_stack((np.ones(len(x)), x))
        response = excess[begin:end]
        raw = np.full(data.N, np.nan)
        used = np.flatnonzero(common[start:stop].any(axis=0))
        for stock in used:
            known = np.isfinite(response[:, stock])
            if known.sum() >= MIN_MONTHS:
                coefficients, _, rank, _ = np.linalg.lstsq(design[known], response[known, stock], rcond=None)
                if rank == design.shape[1]:
                    raw[stock] = coefficients[1:] @ premia
        direct = np.isfinite(raw)
        assert direct[used].any()
        for day in range(start, stop):
            present = common[day]
            if present.any():
                center = float(np.median(raw[present & direct]))
                assert np.isfinite(center)
                result[day, present] = np.where(direct[present], raw[present], center)
        audit.append({
            "signal_month": str(month),
            "first_training_month": str(months[begin]),
            "last_training_month": str(months[end - 1]),
            "direct_stock_date_forecasts": int(common[start:stop, direct].sum()),
            "imputed_stock_date_forecasts": int(common[start:stop, ~direct].sum()),
            **{f"mean_{name}": float(value) for name, value in zip(FACTOR_NAMES, premia)},
        })
    end = data.cal.get_loc(last) + 1
    assert np.array_equal(np.isfinite(result[:end]), common[:end])
    return result, audit


def compare_predictions(data, ff3, deep):
    close = data.a("adjusted_close")
    observed = data.a("observed")
    rows = []
    first = data.cal.searchsorted(TEST_START)
    for t in range(first, data.T - 22):
        valid = np.isfinite(ff3[t]) & observed[t + 1] & observed[t + 22]
        if valid.sum() < 30:
            continue
        y = close[t + 22, valid].astype(float) / close[t + 1, valid] - 1
        row = {"date": data.cal[t], "stocks": int(valid.sum())}
        for model, values in (("FF3", ff3), ("Transformer", deep)):
            x = values[t, valid]
            row[f"{model}_IC"] = np.corrcoef(x, y)[0, 1]
            row[f"{model}_RankIC"] = pd.Series(x).rank().corr(pd.Series(y).rank())
        rows.append(row)
    result = pd.DataFrame(rows)
    assert not result.isna().any().any()
    core.write_frame(OUT / "daily_forecast_diagnostics.parquet", result)
    return {"dates": len(result), **result.drop(columns=["date", "stocks"]).mean().to_dict()}


def compare_portfolios(end):
    locations = {
        "FF3": OUT / "backtests/test/GARCH_X_lambda2/nav.parquet",
        "Transformer": BASE / "backtests/test/GARCH_X_lambda2/nav.parquet",
        "Equal weight": BASE / "backtests/test/Equal_weight_lambda2/nav.parquet",
        "History ridge (MSE)": ROOT / (
            "output/linear_signal_comparison_20261110/portfolios/LinearHistory/"
            "backtests/test/GARCH_X_lambda2/nav.parquet"
        ),
    }
    rows = []
    dates = None
    for name, path in locations.items():
        nav = pd.read_parquet(path)
        nav = nav.loc[nav.date.between(TEST_START, end)].reset_index(drop=True)
        if dates is None:
            dates = nav.date
        assert nav.date.equals(dates) and nav.iloc[0].nav == 1
        rows.append({"model": name, **backtest.performance(nav.iloc[1:])})
    return rows


def main():
    assert not (OUT / "backtests/test/GARCH_X_lambda2/complete.json").exists(), "Run already completed"
    core.OUT = backtest.OUT = OUT
    data = core.Inputs()
    months, factors, excess, last = monthly_panel(data)
    length = data.cal.get_loc(last) + 1
    data.cal, data.T = data.cal[:length], length
    deep = data.mu[:length]
    ff3, audit = fit_signals(data, months, factors, excess, last)
    data.mu = ff3
    diagnostics = compare_predictions(data, ff3, deep)
    calibration = core.calibrate_alpha(data)
    print(f"Common window: {TEST_START.date()} to {last.date()}; calibration: {calibration['slope']:.6f}", flush=True)
    # If development calibration turns the forecast off, use the raw factor
    # expected returns to measure the strategy that actually trades on FF3.
    slope = calibration["slope"] if calibration["slope"] > 0 else 1.0
    with TemporaryDirectory(prefix="risk_", dir=OUT) as temporary:
        risks = SharedRiskScenarios(data, Path(temporary))
        result = backtest.run_backtest(data, risks, "test", "GARCH_X", 2.0, slope)
    metrics = compare_portfolios(last)
    pd.DataFrame(metrics).to_csv(OUT / "comparison.csv", index=False)
    core.write_json(OUT / "summary.json", {
        "comparison_start": TEST_START.date(),
        "comparison_end": last.date(),
        "factor_source": str(FACTOR_PATH.relative_to(ROOT)),
        "factor_sha256": core.sha256(FACTOR_PATH),
        "factor_columns": FACTOR_NAMES,
        "factor_file_vintage": "provided historical snapshot; original release timestamps unavailable",
        "lookback_months": LOOKBACK_MONTHS,
        "minimum_valid_months": MIN_MONTHS,
        "score": "OLS factor exposures times trailing mean factor returns; intercept fitted but excluded from signal",
        "missing_exposure": "daily cross-sectional median of fitted names on the common forecast universe",
        "alpha_calibration": calibration,
        "applied_alpha_slope": slope,
        "forecast_diagnostics": diagnostics,
        "metrics": metrics,
        "risk_cache_loads": risks.reused,
        "risk_cache_builds": risks.generated,
        "scheduled_decisions": result["scheduled_decisions"],
        "dynamic_decisions": result["dynamic_decisions"],
        "monthly_fit_audit": audit,
    })
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
