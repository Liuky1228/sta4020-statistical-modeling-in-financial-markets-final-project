"""Swap CSI 800 FF3 or FF5 predictions into the frozen GARCH-X allocator."""

import argparse
from tempfile import TemporaryDirectory

import backtest_three_factor as shared
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = shared.ROOT
OUT = ROOT / "output/ff_csi800_comparison_20261112"
DATA = ROOT / "data/ff_csi800"
FACTORS = DATA / "monthly_factors.csv"
PERIODS = {"development": (2018, 2019), "primary_OOS": (2020, 2025), "confirmation": (2026, 2026)}
MODELS = {"FF3": ["MKT", "SMB3", "HML"], "FF5": ["MKT", "SMB5", "HML", "RMW", "CMA"]}


def monthly_inputs(data, columns):
    factors = pd.read_csv(FACTORS, parse_dates=["date"]).set_index("date")
    end = data.cal.get_indexer(factors.index)
    start = data.cal.get_indexer(pd.to_datetime(factors.formation_date))
    assert (start >= 0).all() and (end > start).all()
    close = data.a("adjusted_close")
    observed = data.a("observed")
    valid = observed[start] & observed[end] & (close[start] > 0)
    excess = np.divide(close[end], close[start], out=np.full(valid.shape, np.nan), where=valid)
    excess -= 1 + factors.RF.to_numpy()[:, None]
    return factors.index.to_period("M"), factors[columns].to_numpy(), excess, factors.index[-1]


def diagnostics(data, forecasts):
    rows = []
    close, observed = data.a("adjusted_close"), data.a("observed")
    for name, (start, end) in PERIODS.items():
        for t in range(data.cal.searchsorted(pd.Timestamp(start, 1, 1)), data.T - 22):
            if data.cal[t + 22].year > end:
                break
            valid = np.isfinite(forecasts[t]) & np.isfinite(data.mu[t]) & observed[t + 1] & observed[t + 22]
            if valid.sum() < 30:
                continue
            realized = close[t + 22, valid].astype(float) / close[t + 1, valid] - 1
            estimates = [forecasts[t, valid], data.mu[t, valid]]
            row = {"period": name, "decision_date": data.cal[t], "label_end": data.cal[t + 22],
                   "stocks": int(valid.sum())}
            for key, x in zip(("FF", "Transformer"), estimates):
                row[f"{key}_IC"] = np.corrcoef(x, realized)[0, 1] if x.std() else np.nan
                row[f"{key}_RankIC"] = np.corrcoef(rankdata(x), rankdata(realized))[0, 1] if x.std() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    model = parser.parse_args().model
    folder = OUT / model
    folder.mkdir(parents=True, exist_ok=True)
    core, backtest = shared.core, shared.backtest
    core.OUT = backtest.OUT = folder
    data = core.Inputs()
    shared.FACTOR_NAMES = MODELS[model]
    months, factors, excess, last = monthly_inputs(data, MODELS[model])
    assert months[-1] == pd.Period("2026-10", freq="M")
    predictions, audit = shared.fit_signals(data, months, factors, excess, last)
    assert np.array_equal(np.isfinite(predictions), np.isfinite(data.mu))
    assert all(x["last_training_month"] < x["signal_month"] for x in audit)
    stats = diagnostics(data, predictions)
    core.write_frame(folder / "daily_forecast_diagnostics.parquet", stats)
    assert not stats.isna().any().any()
    day, asset = np.where(np.isfinite(predictions))
    signals = pd.DataFrame({"decision_date": data.cal[day], "symbol": np.asarray(data.symbols)[asset],
                            "predicted_return_21_simple": predictions[day, asset]})
    core.write_frame(folder / "predictions.parquet", signals)
    data.mu = predictions
    calibration = core.calibrate_alpha(data)
    slope = calibration["slope"] or 1.
    locked = core.read(shared.BASE / "locked_selection.json")
    aversion = locked["common_risk_aversion"]
    assert locked["selected_risk_model"] == "GARCH_X"
    print(f"{model}: 60-month OLS fit, development slope={calibration['slope']:.6f}, "
          f"applied slope={slope:.6f}", flush=True)
    with TemporaryDirectory(prefix="risk_", dir=folder) as temporary:
        risk = shared.SharedRiskScenarios(data, shared.Path(temporary))
        for phase in ("development", "test"):
            backtest.run_backtest(data, risk, phase, "GARCH_X", aversion, slope, save_details=True)
    summary = stats.groupby("period")[["FF_IC", "FF_RankIC", "Transformer_IC", "Transformer_RankIC"]].mean()
    summary["dates"] = stats.groupby("period").size()
    core.write_json(folder / "run_manifest.json", {
        "model": model, "factor_columns": MODELS[model], "factor_file_sha256": core.sha256(FACTORS),
        "fit_rule": "Monthly OLS with intercept over the prior 60 completed months, at least 36 matched months. "
                    "Score is beta times trailing factor means, excluding intercept. Missing beta forecasts "
                    "receive the same-day median on the common Transformer universe.",
        "calibration": calibration, "applied_slope": slope,
        "calibration_fallback": "Use unit slope when the nonnegative development calibration is zero, "
                                "to preserve the benchmark's economic signal.",
        "portfolio_config_sha256": core.sha256(core.CONFIG),
        "return_signal_sources": data.provenance, "risk_caches_reused": risk.reused,
        "risk_caches_generated": risk.generated, "monthly_fit_audit": audit,
        "diagnostics": summary.to_dict("index"),
    })
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
