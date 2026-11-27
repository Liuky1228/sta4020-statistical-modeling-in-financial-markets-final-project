"""Compare two FF3 portfolios under matched allocation and execution rules."""

import argparse
from dataclasses import dataclass
from functools import lru_cache
from tempfile import TemporaryDirectory

import backtest_csi800_fama_french as ff
import numpy as np
import pandas as pd
from scipy.stats import norm

shared = ff.shared
core, backtest = shared.core, shared.backtest
ROOT = shared.ROOT
OUT = ROOT / "output/ff3_risk_comparison_20261112"
SOURCE = ff.OUT / "FF3"
SIGNALS = SOURCE / "predictions.parquet"
FACTOR_MODEL = "FF3_Factor_Covariance"
MODELS = {"garch": "GARCH_X", "factor": FACTOR_MODEL}
TAIL = {level: (norm.ppf(level / 100), norm.pdf(norm.ppf(level / 100)) / (1 - level / 100))
        for level in (95, 99)}


@dataclass
class FactorMoments:
    exposure: np.ndarray
    factor_covariance: np.ndarray
    specific_variance: np.ndarray
    es95_multiplier = TAIL[95][1]

    def covariance(self, ids):
        exposure = self.exposure[ids]
        covariance = exposure @ self.factor_covariance @ exposure.T
        covariance[np.diag_indices_from(covariance)] += self.specific_variance[ids]
        return covariance

    def variance(self, ids, weights):
        exposure = weights @ self.exposure[ids]
        return float(exposure @ self.factor_covariance @ exposure
                     + (weights**2) @ self.specific_variance[ids])


def load_signals(data):
    signals = pd.read_parquet(SIGNALS)
    days = data.cal.get_indexer(signals.decision_date)
    stocks = pd.Index(data.symbols).get_indexer(signals.symbol)
    assert (days >= 0).all() and (stocks >= 0).all()
    assert not signals.duplicated(["decision_date", "symbol"]).any()
    result = np.full_like(data.mu, np.nan)
    result[days, stocks] = signals.predicted_return_21_simple.to_numpy()
    assert np.array_equal(np.isfinite(result), np.isfinite(data.mu))
    return result


def estimate_monthly_moments(data):
    months, factors, excess, _ = ff.monthly_inputs(data, ff.MODELS["FF3"])
    decision_months = data.cal.to_period("M")
    audit, snapshots = [], {}
    for month in decision_months[data.cal.year >= 2018].unique():
        end = months.searchsorted(month)
        begin = end - shared.LOOKBACK_MONTHS
        assert begin >= 0 and months[end - 1] < month
        x = factors[begin:end]
        design = np.column_stack((np.ones(len(x)), x))
        responses = excess[begin:end]
        exposures = np.full((data.N, x.shape[1]), np.nan)
        specific = np.full(data.N, np.nan)
        for stock in np.flatnonzero(np.isfinite(responses).sum(axis=0) >= shared.MIN_MONTHS):
            valid = np.isfinite(responses[:, stock])
            coefficients, _, rank, _ = np.linalg.lstsq(design[valid], responses[valid, stock], rcond=None)
            if rank == design.shape[1]:
                exposures[stock] = coefficients[1:]
                residuals = responses[valid, stock] - design[valid] @ coefficients
                specific[stock] = max(float(residuals @ residuals) / (valid.sum() - rank), 1e-10)
        fitted = np.isfinite(specific)
        predicted = (exposures @ x.mean(axis=0)).astype(np.float32)
        sub = data.mu[decision_months == month]
        direct = np.isfinite(sub) & fitted
        np.testing.assert_allclose(sub[direct], np.broadcast_to(predicted, sub.shape)[direct],
                                   rtol=1e-6, atol=1e-9)
        covariance = np.cov(x, rowvar=False, ddof=1)
        snapshots[month] = FactorMoments(exposures, covariance, specific)
        audit.append({"decision_month": str(month), "first_fit_month": str(months[begin]),
                      "last_fit_month": str(months[end-1]), "individual_fits": int(fitted.sum()),
                      "forecast_rows_with_direct_risk": int(direct.sum()),
                      "forecast_rows_with_risk_fallback": int(np.isfinite(sub).sum() - direct.sum())})
    return snapshots, audit


class FactorRisk(shared.SharedRiskScenarios):
    def __init__(self, data, temporary, snapshots, fingerprint):
        super().__init__(data, temporary)
        self.snapshots = snapshots
        self.months = data.cal.to_period("M")
        self.fingerprint = fingerprint
        self.horizon = core.cfg()["holding_sessions"]

    @lru_cache(maxsize=4)
    def moments(self, day):
        month = self.snapshots[self.months[day]]
        variance = month.specific_variance.copy()
        exposure = month.exposure.copy()
        missing = ~np.isfinite(variance)
        donors = self.d.eligible(day) & ~missing
        if not donors.any():
            raise ValueError(f"No eligible factor risk donors at {self.d.cal[day]}")
        industry = self.d.a("industry_id")[day]
        fallback_beta = np.median(exposure[donors], axis=0)
        fallback_var = np.quantile(variance[donors], .75)
        for group in np.unique(industry[missing]):
            cells = missing & (industry == group)
            peers = donors & (industry == group)
            if peers.sum() >= 5:
                exposure[cells] = np.median(exposure[peers], axis=0)
                variance[cells] = np.quantile(variance[peers], .75)
            else:
                exposure[cells] = fallback_beta
                variance[cells] = fallback_var
        return FactorMoments(exposure, month.factor_covariance, variance)

    def get(self, t):
        cache = super().get(t)
        cache["factor_risk"] = self.moments(t)
        return cache

    def monitor_variances(self, day, ids, portfolio, reference):
        moments = self.moments(day)
        return tuple(moments.variance(ids, weights) / self.horizon for weights in (portfolio, reference))

    def actual_daily_forecast(self, t, model, current, cache, cash_weight):
        ids = np.flatnonzero(current > 1e-10)
        sigma = np.sqrt(self.moments(t).variance(ids, current[ids]) / self.horizon)
        cash = self.d.rf[t+1] * cash_weight if t+1 < self.d.T else 0.
        row = {"decision_date": self.d.cal[t], "model": model,
               "template_date": self.d.cal[self.d.cal.searchsorted(self.months[t].start_time) - 1],
               "equity_weight": float(current.sum()), "forecast_sigma1": sigma, "scenario_mean": cash}
        for level, (var_multiplier, es_multiplier) in TAIL.items():
            var, es = var_multiplier * sigma, es_multiplier * sigma
            row.update({f"raw_VaR{level}": var - cash, f"raw_ES{level}": es - cash,
                        f"unexpected_VaR{level}": var, f"unexpected_ES{level}": es})
        return row


def verify_garch_reproduction(folder, phases):
    checks = {}
    for phase in phases:
        sub = f"backtests/{phase}/GARCH_X_lambda2"
        new = pd.read_parquet(folder / sub / "nav.parquet")
        original = pd.read_parquet(SOURCE / sub / "nav.parquet")
        pd.testing.assert_frame_equal(new, original)
        for name in ("decisions.parquet", "trades.parquet", "holdings.parquet",
                     "daily_actual_holdings_risk.parquet"):
            pd.testing.assert_frame_equal(pd.read_parquet(folder / sub / name), pd.read_parquet(SOURCE / sub / name))
        checks[phase] = {"nav_rows": len(new), "identical_ledgers_and_risk_forecasts": True}
    core.write_json(folder / "reproduction.json", checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    args = parser.parse_args()
    model = MODELS[args.model]
    folder = OUT / args.model
    folder.mkdir(parents=True, exist_ok=True)
    core.OUT = backtest.OUT = folder
    data = core.Inputs()
    data.mu = load_signals(data)
    lock = core.read(shared.BASE / "locked_selection.json")
    assert lock["selected_risk_model"] == "GARCH_X"
    aversion = lock["common_risk_aversion"]
    previous = core.read(SOURCE / "run_manifest.json")
    assert previous["factor_file_sha256"] == core.sha256(ff.FACTORS)
    slope = previous["applied_slope"]
    inputs = {path.relative_to(ROOT).as_posix(): core.sha256(path)
              for path in (SIGNALS, ff.FACTORS, core.CONFIG, shared.Path(__file__))}
    with TemporaryDirectory(prefix="risk_", dir=folder) as temporary:
        if args.model == "factor":
            moments, audit = estimate_monthly_moments(data)
            risks = FactorRisk(data, shared.Path(temporary), moments, inputs)
            core.write_json(folder / "monthly_risk_fit_audit.json", audit)
            print(f"Estimated and matched FF3 exposures for {len(moments)} months", flush=True)
        else:
            risks = shared.SharedRiskScenarios(data, shared.Path(temporary))
        phases = ("development", "test")
        override = model if args.model == "factor" else None
        for phase in phases:
            backtest.run_backtest(data, risks, phase, model, aversion, slope, save_details=True,
                                  risk_model_override=override)
        core.write_json(folder / "experiment.json", {
            "model": model, "return_model": "Identical frozen CSI 800 FF3 forecasts",
            "inputs": inputs, "risk_aversion": aversion, "alpha_slope": slope,
            "factor_risk": ("Monthly factor covariance plus OLS residual diagonal; 60 completed months, minimum "
                            "36 paired observations per stock. Sparse histories use industry or market peer betas "
                            "and 75th-percentile specific variance.") if override else None,
            "tail_budget": "Original 1.25 times ordinary-GARCH reference ES95, unchanged on the same decision date.",
            "factor_tail": ("Normal VaR/ES for centered 21-session loss. Daily monitoring uses monthly variance "
                            "divided by 21, with zero equity mean and the existing cash carry convention.") if override else None,
            "risk_caches_reused": risks.reused, "risk_caches_generated": risks.generated,
        })
    if args.model == "garch":
        verify_garch_reproduction(folder, phases)


if __name__ == "__main__":
    main()
