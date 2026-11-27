"""Returns-only, one-state NIG-GARCH-X experiment with the production portfolio engine."""

import os
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "4"

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize
from scipy.special import k1e
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from portfolio_model import backtest, core, scenarios
from risk_model.common import fits
from risk_model.evaluate import coverage_tests, fz0, hac_difference, joint_tail_moment_test

BASE = ROOT / "output/portfolio_v1"
OUT = ROOT / "output/levy_garch_comparison_20261112"
VARIANT = "NIG_GARCH_X"
RISK_MODEL = "GARCH_X"
SCALE = 100.0
SHAPE_BOUNDS = [(np.log(0.04), np.log(8.0)), (-0.80, 0.80)]
PERIODS = {"development": (2018, 2019), "primary_OOS": (2020, 2025), "confirmation": (2026, 2026)}
ORIGINAL_DAILY = backtest.actual_daily_forecast


def nig_parameters(variance, log_gamma, skew):
    gamma = np.exp(log_gamma)
    alpha = gamma / np.sqrt(1 - skew**2)
    beta = skew * alpha
    delta = variance * gamma * (1 - skew**2)
    location = -delta * beta / gamma
    return gamma, alpha, beta, delta, location


def nig_logpdf(x, variance, log_gamma, skew):
    gamma, alpha, beta, delta, location = nig_parameters(variance, log_gamma, skew)
    centered = x - location
    radius = np.hypot(delta, centered)
    arg = alpha * radius
    return (np.log(alpha * delta / np.pi) - np.log(radius)
            + delta * gamma + beta * centered + np.log(k1e(arg)) - arg)


class Quantiles:
    """Numerically invert centered NIG CDFs on a log-variance grid."""

    def __init__(self, parameters):
        self.log_variances = np.linspace(np.log(1e-7), np.log(1e6), 261)
        self.probabilities = np.linspace(0.00025, 0.99975, 2049)
        self.step = self.log_variances[1] - self.log_variances[0]
        self.table = np.empty((len(self.log_variances), len(self.probabilities)))
        self.max_mass_error = 0.
        for j, variance in enumerate(np.exp(self.log_variances)):
            _, _, _, delta, location = nig_parameters(variance, *parameters)
            sigma = np.sqrt(variance)
            core_scale = min(1., delta / sigma)
            center = location / sigma if core_scale < .2 else 0.
            grid = center + core_scale * np.sinh(
                np.linspace(-np.arcsinh(256 / core_scale), np.arcsinh(256 / core_scale), 8193)
            )
            density = np.exp(nig_logpdf(grid * sigma, variance, *parameters)) * sigma
            cdf = cumulative_trapezoid(density, grid, initial=0.)
            self.max_mass_error = max(self.max_mass_error, abs(cdf[-1] - 1))
            self.table[j] = np.interp(self.probabilities, cdf / cdf[-1], grid)
        assert self.max_mass_error < 2e-4, self.max_mass_error

    def standard(self, probabilities, variance):
        assert (variance > 0).all()
        u = (np.log(variance) - self.log_variances[0]) / self.step
        assert (u >= 0).all() and (u < len(self.log_variances) - 1).all()
        p = (probabilities - self.probabilities[0]) / (self.probabilities[1] - self.probabilities[0])
        assert (p >= 0).all() and (p < len(self.probabilities) - 1).all()
        i = u.astype(np.int32)
        j = p.astype(np.int32)
        mix = p - j
        lower = (1 - mix) * self.table[i, j] + mix * self.table[i, j + 1]
        upper = (1 - mix) * self.table[i + 1, j] + mix * self.table[i + 1, j + 1]
        return lower + (u - i) * (upper - lower)


def empirical_probabilities(values):
    return ((rankdata(values, method="average", axis=0) - .5) / values.shape[0]).astype(np.float32)


class LevyRisks(scenarios.Risks):
    def __init__(self, data, temporary_folder):
        self.d = data
        self.folder = temporary_folder
        self.records = fits()
        self.effective = np.array([data.cal.searchsorted(pd.Timestamp(row["first_effective_date"]))
                                   for row in self.records])
        self.reused = self.generated = 0
        self.config_hash = core.sha256(core.CONFIG)
        self.sample_returns = data.a("log_return_one_day")
        self.shape = {}

    def record(self, t):
        return self.records[self.effective.searchsorted(t, side="right") - 1]

    def fit_shape(self, record):
        fit_id = record["fit_id"]
        state = self.state(fit_id, RISK_MODEL)
        cut = self.d.cal.get_loc(pd.Timestamp(record["fit_cutoff"]))
        assert self.d.cal[cut] < pd.Timestamp(record["first_effective_date"])
        start = max(state["start"], cut - 1259, 1)
        days = np.arange(start, cut + 1)
        y = self.sample_returns[days]
        h = state["h"][:, days - state["start"]].T
        valid = (self.d.a("membership")[days - 1] & self.d.a("listed")[days - 1]
                 & np.isfinite(y) & np.isfinite(h) & (h > 0))
        counts = valid.sum(axis=1)
        row, column = np.where(valid)
        # Fixed-seed draw from the past panel, with equal date weights in the likelihood.
        if len(row) > 80000:
            selected = np.random.default_rng(40205130).choice(len(row), 80000, replace=False)
            row, column = row[selected], column[selected]
        values = y[row, column].astype(float) * SCALE
        variance = h[row, column].astype(float) * SCALE**2
        weight = 1. / counts[row]
        weight /= weight.sum()

        def objective(parameters):
            return float(-np.dot(weight, nig_logpdf(values, variance, *parameters)))

        result = minimize(objective, [0., 0.], method="L-BFGS-B", bounds=SHAPE_BOUNDS,
                          options={"ftol": 1e-11, "gtol": 1e-6})
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f"NIG fit {fit_id}: {result.message}")
        parameters = tuple(float(x) for x in result.x)
        self.shape[fit_id] = parameters
        return {"fit_id": fit_id, "first_observation": str(self.d.cal[start].date()),
                "fit_cutoff": record["fit_cutoff"], "first_effective_date": record["first_effective_date"],
                "gamma": float(np.exp(parameters[0])), "beta_over_alpha": parameters[1],
                "observations": len(values), "negative_log_likelihood": result.fun,
                "iterations": int(result.nit)}

    @lru_cache(maxsize=3)
    def quantiles(self, fit_id):
        return Quantiles(self.shape[fit_id])

    def daily_h(self, t, model, idx):
        record = self.record(t)
        state = self.state(record["fit_id"], RISK_MODEL)
        last = self.d.last_quote[t, idx]
        dates = np.where(self.d.a("listed")[t, idx], t + 1, np.maximum(last, state["start"]))
        return state["h"][idx, dates - state["start"]].astype(float)

    def base_cache(self, t):
        name = f"{self.d.cal[t].date()}.npz"
        locations = [BASE / "risk_cache"]
        locations.extend(sorted((ROOT / "output").glob("*/scratch_shared_risk_cache")))
        for folder in locations:
            path = folder / name
            if not path.is_file() or not path.with_suffix(".json").is_file():
                continue
            meta = core.read(path.with_suffix(".json"))
            assert meta["config_sha256"] == self.config_hash
            assert meta["universe_policy"] == "all_previously_quoted_codes"
            self.reused += 1
            break
        else:
            self.build(t)
            path = self.folder / name
            self.generated += 1
        with np.load(path) as source:
            cache = {k: source[k] for k in ("idx", "rho", "industry", "reference_weight", "history_end",
                                            "innovation_template", "GARCH", "GARCH_X")}
        if path.parent == self.folder:
            path.unlink()
            path.with_suffix(".json").unlink()
        assert int(cache["history_end"]) == t
        eligible = self.d.eligible(t)[cache["idx"]]
        np.testing.assert_allclose(cache["reference_weight"], eligible / eligible.sum(), atol=1e-10)
        return cache

    def get(self, t):
        cache = self.base_cache(t)
        fit_id = self.record(t)["fit_id"]
        state = self.state(fit_id, RISK_MODEL)
        idx = cache["idx"]
        dates = np.where(self.d.a("listed")[t, idx], t + 1,
                         np.maximum(self.d.last_quote[t, idx], state["start"]))
        h = state["h"][idx, dates - state["start"]].astype(float)
        tau = state["tau"][idx, dates - state["start"]].astype(float)
        persistence = state["persistence"][cache["industry"]]
        total_h = np.zeros_like(h)
        for _ in range(core.cfg()["holding_sessions"]):
            h = (1 - persistence) * tau + persistence * h
            total_h += h
        rank = empirical_probabilities(cache.pop("GARCH_X"))
        nig = self.quantiles(fit_id).standard(rank, total_h * SCALE**2)
        cache[VARIANT] = np.expm1(nig * np.sqrt(total_h)).astype(np.float32)
        cache["daily_probabilities"] = empirical_probabilities(cache["innovation_template"])
        return cache


def levy_daily_forecast(data, risks, t, model, current, cache, cash_weight):
    idx = cache["idx"]
    held = current[idx] > 1e-10
    stock_ids = idx[held]
    sigma2 = risks.daily_h(t, model, stock_ids)
    fit_id = risks.record(t)["fit_id"]
    standardized = risks.quantiles(fit_id).standard(cache["daily_probabilities"][:, held], sigma2 * SCALE**2)
    adapted = {"idx": stock_ids, "history_end": cache["history_end"], "innovation_template": standardized}
    return ORIGINAL_DAILY(data, risks, t, model, current, adapted, cash_weight)


def fixed_holdings_forecasts(data, risks, folder):
    source = BASE / "backtests/test/GARCH_X_lambda2"
    baseline = pd.read_parquet(source / "daily_actual_holdings_risk.parquet")
    holdings = pd.read_parquet(source / "holdings.parquet").groupby("date")
    cash = pd.read_parquet(source / "nav.parquet").set_index("date").cash_weight
    template_date = None
    rows = []
    for row in baseline.itertuples(index=False):
        t = data.cal.get_loc(row.decision_date)
        if row.template_date != template_date:
            template_date = row.template_date
            template = risks.base_cache(data.cal.get_loc(template_date))
            cache = {"idx": template["idx"], "history_end": template["history_end"],
                     "daily_probabilities": empirical_probabilities(template["innovation_template"])}
        weight = np.zeros(data.N)
        if row.decision_date in holdings.groups:
            positions = holdings.get_group(row.decision_date)
            weight[positions.symbol.map(data.ids).to_numpy()] = positions.weight.to_numpy()
        forecast = levy_daily_forecast(data, risks, t, VARIANT, weight, cache, cash.loc[row.decision_date])
        assert forecast is not None
        forecast.update({k: getattr(row, k) for k in ("actual_market_loss", "outcome_complete", "fresh_marks")})
        rows.append(forecast)
    result = pd.DataFrame(rows)
    core.write_frame(folder / "fixed_GARCH_X_holdings_test.parquet", result)
    return result


def tail_scores(frame, period, model, book, calendar):
    valid = frame[frame.outcome_complete.eq(True) & frame.equity_weight.gt(1e-8)].copy()
    date_indices = calendar.get_indexer(valid.decision_date)
    loss = valid.actual_market_loss.to_numpy(float)
    rows = []
    for level in (.95, .99):
        suffix = str(round(100 * level))
        var = valid[f"raw_VaR{suffix}"].to_numpy(float)
        es = valid[f"raw_ES{suffix}"].to_numpy(float)
        scores = fz0(loss, var, es, level)
        rows.append({"period": period, "model": model, "holdings": book, "level": level,
                     "mean_VaR": float(var.mean()), "mean_ES": float(es.mean()),
                     "FZ0_mean": float(np.nanmean(scores)),
                     **coverage_tests(loss > var, date_indices, level),
                     **joint_tail_moment_test(loss, var, es, date_indices, level)})
    return rows


def compare(data, risks, folder, aversion):
    performance, tails, paired = [], [], []
    fixed = fixed_holdings_forecasts(data, risks, folder)
    for period, (start, end) in PERIODS.items():
        phase = "development" if period == "development" else "test"
        net = {}
        for model in (VARIANT, RISK_MODEL, "GARCH"):
            run = (folder if model == VARIANT else BASE) / f"backtests/{phase}/{model}_lambda{aversion:g}"
            if not run.is_dir():
                continue
            nav = pd.read_parquet(run / "nav.parquet")
            subset = nav[nav.date.dt.year.between(start, end)]
            if subset.index[0] == 0:
                subset = subset.iloc[1:]
            net[model] = subset.set_index("date")[["net_return", "rf_return"]]
            performance.append({"period": period, "model": model, **backtest.performance(subset)})
            frame = pd.read_parquet(run / "daily_actual_holdings_risk.parquet")
            tails += tail_scores(frame[frame.decision_date.dt.year.between(start, end)], period,
                                 model, "own strategy", data.cal)
        if phase == "test":
            tails += tail_scores(fixed[fixed.decision_date.dt.year.between(start, end)], period,
                                 VARIANT, "original GARCH-X strategy", data.cal)
        first, second = net[VARIANT], net[RISK_MODEL]
        assert first.index.equals(second.index) and np.array_equal(first.rf_return, second.rf_return)
        daily = first.net_return - second.net_return
        sample = np.column_stack((first.net_return - first.rf_return, second.net_return - second.rf_return))
        rng = np.random.default_rng(40205130)
        n = len(sample)
        start_days = rng.integers(0, n, size=(2000, (n + 62) // 63))
        indices = ((start_days[..., None] + np.arange(63)) % n).reshape(2000, -1)[:, :n]
        draws = sample[indices]
        sharpe = np.sqrt(252) * draws.mean(1) / draws.std(1, ddof=1)
        hac = hac_difference(daily, 21)
        hac["mean_difference"] = hac.pop("mean_GARCH_X_minus_GARCH")
        paired.append({"period": period, "NIG_minus_GARCH_X_daily_return": hac,
                       "Sharpe_difference_CI95": np.quantile(sharpe[:, 0] - sharpe[:, 1], [.025, .975]).tolist(),
                       "bootstrap_block_sessions": 63, "bootstrap_draws": 2000})
    pd.DataFrame(performance).to_csv(folder / "performance.csv", index=False)
    core.write_json(folder / "VaR_ES_calibration.json", tails)
    core.write_json(folder / "paired_tests.json", paired)
    print(pd.DataFrame(performance)[["period", "model", "total_return", "annualized_return",
                                     "annualized_volatility", "Sharpe", "maximum_drawdown"]].to_string(index=False), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    core.OUT = backtest.OUT = OUT
    locked = core.read(BASE / "locked_selection.json")
    assert locked["selected_risk_model"] == RISK_MODEL
    aversion = locked["common_risk_aversion"]
    slope = core.read(BASE / "alpha_calibration.json")["slope"]
    data = core.Inputs()
    backtest.cfg = lambda: {**core.cfg(), "risk_models": core.cfg()["risk_models"] + [VARIANT]}
    backtest.actual_daily_forecast = levy_daily_forecast
    with TemporaryDirectory(prefix="risk_", dir=OUT) as temporary:
        risks = LevyRisks(data, Path(temporary))
        estimates = [risks.fit_shape(record) for record in risks.records]
        core.write_json(OUT / "quarterly_NIG_shape.json", estimates)
        print(f"Fitted {len(estimates)} quarterly NIG distributions through historical cutoffs.", flush=True)
        for phase in ("development", "test"):
            backtest.run_backtest(data, risks, phase, VARIANT, aversion, slope, save_details=True)
        compare(data, risks, OUT, aversion)
        core.write_json(OUT / "experiment.json", {
            "model": VARIANT,
            "paper": "Ornthanalai (2014), 10.1016/j.jfineco.2013.11.009, Table 1 and Sections 3.1-3.3",
            "specification": "Zero-mean pure NIG with activity proportional to frozen GARCH-X variance. "
                             "Two-stage physical-measure fit with one state, common quarterly shape.",
            "variance_recursion": "Original point-in-time company-conditioned GARCH-X variance path.",
            "portfolio_dependence": "Historical rank copula of one-day innovations or 21-day GARCH-X blocks.",
            "horizon_approximation": "Conditional expected variance path, excluding the execution bridge. "
                                     "Aggregate activity under the frozen expected path.",
            "tail_policy": "Original loss_tail function, 95/99% diagnostics, original 21-day ES95 budget "
                           "using the exact ordinary-GARCH scenario reference.",
            "portfolio_config_sha256": core.sha256(core.CONFIG),
            "portfolio_implementation_sha256": backtest.implementation_hash(),
            "experiment_code_sha256": core.sha256(Path(__file__)),
            "alpha_slope": slope, "risk_aversion": aversion, "return_signals": data.provenance,
            "risk_caches_reused": risks.reused, "risk_caches_generated": risks.generated,
        })


if __name__ == "__main__":
    main()
