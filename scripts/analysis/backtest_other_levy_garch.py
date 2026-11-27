"""Run Merton, Variance Gamma or CGMY with the frozen portfolio engine."""

import argparse
from functools import lru_cache
from tempfile import TemporaryDirectory

import backtest_levy_garch as common
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize


SPECS = {
    "MJ": (("jump_variance_share", "jump_mean", "log_jump_sd"),
           [(0.02, 0.97), (-8., 8.), (np.log(.15), np.log(25.))], [.55, -.3, np.log(3.)]),
    "VG": (("jump_variance_share", "gamma_drift", "log_gamma_sd"),
           [(0.02, 0.97), (-8., 8.), (np.log(.15), np.log(25.))], [.7, -.3, np.log(3.)]),
    "CGMY": (("jump_variance_share", "log_left_rate", "log_right_rate", "Y"),
             [(0.02, 0.97), (np.log(.04), np.log(5.)), (np.log(.04), np.log(5.)), (.05, 1.85)],
             [.7, np.log(.35), np.log(.45), .5]),
}
OUT = common.ROOT / "output/levy_garch_extensions_20261112"


def unit_cumulant(u, model, parameters):
    """Log characteristic function per unit of conditional variance."""
    share = parameters[0]
    z = 1j * u
    if model == "MJ":
        theta, log_sigma = parameters[1:]
        sigma2 = np.exp(2 * log_sigma)
        jump = (np.expm1(theta * z + .5 * sigma2 * z**2) - theta * z) / (theta**2 + sigma2)
    elif model == "VG":
        theta, log_sigma = parameters[1:]
        sigma2 = np.exp(2 * log_sigma)
        jump = (-np.log1p(-theta * z - .5 * sigma2 * z**2) - theta * z) / (theta**2 + sigma2)
    else:
        left, right = np.exp(parameters[1:3])
        y = parameters[3]

        def compensated(rate, shift):
            return rate**y * (np.expm1(y * np.log1p(shift / rate)) - y * shift / rate)

        if abs(y - 1) < 1e-6:
            jump = sum((rate + shift) * np.log1p(shift / rate) - shift
                       for rate, shift in ((left, z), (right, -z)))
        else:
            jump = (compensated(left, z) + compensated(right, -z)) / (y * (y - 1))
        jump /= left**(y - 2) + right**(y - 2)
    return (1 - share) * .5 * z**2 + share * jump


class FourierQuantiles(common.Quantiles):
    """Invert a Gaussian-smoothed Lévy law on a standardized return grid."""

    def __init__(self, model, parameters):
        self.log_variances = np.linspace(np.log(1e-7), np.log(1e6), 261)
        self.probabilities = np.linspace(.00025, .99975, 2049)
        self.step = self.log_variances[1] - self.log_variances[0]
        self.table = np.empty((len(self.log_variances), len(self.probabilities)))
        n = 32768
        dx = 1 / 64
        grid = (np.arange(n) - n // 2) * dx
        frequency = 2 * np.pi * np.fft.rfftfreq(n, dx)
        # At the lowest admissible Gaussian share this cutoff leaves |CF| < 1e-14.
        active = np.searchsorted(frequency, 48)
        phase = 1 - 2 * (np.arange(active) % 2)
        spectrum = np.zeros(len(frequency), dtype=complex)
        self.max_negative_mass = 0.
        for j, variance in enumerate(np.exp(self.log_variances)):
            cf = np.exp(variance * unit_cumulant(frequency[:active] / np.sqrt(variance), model, parameters))
            spectrum[:active] = np.conj(cf) * phase
            density = np.fft.irfft(spectrum, n=n) / dx
            self.max_negative_mass = max(self.max_negative_mass, float(-np.minimum(density, 0).sum() * dx))
            cdf = cumulative_trapezoid(np.maximum(density, 0), grid, initial=0)
            self.table[j] = np.interp(self.probabilities, cdf / cdf[-1], grid)
        if self.max_negative_mass > 1e-6:
            raise ValueError(f"Unstable Fourier inversion: {self.max_negative_mass}")


class FittedRisk(common.LevyRisks):
    def __init__(self, data, temporary, model):
        super().__init__(data, temporary)
        self.model = model

    def fit_shape(self, record):
        fit_id = record["fit_id"]
        state = self.state(fit_id, common.RISK_MODEL)
        cut = self.d.cal.get_loc(pd.Timestamp(record["fit_cutoff"]))
        assert self.d.cal[cut] < pd.Timestamp(record["first_effective_date"])
        start = max(state["start"], cut - 1259, 1)
        days = np.arange(start, cut + 1)
        returns = self.sample_returns[days]
        h = state["h"][:, days - state["start"]].T
        valid = (self.d.a("membership")[days - 1] & self.d.a("listed")[days - 1]
                 & np.isfinite(returns) & np.isfinite(h) & (h > 0))
        counts = valid.sum(axis=1)
        row, column = np.where(valid)
        if len(row) > 80000:
            selected = np.random.default_rng(40205130).choice(len(row), 80000, replace=False)
            row, column = row[selected], column[selected]
        variance = h[row, column].astype(float) * common.SCALE**2
        z = returns[row, column] / np.sqrt(h[row, column])
        weight = 1. / counts[row]
        frequencies = np.array([.20, .35, .55, .80, 1.1, 1.5, 2.1, 2.8, 3.5])
        empirical = np.exp(1j * z[:, None] * frequencies)
        groups = np.array_split(np.argsort(variance), 32)
        representative = np.array([np.average(variance[g], weights=weight[g]) for g in groups])[:, None]
        target = np.array([np.average(empirical[g], axis=0, weights=weight[g]) for g in groups])
        group_weight = np.array([weight[g].sum() for g in groups])
        group_weight /= group_weight.sum()
        argument = frequencies / np.sqrt(representative)
        names, bounds, initial = SPECS[self.model]

        def objective(parameters):
            theoretical = np.exp(representative * unit_cumulant(argument, self.model, parameters))
            return float(group_weight @ np.mean(np.abs(theoretical - target)**2, axis=1))

        candidates = [
            minimize(objective, seed, method="L-BFGS-B", bounds=bounds,
                     options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 400})
            for seed in (initial, [min(initial[0] + .2, .9), *initial[1:]],
                         ([initial[0], initial[1], initial[2], 1.4] if self.model == "CGMY"
                          else [initial[0], -initial[1], initial[2]]))
        ]
        fit = min((fit for fit in candidates if fit.success and np.isfinite(fit.fun)), key=lambda fit: fit.fun)
        self.shape[fit_id] = tuple(fit.x)
        return {"fit_id": fit_id, "fit_cutoff": record["fit_cutoff"],
                "first_effective_date": record["first_effective_date"], "observations": len(z),
                "ECF_loss": float(fit.fun), **dict(zip(names, fit.x))}

    @lru_cache(maxsize=3)
    def quantiles(self, fit_id):
        return FourierQuantiles(self.model, self.shape[fit_id])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SPECS)
    model = parser.parse_args().model
    common.VARIANT = f"{model}_GARCH_X"
    folder = OUT / model
    folder.mkdir(parents=True, exist_ok=True)
    common.core.OUT = common.backtest.OUT = folder
    lock = common.core.read(common.BASE / "locked_selection.json")
    assert lock["selected_risk_model"] == common.RISK_MODEL
    aversion = lock["common_risk_aversion"]
    slope = common.core.read(common.BASE / "alpha_calibration.json")["slope"]
    data = common.core.Inputs()
    common.backtest.cfg = lambda: {**common.core.cfg(), "risk_models":
                                  common.core.cfg()["risk_models"] + [common.VARIANT]}
    common.backtest.actual_daily_forecast = common.levy_daily_forecast
    with TemporaryDirectory(prefix="risk_", dir=folder) as temporary:
        risks = FittedRisk(data, common.Path(temporary), model)
        estimates = [risks.fit_shape(record) for record in risks.records]
        common.core.write_json(folder / "quarterly_shape.json", estimates)
        print(f"{model}: fitted {len(estimates)} quarterly distributions", flush=True)
        for phase in ("development", "test"):
            common.backtest.run_backtest(data, risks, phase, common.VARIANT, aversion, slope, save_details=True)
        common.compare(data, risks, folder, aversion)
        paired_file = folder / "paired_tests.json"
        tests = common.core.read(paired_file)
        for row in tests:
            row[f"{model}_minus_GARCH_X_daily_return"] = row.pop("NIG_minus_GARCH_X_daily_return")
        common.core.write_json(paired_file, tests)
        common.core.write_json(folder / "experiment.json", {
            "model": common.VARIANT,
            "paper": "Ornthanalai (2014), 10.1016/j.jfineco.2013.11.009, Table 1",
            "specification": "One fixed-quarter Gaussian/jump variance split with common GARCH-X total variance. "
                             "Centered Lévy increment, Gaussian plus Merton/VG/CGMY jump.",
            "shape_estimation": "Variance-stratified empirical characteristic function, 32 bins, nine frequencies, "
                                "same historical fit windows as NIG. NIG used its closed-form likelihood.",
            "conditional_dependence": "Same historical rank copula as NIG at each horizon.",
            "tail_policy": "Original VaR and ES rules and ordinary-GARCH ES95 reference.",
            "risk_aversion": aversion, "alpha_slope": slope, "signals": data.provenance,
            "portfolio_config_sha256": common.core.sha256(common.core.CONFIG),
            "portfolio_implementation_sha256": common.backtest.implementation_hash(),
            "comparison_code_sha256": common.core.sha256(common.Path(__file__)),
        })


if __name__ == "__main__":
    main()
