"""Summarize matched factor backtests and publish their figure atlas."""

from html import escape
from pathlib import Path

from backtest_csi800_fama_french import DATA, FACTORS, OUT, PERIODS, ROOT, shared
from figure_style import apply_style, polish, save_figure
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"Transformer": "#574284", "FF3": "#208276", "FF5": "#B17D32",
          "History Ridge": "#44709A", "Equal Weight": "#767676"}
NAMES = {"development": "Development | 2018-2019", "primary_OOS": "Primary test | 2020-2025",
         "confirmation": "Confirmation | 2026 through 6 November"}


def nav_files(phase):
    relative = Path(f"backtests/{phase}/GARCH_X_lambda2/nav.parquet")
    return {"Transformer": shared.BASE / relative, "FF3": OUT / "FF3" / relative,
            "FF5": OUT / "FF5" / relative,
            "History Ridge": ROOT / "output/linear_signal_comparison_20261110/portfolios/LinearHistory" / relative,
            "Equal Weight": shared.BASE / f"backtests/{phase}/Equal_weight_lambda2/nav.parquet"}


def summarize():
    core, backtest = shared.core, shared.backtest
    rows, curve, paired = [], [], []
    for period, (start, end) in PERIODS.items():
        phase = "development" if period == "development" else "test"
        frames = {}
        for model, file in nav_files(phase).items():
            nav = pd.read_parquet(file)
            frame = nav.loc[nav.date.dt.year.between(start, end)].copy()
            if frame.index[0] == 0:
                assert frame.iloc[0].net_return == 0
                frame = frame.iloc[1:].copy()
            frames[model] = frame.set_index("date")
            rows.append({"period": period, "model": model, **backtest.performance(frame)})
            curve.append(pd.DataFrame({"period": period, "model": model, "date": frame.date,
                                       "wealth": (1 + frame.net_return).cumprod()}))
        reference = frames["Transformer"]
        n = len(reference)
        for model, frame in frames.items():
            assert frame.index.equals(reference.index), (period, model)
            np.testing.assert_array_equal(frame.rf_return, reference.rf_return)
        rng = np.random.default_rng(40205130)
        start_days = rng.integers(0, n, size=(2000, (n + 62) // 63))
        indices = ((start_days[..., None] + np.arange(63)) % n).reshape(2000, -1)[:, :n]
        for model in ("FF3", "FF5"):
            left, right = frames[model], reference
            excess = np.column_stack((left.net_return - left.rf_return, right.net_return - right.rf_return))
            samples = excess[indices]
            sharpe = samples.mean(axis=1) / samples.std(axis=1, ddof=1) * np.sqrt(252)
            total = np.prod(1 + np.column_stack((left.net_return, right.net_return))[indices], axis=1)
            measure = total if period == "confirmation" else total**(252 / n)
            paired.append({"model": model, "reference": "Transformer", "period": period,
                           "block_sessions": 63, "draws": 2000, "daily_observations": n,
                           "Sharpe_difference_CI95": np.quantile(sharpe[:, 0] - sharpe[:, 1], [.025, .975]).tolist(),
                           "net_return_difference_CI95": np.quantile(measure[:, 0] - measure[:, 1], [.025, .975]).tolist(),
                           "net_return_measure": "cumulative" if period == "confirmation" else "annualized"})
    portfolio = pd.DataFrame(rows)
    portfolio.to_csv(OUT / "portfolio_comparison.csv", index=False)
    wealth = pd.concat(curve, ignore_index=True)
    wealth.to_csv(OUT / "wealth_by_period.csv", index=False)
    core.write_json(OUT / "paired_tests.json", paired)

    diagnostics = []
    for model in ("FF3", "FF5"):
        path = OUT / model / "run_manifest.json"
        run = core.read(path)
        assert run["factor_file_sha256"] == core.sha256(FACTORS)
        audit = pd.DataFrame(run["monthly_fit_audit"])
        for period, (start, end) in PERIODS.items():
            year = audit.signal_month.str[:4].astype(int)
            part = audit.loc[year.between(start, end)]
            imputed = part.imputed_stock_date_forecasts.sum()
            coverage = imputed / (imputed + part.direct_stock_date_forecasts.sum())
            diagnostics.append({"period": period, "model": model, "missing_beta_imputation_rate": coverage,
                                **run["diagnostics"][period]})
    prediction = pd.DataFrame(diagnostics)
    prediction.to_csv(OUT / "forecast_comparison.csv", index=False)
    professor = ROOT / "data/professor/raw/FF5.csv"
    a, b = (pd.read_csv(path, parse_dates=["date"]).set_index("date") for path in (FACTORS, professor))
    a.index, b.index = a.index.to_period("M"), b.index.to_period("M")
    overlap = a.join(b, how="inner", lsuffix="_local", rsuffix="_instructor")
    correlation = {k: float(overlap[f"{k}_local"].corr(overlap[f"{k}_instructor"]))
                   for k in ("MKT", "HML", "RMW", "CMA")}
    correlation["SMB5"] = float(overlap.SMB5.corr(overlap.SMB))
    core.write_json(OUT / "instructor_overlap.json",
                    {"months": len(overlap), "factor_return_correlations": correlation})
    print(portfolio[["period", "model", "total_return", "annualized_return", "annualized_volatility",
                     "Sharpe", "maximum_drawdown"]].to_string(index=False), flush=True)
    print(prediction.to_string(index=False), flush=True)
    return wealth


def plot_atlas(wealth, *, output=OUT, colors=COLORS,
               title="CSI 800 factor benchmarks and the Transformer strategy", source_paths=None):
    apply_style()
    folder = output / "figures"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    fig.subplots_adjust(left=.065, right=.985, bottom=.24, top=.80, wspace=.25)
    fig.suptitle(title, fontsize=18, y=.96)
    for ax, (period, label) in zip(axes, NAMES.items()):
        part = wealth.loc[wealth.period.eq(period)]
        for model, group in part.groupby("model", sort=False):
            ax.plot(group.date, group.wealth, label=model, color=colors[model],
                    linewidth=1.85 if model == "Transformer" else 1.35,
                    linestyle="--" if model == "Equal Weight" else "-")
        ax.axhline(1, lw=.7, color="#a9a9a9")
        ax.set_title(label, fontsize=12)
        ax.set_xlabel("Date")
        ax.set_ylabel("Net wealth, opening value = 1")
        if period == "confirmation":
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        elif period == "development":
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        else:
            ax.xaxis.set_major_locator(mdates.YearLocator(2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        polish(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .09), ncol=5, frameon=False)
    note = ("After trading costs. The test account starts in January 2020. "
            "The 2026 panel rebases the continuing account for display.")
    fig.text(.065, .045, note, fontsize=10)
    record = save_figure(fig, folder / "factor_benchmark_net_wealth", panel_names=list(PERIODS))
    plt.close(fig)
    sources = [output / "wealth_by_period.csv", FACTORS, DATA / "construction.json"]
    sources.extend(source_paths if source_paths is not None else
                   [*nav_files("development").values(), *nav_files("test").values()])
    catalog = {"title": title, "caption": note, "font": record["font"], "png_dpi": record["png_dpi"],
               "sources": [{"path": p.relative_to(ROOT).as_posix(), "sha256": shared.core.sha256(p)}
                           for p in sources], "panels": list(NAMES.values())}
    shared.core.write_json(folder / "catalog.json", catalog)
    names = {"factor_benchmark_net_wealth": title, **{
        f"factor_benchmark_net_wealth_panels/{key}": value for key, value in NAMES.items()}}
    sections = "\n".join(
        f'<section><h2>{escape(label)}</h2><p><a href="{path}.svg">Editable SVG</a> · '
        f'<a href="{path}.png">High-resolution PNG</a></p><img alt="{escape(label)}" src="{path}.png"></section>'
        for path, label in names.items()
    )
    (folder / "index.html").write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{escape(title)}</title>'
        '<style>body{font-family:"Times New Roman",serif;color:#171717;max-width:1160px;margin:40px auto;padding:0 24px}'
        'img{max-width:100%;display:block}section{margin:36px 0}a{color:#3f3269}</style>'
        f'<h1>{escape(title)}</h1><p>{escape(note)}</p><p><a href="catalog.json">Source provenance</a>'
        ' · <a href="../portfolio_comparison.csv">Portfolio statistics</a></p>' + sections + '</html>', "utf-8"
    )


if __name__ == "__main__":
    plot_atlas(summarize())
