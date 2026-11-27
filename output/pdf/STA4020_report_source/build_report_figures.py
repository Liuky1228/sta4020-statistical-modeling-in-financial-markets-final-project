"""Redraw the workflow and the two report figures that need new model labels."""
import hashlib
import html
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / 'output/pdf/figure_supplement_v3'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'output/.matplotlib_report'))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

sys.path.insert(0, str(ROOT / 'scripts'))
from figure_style import apply_style, polish, save_figure

PURPLE = '#52427B'
TEAL = '#246D64'
INK = '#243347'
MUTED = '#405469'
CATALOG = []


def export(fig, name, title, caption, sources, **kwargs):
    audit = save_figure(fig, DEST / name, **kwargs)
    CATALOG.append({
        'name': name, 'title': title, 'caption': caption,
        'sources': [{'path': path, 'sha256': hashlib.sha256((ROOT/path).read_bytes()).hexdigest()} for path in sources],
        'panels': [{'title': panel['panel_title'], 'path': Path(panel['prefix']).relative_to(DEST).as_posix()} for panel in audit['panels']],
        'typography': audit['font'], 'png_dpi': audit['png_dpi'],
    })
    plt.close(fig)


def workflow():
    fig, ax = plt.subplots(figsize=(10.2, 3.35))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 10.2), ylim=(0, 3.35))
    ax.axis('off')

    def card(x, y, width, height, title, lines, edge, fill):
        rect = FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0.05,rounding_size=0.12',
                              facecolor=fill, edgecolor=edge, linewidth=1.15)
        ax.add_patch(rect)
        center = x+width/2
        ax.text(center, y+height-.24, title, ha='center', va='top', fontsize=14, weight='bold', color=edge)
        ax.text(center, y+height-.58, '\n'.join(lines), ha='center', va='top', fontsize=11.4, linespacing=1.25, color=INK)

    def connect(points, color):
        if len(points) > 2:
            x, y = zip(*points[:-1])
            ax.plot(x, y, color=color, linewidth=1.1, solid_capstyle='round')
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle='-|>', mutation_scale=12,
                                    linewidth=1.1, color=color, shrinkA=0, shrinkB=0))

    ax.text(.22, 3.11, 'From market data to portfolio evaluation', fontsize=16, weight='bold', color=INK, va='center')
    ax.plot([.22, 9.98], [2.89, 2.89], color='#BAC5D0', linewidth=.75)
    card(.24, .94, 1.80, 1.39, 'Dated inputs', ['CSI 800 membership', 'Prices and trading', 'Company disclosures'], MUTED, '#F3F6F9')
    card(2.70, 1.69, 2.13, 1.00, 'Return model', ['Financial prior, then', 'deep 21-session forecast'], PURPLE, '#F3EFFA')
    card(2.70, .35, 2.13, 1.00, 'Risk model', ['Conditional volatility,', 'covariance and tail risk'], TEAL, '#EEF7F4')
    card(5.51, .94, 1.82, 1.39, 'Allocation', ['Calibrated forecasts', 'Risk limits and costs', 'Long-only weights'], INK, '#F3F6F9')
    card(7.92, .94, 2.04, 1.39, 'Execution', ['Next-close orders', 'Daily holdings and NAV', 'Benchmark comparison'], INK, '#F3F6F9')
    connect([(2.09, 1.63), (2.37, 1.63), (2.37, 2.19), (2.65, 2.19)], PURPLE)
    connect([(2.37, 1.63), (2.37, .85), (2.65, .85)], TEAL)
    connect([(4.88, 2.19), (5.17, 2.19), (5.17, 1.83), (5.46, 1.83)], PURPLE)
    connect([(4.88, .85), (5.17, .85), (5.17, 1.36), (5.46, 1.36)], TEAL)
    connect([(7.38, 1.63), (7.87, 1.63)], INK)
    export(fig, '01_workflow', 'Research workflow', 'Dated inputs feed the return and risk models. Their estimates inform constrained allocation and the execution ledger.',
           ['config/preprocessing_v1.json', 'config/return_v1.json', 'config/risk_v1.json', 'config/portfolio_v1.json'], export_panels=False)


def forecast_diagnostics():
    fig, axes = plt.subplots(2, 1, figsize=(12.2, 7.0), sharex=True, layout='constrained')
    sources = []
    phases = ['development_2018_2019', 'primary_OOS_2020_2025', 'confirmation_2026']
    methods = [('STOCK_JEPA','Deep model',PURPLE), ('linear_Ridge','Current-day ridge',TEAL), ('historical_mean','Historical mean','#777777')]
    for key, label, color in methods:
        paths = [f'output/return_v1/evaluation/{phase}_{key}_daily.parquet' for phase in phases]
        sources.extend(paths)
        data = pd.concat([pd.read_parquet(ROOT/path) for path in paths]).sort_values('decision_date')
        for ax, metric in zip(axes, ['IC','RankIC']):
            ax.plot(data.decision_date, data[metric].rolling(63,min_periods=30).mean(), color=color, lw=1.2, label=label)
    for ax, metric in zip(axes, ['IC','RankIC']):
        ax.axvspan(pd.Timestamp('2018-01-01'), pd.Timestamp('2020-01-01'), color='#F1EDF7', zorder=0)
        ax.axvline(pd.Timestamp('2026-01-01'), color=MUTED, ls=':', lw=.9)
        ax.axhline(0, color='#888888', lw=.7)
        ax.set(title=f'Trailing 63-forecast-date {metric}', ylabel=f'Mean {metric}', xlabel='Forecast date')
        ax.legend(ncol=3,loc='upper left'); polish(ax)
    export(fig, '05_rolling_IC_RankIC', 'Rolling forecast diagnostics',
           'Completed labels only. Development is shaded. The primary test covers 2020–2025. The dotted line marks the 2026 confirmation period.', sources,
           panel_context='Rolling forecast diagnostics', panel_note='Development is shaded. The primary test covers 2020–2025. The dotted line marks the 2026 confirmation period.')


def matched_wealth():
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.55), layout='constrained')
    methods = [('STOCK_JEPA','Deep model',PURPLE), ('LinearHistory','History ridge (MSE)',TEAL), ('LinearHistoryRank','History ridge (RankIC)','#936A28')]
    sources = [f'output/linear_signal_comparison_20261110/evaluation/{key}_daily_ledger.csv' for key, _, _ in methods]
    ledgers = [pd.read_csv(ROOT/path,parse_dates=['date']) for path in sources]
    periods = [(2018,2019,'Development (2018–2019)'), (2020,2025,'Primary test (2020–2025)'), (2026,2026,'Confirmation (2026)')]
    for ax, (start, end, title) in zip(axes, periods):
        for (_, label, color), ledger in zip(methods,ledgers):
            sample = ledger[ledger.date.dt.year.between(start,end)]
            opening = float(sample.nav.iloc[0]/(1+sample.net_return.iloc[0]))
            ax.plot(sample.date,sample.nav/opening,color=color,lw=1.25,label=label)
        locator = mdates.YearLocator(2) if end-start>3 else mdates.MonthLocator(bymonth=[1,7] if start!=end else [1,4,7,10])
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set(title=title,xlabel='Date',ylabel='Wealth / opening value')
        ax.legend(fontsize=9,loc='best'); polish(ax)
    export(fig, '07_separate_period_portfolio', 'Wealth under common GARCH-X risk controls',
           'Executed net wealth rebased within each period. The account resets at the start of 2020. The 2026 confirmation continues the test account.', sources,
           panel_context='Wealth under common GARCH-X risk controls', panel_note='Executed net wealth rebased within the displayed period. The test account starts in 2020 and continues into 2026.')


def write_atlas():
    (DEST/'figure_catalog.json').write_text(json.dumps(CATALOG,indent=2),encoding='utf-8')
    blocks = ['<!doctype html><meta charset="utf-8"><title>STA4020 report figures</title>',
              '<style>body{font:17px Times New Roman,serif;max-width:1000px;margin:3rem auto;color:#243347;padding:0 1rem} img{width:100%;height:auto} section{margin-bottom:3rem} a{color:#52427B}</style>',
              '<h1>STA4020 current report figure supplement</h1><p>Version 3. Revised workflow and revised forecast and strategy labels.</p>']
    for record in CATALOG:
        title, name = html.escape(record['title']), record['name']
        blocks += [f'<section><h2>{title}</h2><p>{html.escape(record["caption"])}</p>',
                   f'<img src="{name}.png" alt="{title}"><p><a href="{name}.png">PNG</a> · <a href="{name}.svg">Editable SVG</a></p>']
        for panel in record['panels']:
            path=panel['path']
            blocks.append(f'<p>{html.escape(panel["title"])} · <a href="{path}.png">PNG</a> · <a href="{path}.svg">SVG</a></p>')
        blocks.append('<details><summary>Source files</summary><ul>'+''.join(f'<li>{html.escape(source["path"])}</li>' for source in record['sources'])+'</ul></details></section>')
    (DEST/'index.html').write_text('\n'.join(blocks),encoding='utf-8')


if __name__ == '__main__':
    apply_style()
    workflow()
    forecast_diagnostics()
    matched_wealth()
    write_atlas()
