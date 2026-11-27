"""Static diagnostic figure for review and sharing."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2]/'output/risk_v1/.matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *

def make_plots():
    f=pd.read_parquet(OUT/'evaluation/daily_reference_probes.parquet')
    f=f[f.model.eq('GARCH_X')&f.decision_date.ge('2020-01-01')].sort_values('decision_date').copy()
    y=pd.to_numeric(f.actual_raw_loss,errors='coerce');v=f.raw_VaR95
    overlay=pd.read_parquet(OUT/'evaluation/market_risk_overlay.parquet');overlay=overlay[overlay.date.ge('2020-01-01')]
    q=pd.read_parquet(OUT/'evaluation/paired_daily_QLIKE.parquet');annual=q.groupby(q.date.dt.year).delta.mean()
    from figure_style import apply_style,save_figure
    apply_style()
    fig,ax=plt.subplots(4,1,figsize=(12,12),layout='constrained')
    ax[0].plot(f.decision_date,100*y,color='.55',lw=.6,label='Observed marked one-day loss')
    ax[0].plot(f.decision_date,100*v,color='black',lw=1,label='Forecast 95% VaR')
    bad=y>v;ax[0].scatter(f.decision_date[bad],100*y[bad],s=7,color='#b2182b',label='VaR exceedance',zorder=3)
    ax[0].set(ylabel='Loss (%)',title='Independent equal-weight risk probe; not the alpha strategy');ax[0].legend(ncol=3,fontsize=8,loc='upper left')
    hits=pd.Series(np.where(y.notna(),bad.astype(float),np.nan),index=f.index)
    rate=hits.rolling(252,min_periods=200).mean()
    ax[1].plot(f.decision_date,100*rate,color='black');ax[1].axhline(5,ls='--',color='.5')
    ax[1].set(ylabel='Exceedance (%)',title='Trailing 252-observation 95% VaR exceedance rate; nominal 5%')
    ax[2].step(overlay.date,100*overlay.gross_equity_cap,where='post',color='black')
    ax[2].set(ylabel='Equity cap (%)',ylim=(0,105),title='Market-risk budget signal; no orders or strategy NAV generated')
    colors=['.35' if x<0 else '#b2182b' for x in annual]
    ax[3].bar(annual.index,annual.values,color=colors,width=.6);ax[3].axhline(0,color='black',lw=.7)
    ax[3].set(ylabel='QLIKE difference',xlabel='Year',title='GARCH-X minus ordinary GARCH; negative favors company features')
    for a in ax:a.grid(axis='y',color='.9',lw=.5);a.set_axisbelow(True)
    save_figure(fig,OUT/'evaluation/risk_diagnostics',panel_context='Legacy equal-weight risk probe',panel_note='Independent risk diagnostics, not the executed alpha strategy.');plt.close(fig)

if __name__=='__main__':make_plots()
