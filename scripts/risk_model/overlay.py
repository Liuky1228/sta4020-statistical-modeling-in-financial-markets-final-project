"""Independent market-risk signal and optional cash budget; no strategy returns."""
import numpy as np
import pandas as pd
from .common import *

def build_overlay():
    cal,_=metadata();dates=np.unique(np.r_[plan(),len(cal)-1]);rows=[]
    for t in dates:
        folder=OUT/f'snapshots/{cal[t].date()}';budget=read(folder/'risk_budget_feasibility.json')
        with np.load(folder/'dependence_and_margins.npz') as a:R=a['latent_correlation']
        n=len(R);average=float((R.sum()-np.trace(R))/(n*(n-1)))
        rows.append({'date':cal[t],'reference_sigma21':budget['reference_sigma21_budget'],
          'reference_unexpected_ES95':budget['reference_unexpected_ES95_budget'],'mean_latent_correlation':average})
    frame=pd.DataFrame(rows);dev=frame[frame.date.dt.year.isin([2018,2019])]
    sigma=float(dev.reference_sigma21.median());es=float(dev.reference_unexpected_ES95.median())
    lock={'sigma21_target':sigma,'unexpected_ES95_target':es,'development_years':[2018,2019],
      'rule':'min(1, development-median sigma21 / current reference sigma21, development-median ES95 / current reference ES95)',
      'return_forecasts_or_strategy_performance_used':False,'requires_cash_instrument_in_portfolio_stage':True,
      'development_period_is_not_OOS':True}
    write_json(OUT/'market_overlay_policy.json',lock)
    frame['gross_equity_cap']=np.minimum(1,np.minimum(sigma/frame.reference_sigma21,es/frame.reference_unexpected_ES95))
    heat=[]
    for _,row in frame.iterrows():
        heat.append(max(float((dev.reference_sigma21<=row.reference_sigma21).mean()),
          float((dev.reference_unexpected_ES95<=row.reference_unexpected_ES95).mean())))
    frame['market_risk_percentile']=heat;frame['market_risk_band']=np.where(frame.market_risk_percentile>.9,'high',np.where(frame.market_risk_percentile>.7,'medium','normal'))
    for row in frame.to_dict('records'):
        folder=OUT/f'snapshots/{row["date"].date()}';cap=float(row['gross_equity_cap']);b=read(folder/'risk_budget_feasibility.json')
        result={**row,'date':str(row['date'].date()),'cash_floor':1-cap,
          'overlay_sigma21_budget':cap*row['reference_sigma21'],'overlay_unexpected_ES95_budget':cap*row['reference_unexpected_ES95'],
          'feasible_reference':'gross_equity_cap times base equal-weight reference, residual cash',
          'scaled_reference_feasible':bool(b['full_universe_reference_feasible'] and 0<cap<=1),
          'actual_orders_or_NAV_created':False,'alpha_independent':True,'policy':lock}
        write_json(folder/'market_risk_overlay.json',result)
    write_frame(OUT/'evaluation/market_risk_overlay.parquet',frame)
    write_json(OUT/'overlay_complete.json',{'complete':True,'snapshots':len(frame),'policy':lock})

if __name__=='__main__':build_overlay()
