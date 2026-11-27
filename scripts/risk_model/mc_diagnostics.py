"""Independent Monte Carlo batches expose high-order-moment sensitivity."""
import numpy as np
import pandas as pd
from .common import *

def make_mc_diagnostics():
    cal,_=metadata();rows=[]
    for t in np.unique(np.r_[plan(),len(cal)-1]):
        folder=OUT/f'snapshots/{cal[t].date()}';signal=pd.read_parquet(folder/'risk_signals.parquet');w=signal.reference_weight.to_numpy()
        R=np.load(folder/'arithmetic_scenarios21.npy',mmap_mode='r');p=R@w;center=p-p.mean();sigma=float(p.std(ddof=1))
        batch=np.array_split(p,10);sigmas=np.array([a.std(ddof=1) for a in batch]);ess=np.array([loss_tail(-(a-a.mean()),.95)[1] for a in batch])
        sigma_cv=float(sigmas.std(ddof=1)/max(sigmas.mean(),1e-12));es_cv=float(ess.std(ddof=1)/max(abs(ess.mean()),1e-12))
        largest=float(np.max(center*center)/max(np.sum(center*center),1e-30))
        row={'date':cal[t],'reference_sigma21':sigma,'reference_scenario_mean':float(p.mean()),
          'mean_MC_standard_error':sigma/np.sqrt(len(p)),'batch_sigma_coefficient_of_variation':sigma_cv,
          'batch_ES95_coefficient_of_variation':es_cv,'largest_single_scenario_share_of_total_variance':largest,
          'reference_return_min':float(p.min()),'reference_return_max':float(p.max()),
          'high_MC_sensitivity':bool(sigma_cv>.25 or es_cv>.25 or largest>.05),
          'thresholds_are_diagnostics_not_hypothesis_test':True}
        rows.append(row);write_json(folder/'Monte_Carlo_diagnostics.json',row)
    frame=pd.DataFrame(rows);write_frame(OUT/'evaluation/Monte_Carlo_stability.parquet',frame)
    summary={'snapshots':len(frame),'high_sensitivity_snapshots':int(frame.high_MC_sensitivity.sum()),
      'max_single_scenario_variance_share':float(frame.largest_single_scenario_share_of_total_variance.max()),
      'interpretation':'Finite empirical innovations ensure finite fixed-horizon paths, not reliable high-order moment estimation in every GARCH regime'}
    write_json(OUT/'evaluation/Monte_Carlo_summary.json',summary);return summary

def check_quality_interface():
    from .portfolio_interface import PortfolioRisk
    frame=pd.read_parquet(OUT/'evaluation/Monte_Carlo_stability.parquet');checks=[]
    for day in frame[frame.high_MC_sensitivity].date:
        risk=PortfolioRisk(str(day.date()));w=risk.signals.reference_weight.to_numpy()*risk.overlay['gross_equity_cap']
        checks.extend([{'date':str(day.date()),'test':'new_risk_blocked','pass':not risk.evaluate(w)['feasible_under_checked_constraints']},
          {'date':str(day.date()),'test':'cash_passes','pass':risk.evaluate(np.zeros_like(w))['feasible_under_checked_constraints']},
          {'date':str(day.date()),'test':'reduction_passes','pass':risk.evaluate(.5*w,current_weights=w)['feasible_under_checked_constraints']}])
    day=frame[~frame.high_MC_sensitivity].date.max();risk=PortfolioRisk(str(day.date()))
    w=risk.signals.reference_weight.to_numpy()*risk.overlay['gross_equity_cap']
    checks.append({'date':str(day.date()),'test':'reliable_reference_passes','pass':risk.evaluate(w)['feasible_under_checked_constraints']})
    result={'checks':len(checks),'passed':sum(row['pass'] for row in checks),'results':checks}
    write_json(OUT/'interface_quality_audit.json',result)
    if result['checks']!=result['passed']:raise AssertionError('Monte Carlo quality interface guard failed')
    return result

