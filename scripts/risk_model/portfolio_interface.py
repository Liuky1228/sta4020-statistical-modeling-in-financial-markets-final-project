"""Public risk interface for the later portfolio stage; no alpha predictions required."""
import numpy as np
import pandas as pd
from .common import OUT,read,loss_tail

class PortfolioRisk:
    def __init__(self,snapshot):
        self.folder=OUT/'snapshots'/str(snapshot);self.signals=pd.read_parquet(self.folder/'risk_signals.parquet')
        self.symbols=self.signals.symbol.tolist();self.covariance=np.load(self.folder/'arithmetic_covariance21.npy')
        self.scenarios=np.load(self.folder/'arithmetic_scenarios21.npy',mmap_mode='r')
        self.reference=read(self.folder/'risk_budget_feasibility.json')
        self.pressure=np.load(self.folder/'stress_stock_returns.npz')
        self.overlay=read(self.folder/'market_risk_overlay.json') if (self.folder/'market_risk_overlay.json').exists() else None
        self.mc=read(self.folder/'Monte_Carlo_diagnostics.json') if (self.folder/'Monte_Carlo_diagnostics.json').exists() else None
    def weights(self,weights):
        if isinstance(weights,dict):
            unknown=set(weights)-set(self.symbols)
            if unknown:raise ValueError(f'Stocks absent from this risk snapshot: {sorted(unknown)}')
            weights=[weights.get(s,0.) for s in self.symbols]
        w=np.asarray(weights,float)
        if w.shape!=(len(self.symbols),) or not np.isfinite(w).all():raise ValueError('Invalid portfolio weights')
        return w
    def centered_scenario_losses(self,weights):
        w=self.weights(weights);p=np.asarray(self.scenarios)@w
        return -(p-p.mean())
    def evaluate(self,weights,current_weights=None,use_market_overlay=True):
        w=self.weights(weights);p=np.asarray(self.scenarios)@w;loss=-(p-p.mean());sigma=float(np.sqrt(max(0,w@self.covariance@w)))
        var,es=loss_tail(loss,.95);rawvar,rawes=loss_tail(-p,.95)
        g=self.signals.industry_id.to_numpy();industry=np.bincount(g,weights=w,minlength=len(self.reference['industry_upper_bounds']))
        checks={'long_only':bool((w>=-1e-10).all()),'weights_plus_cash':bool(w.sum()<=1+1e-10 and w.sum()>=0),
          'stock_caps':bool((w<=self.signals.single_stock_cap.to_numpy()+1e-10).all()),
          'industry_caps':bool((industry<=np.array(self.reference['industry_upper_bounds'])+1e-10).all()),
          'volatility_budget':bool(sigma<=self.reference['reference_sigma21_budget']+1e-9),
          'ES95_budget':bool(es<=self.reference['reference_unexpected_ES95_budget']+1e-9)}
        if current_weights is not None:
            delta=w-self.weights(current_weights);allowed=self.signals.allow_new_buy.to_numpy(bool)
            checks['new_buys_have_reliable_risk_data_and_current_buy_status']=bool(((delta<=1e-10)|allowed).all())
        if use_market_overlay and self.overlay is not None:
            checks['market_gross_equity_cap']=bool(w.sum()<=self.overlay['gross_equity_cap']+1e-9)
            checks['market_volatility_budget']=bool(sigma<=self.overlay['overlay_sigma21_budget']+1e-9)
            checks['market_ES95_budget']=bool(es<=self.overlay['overlay_unexpected_ES95_budget']+1e-9)
        if self.mc is not None and self.mc['high_MC_sensitivity']:
            # Do not approve a new risk position using unstable scenario moments.
            reduction=current_weights is not None and np.all(w<=self.weights(current_weights)+1e-10)
            checks['scenario_moments_reliable_for_new_risk']=bool(np.sum(np.abs(w))<1e-12 or reduction)
        stressloss=-(self.pressure['returns']@w)
        return {'sigma21':sigma,'unexpected_VaR95':var,'unexpected_ES95':es,'raw_VaR95':rawvar,'raw_ES95':rawes,
          'risk_model_scenario_mean':float(p.mean()),'cash_weight':float(1-w.sum()),'constraints':checks,
          'feasible_under_checked_constraints':all(checks.values()),'stress_losses':dict(zip(self.pressure['stress_ids'].tolist(),stressloss.tolist())),
          'scenario_MC_high_sensitivity':self.mc['high_MC_sensitivity'] if self.mc is not None else None,
          'actual_execution_feasibility_proven':False}
    def drawdown_distribution(self,weights):
        w=self.weights(weights);paths=np.load(self.folder/'holding_cumulative_log_paths.npy',mmap_mode='r')
        peak=np.ones(paths.shape[1]);mdd=np.zeros_like(peak)
        for step in range(1,len(paths)):
            nav=1+np.expm1(paths[step].astype(float))@w;peak=np.maximum(peak,nav);mdd=np.maximum(mdd,1-nav/peak)
        return {'median_max_drawdown':float(np.median(mdd)),'p95_max_drawdown':float(np.quantile(mdd,.95)),
          'interpretation':'scenario holding-period buy-and-hold drawdown, not realized strategy drawdown'}

