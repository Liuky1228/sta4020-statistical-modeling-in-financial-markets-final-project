"""Risk calibration and estimation diagnostics; no portfolio performance selection."""
import numpy as np
import pandas as pd
from scipy.stats import chi2,norm
from .common import *

def binom_ll(k,n,p):
    if n==0:return 0.
    if (p<=0 and k>0) or (p>=1 and k<n):return -np.inf
    return (k*np.log(p) if k else 0)+((n-k)*np.log1p(-p) if n-k else 0)

def coverage_tests(exceed,dates,q):
    hit=np.asarray(exceed,bool);n=len(hit);k=int(hit.sum());p=1-q
    if not n:return {'observations':0}
    uc=max(0,2*(binom_ll(k,n,k/n)-binom_ll(k,n,p)))
    # Do not link transitions across missing labels or omitted years.
    adjacent=np.diff(np.asarray(dates,int))==1;a=hit[:-1][adjacent];b=hit[1:][adjacent]
    n00=int((~a&~b).sum());n01=int((~a&b).sum());n10=int((a&~b).sum());n11=int((a&b).sum())
    n0=n00+n01;n1=n10+n11;total=n0+n1
    if total:
        p0=n01/n0 if n0 else 0;p1=n11/n1 if n1 else 0;pc=(n01+n11)/total
        ind=max(0,2*(binom_ll(n01,n0,p0)+binom_ll(n11,n1,p1)-binom_ll(n01+n11,total,pc)))
    else:ind=np.nan
    return {'observations':n,'exceedances':k,'expected_exceedance_probability':p,'exceedance_rate':k/n,
      'Kupiec_LR':uc,'Kupiec_pvalue':float(chi2.sf(uc,1)),
      'Christoffersen_ind_LR':ind,'Christoffersen_ind_pvalue':float(chi2.sf(ind,1)) if np.isfinite(ind) else None,
      'Christoffersen_CC_pvalue':float(chi2.sf(uc+ind,2)) if np.isfinite(ind) else None,'transitions':[n00,n01,n10,n11]}

def fz0(loss,var,es,q):
    """Joint FZ0 score for upper-tail losses, positive ES domain, smaller is better."""
    x=np.asarray(loss,float);v=np.asarray(var,float);e=np.asarray(es,float)
    result=np.full(x.shape,np.nan);ok=np.isfinite(x)&np.isfinite(v)&np.isfinite(e)&(e>0)
    result[ok]=(x[ok]>=v[ok])*(x[ok]-v[ok])/((1-q)*e[ok])+v[ok]/e[ok]+np.log(e[ok])-1
    return result

def joint_tail_moment_test(loss,var,es,dates,q,lag=21):
    """Approximate HAC Wald test of upper-tail VaR/ES identification moments."""
    x=np.asarray(loss,float);v=np.asarray(var,float);e=np.asarray(es,float);dates=np.asarray(dates,int)
    ok=np.isfinite(x)&np.isfinite(v)&np.isfinite(e)&(e>0);x=x[ok];v=v[ok];e=e[ok];dates=dates[ok];n=len(x)
    if n<30:return {'joint_VaR_ES_moment_n':n,'joint_VaR_ES_HAC_pvalue':None}
    hit=x>v;p=1-q
    m=np.column_stack([hit.astype(float)-p,1-v/e-hit*(x-v)/(p*e)])
    mean=m.mean(axis=0);z=m-mean;S=z.T@z/n;positions={int(a):j for j,a in enumerate(dates)}
    for k in range(1,lag+1):
        pairs=[(j,positions[int(a)-k]) for j,a in enumerate(dates) if int(a)-k in positions]
        if not pairs:continue
        right,left=np.asarray(pairs).T;gamma=z[right].T@z[left]/n
        S+=(1-k/(lag+1))*(gamma+gamma.T)
    rank=int(np.linalg.matrix_rank(S));W=float(n*mean@np.linalg.pinv(S)@mean) if rank==2 else None
    return {'joint_VaR_ES_moment_n':n,'VaR_identification_mean':float(mean[0]),'ES_identification_mean':float(mean[1]),
      'joint_VaR_ES_HAC_Wald':W,'joint_VaR_ES_HAC_pvalue':float(chi2.sf(max(W,0),2)) if W is not None else None,
      'joint_VaR_ES_HAC_lags':lag,'joint_VaR_ES_test_is_asymptotic_approximation':True}

def hac_difference(d,lag=21):
    v=np.asarray(d,float);v=v[np.isfinite(v)];n=len(v)
    if n<3:return {'n':n}
    z=v-v.mean();variance=float(z@z/n)
    for k in range(1,min(lag,n-1)+1):variance+=2*(1-k/(lag+1))*float(z[k:]@z[:-k]/n)
    se=float(np.sqrt(max(variance,0)/n));stat=float(v.mean()/se) if se>0 else None
    return {'n':n,'mean_GARCH_X_minus_GARCH':float(v.mean()),'HAC_standard_error':se,
      'HAC_lags':lag,'z':stat,'two_sided_normal_pvalue':float(2*norm.sf(abs(stat))) if stat is not None else None}

def evaluate_qlike(name):
    a=pd.read_parquet(OUT/f'evaluation/{name}_daily_QLIKE.parquet');b=pd.read_parquet(OUT/'evaluation/GARCH_daily_QLIKE.parquet')
    pair=a.merge(b,on='date',suffixes=('_X','_GARCH'));pair['delta']=pair.QLIKE_X-pair.QLIKE_GARCH
    write_frame(OUT/'evaluation/paired_daily_QLIKE.parquet',pair)
    rows=[]
    for period,years in [('validation',[2018,2019]),('primary_OOS',list(range(2020,2026))),('confirmation',[2026])]:
        use=pair[pair.date.dt.year.isin(years)];rows.append({'period':period,'QLIKE_X':float(use.QLIKE_X.mean()),
          'QLIKE_GARCH':float(use.QLIKE_GARCH.mean()),**hac_difference(use.delta,cfg()['HAC_lags'])})
    for year,f in pair.groupby(pair.date.dt.year):
        rows.append({'period':str(year),'QLIKE_X':float(f.QLIKE_X.mean()),'QLIKE_GARCH':float(f.QLIKE_GARCH.mean()),**hac_difference(f.delta)})
    write_json(OUT/'evaluation/QLIKE_summary.json',rows);return rows

def residual_diagnostics(name):
    cal,symbols=metadata();effective=np.full((len(cal),len(symbols)),np.nan,np.float32)
    parameters=[]
    for record in fits():
        with np.load(OUT/f'filtered/{name}/{record["fit_id"]}.npz') as a:
            first=int(a['first_effective']);last=int(a['last_effective']);start=int(a['start']);u=a['u'][:,first-start:last+1-start].T
        valid=array('membership')[first-1:last]&np.isfinite(array('log_return_one_day')[first:last+1])
        effective[first:last+1]=np.where(valid,u,np.nan)
        for model in (name,'GARCH'):
            p=read(OUT/f'marginal/{model}/{record["fit_id"]}.json')
            parameters.append({'fit_id':record['fit_id'],'model':model,'converged':p['converged'],'gradient_inf':p['gradient_inf'],
              'iterations':p['iterations'],'alpha_min':min(p['alpha']),'alpha_max':max(p['alpha']),
              'persistence_max':float(np.max(np.array(p['alpha'])+np.array(p['beta']))),
              **dict(zip(p['company_coefficient_order'],p['company_coefficients']))})
    rows=[]
    for j,symbol in enumerate(symbols):
        v=effective[:,j].astype(float);ok=np.isfinite(v);n=int(ok.sum())
        if n<126:continue
        row={'symbol':symbol,'observations':n,'raw_u_mean':float(v[ok].mean()),'raw_u_variance':float(v[ok].var())}
        for squared in (False,True):
            y=v*v if squared else v;ac=[];used=[]
            for lag in range(1,11):
                good=np.isfinite(y[lag:])&np.isfinite(y[:-lag]);size=int(good.sum())
                r=float(np.corrcoef(y[lag:][good],y[:-lag][good])[0,1]) if size>30 else np.nan
                ac.append(r);used.append(size)
            q=float(np.nansum(np.array(used)*np.array(ac)**2))
            prefix='squared_u' if squared else 'u';row.update({prefix+'_acf1':ac[0],prefix+'_portmanteau10_approx':q,
              prefix+'_portmanteau10_approx_pvalue':float(chi2.sf(q,10))})
        # Calendar-consecutive lag design: gaps are never compressed into adjacent observations.
        y=v*v;X=np.column_stack([np.ones(len(v)-5)]+[y[5-lag:len(v)-lag] for lag in range(1,6)]);target=y[5:]
        valid=np.isfinite(target)&np.isfinite(X).all(axis=1)
        if valid.sum()>50:
            xx=X[valid];yy=target[valid];coef=np.linalg.lstsq(xx,yy,rcond=None)[0];den=((yy-yy.mean())**2).sum()
            R2=1-((yy-xx@coef)**2).sum()/den if den>0 else 0;lm=max(0,float(valid.sum()*R2))
            row.update({'ARCH_LM5':lm,'ARCH_LM5_pvalue':float(chi2.sf(lm,5)),'ARCH_LM5_n':int(valid.sum())})
        rows.append(row)
    frame=pd.DataFrame(rows);write_frame(OUT/'evaluation/stock_residual_diagnostics.parquet',frame)
    write_frame(OUT/'evaluation/quarterly_parameter_history.parquet',pd.DataFrame(parameters))
    summary={'stocks_with_126_observations':len(frame),'median_raw_residual_mean':float(frame.raw_u_mean.median()),
      'median_raw_residual_variance':float(frame.raw_u_variance.median()),'median_squared_u_acf1':float(frame.squared_u_acf1.median()),
      'fraction_ARCH5_p_below_05_unadjusted':float(frame.ARCH_LM5_pvalue.lt(.05).mean()),
      'multiple_testing_and_parameter_estimation_adjustment':False,'portmanteau_pvalues_are_approximate_missing_pair_diagnostics':True,
      'quarterly_fits':len(parameters),'nonconverged_fits':sum(not r['converged'] for r in parameters)}
    write_json(OUT/'evaluation/residual_summary.json',summary);return summary

def evaluate_probes():
    cal,_=metadata();rows=[]
    for horizon,file in [('1day','daily_reference_probes'),('21day','holding_21day_probes')]:
        f=pd.read_parquet(OUT/f'evaluation/{file}.parquet');f['actual_raw_loss']=pd.to_numeric(f.actual_raw_loss,errors='coerce')
        f['actual_unexpected_loss']=f.actual_raw_loss+f.scenario_mean
        for model,sub in f.groupby('model'):
            for period,years in [('validation',[2018,2019]),('primary_OOS',list(range(2020,2026))),('confirmation',[2026])]:
                selected=sub[sub.decision_date.dt.year.isin(years)]
                for sample in ('all_marked_outcomes','fresh_quote_only'):
                    valid=selected[selected.actual_raw_loss.notna()].copy()
                    if sample=='fresh_quote_only':valid=valid[valid.fresh_quote_label.eq(True)]
                    dates=cal.get_indexer(pd.DatetimeIndex(valid.decision_date))
                    # Consecutive holding batches are consecutive test observations, not daily lags.
                    testdates=dates if horizon=='1day' else np.round((dates-int(plan()[0]))/21).astype(int)
                    for measure,losscolumn in [('raw','actual_raw_loss'),('unexpected','actual_unexpected_loss')]:
                        for q in cfg()['VaR_levels']:
                            var=valid[f'{measure}_VaR{int(q*100)}'].to_numpy();es=valid[f'{measure}_ES{int(q*100)}'].to_numpy();x=valid[losscolumn].to_numpy()
                            score=fz0(x,var,es,q);tests=coverage_tests(x>var,testdates,q)
                            rows.append({'horizon':horizon,'model':model,'period':period,'sample':sample,'loss_measure':measure,'VaR_level':q,
                              'forecasts':len(selected),'missing_outcomes':int(selected.actual_raw_loss.isna().sum()),
                              'immature_outcomes':int(selected.outcome_complete.eq(False).sum()),
                              'unresolved_mature_outcomes':int((selected.outcome_complete.eq(True)&selected.actual_raw_loss.isna()).sum()),
                              'outcomes_with_stale_marks':int(selected.stale_mark_weight.gt(0).sum()),
                              'FZ0_mean':float(np.nanmean(score)) if len(score) else None,'FZ0_valid_scores':int(np.isfinite(score).sum()),
                              'ES_exceedance_mean_loss_minus_forecast':float(np.mean((x-es)[x>var])) if (x>var).any() else None,
                              **tests,**joint_tail_moment_test(x,var,es,testdates,q)})
    write_json(OUT/'evaluation/VaR_ES_backtests.json',rows);write_frame(OUT/'evaluation/VaR_ES_backtests.parquet',pd.DataFrame([{k:v for k,v in r.items() if k!='transitions'} for r in rows]))
    build_label_gap_report()
    return rows

def build_label_gap_report():
    cal,symbols=metadata();events=pd.read_parquet(DATA/'events/terminal_event_queue.parquet').set_index('symbol');rows=[]
    for horizon,file in [('1day','daily_reference_probes'),('21day','holding_21day_probes')]:
        frame=pd.read_parquet(OUT/f'evaluation/{file}.parquet')
        bad=frame[frame.model.eq('GARCH_X')&frame.outcome_complete.eq(True)&frame.actual_raw_loss.isna()]
        for record in bad.to_dict('records'):
            t=int(cal.get_indexer([record['decision_date']])[0]);entry=int(cal.get_indexer([pd.Timestamp(record['entry_date'])])[0]);end=int(cal.get_indexer([pd.Timestamp(record['outcome_date'])])[0])
            folder=OUT/f'snapshots/{pd.Timestamp(record.get("snapshot_date",record["decision_date"])).date()}'
            signal=pd.read_parquet(folder/'risk_signals.parquet');idx=signal.symbol_index.to_numpy()
            if horizon=='21day':w=signal.reference_weight.to_numpy()
            else:
                good=array('listed')[t,idx]&array('observed')[t,idx]&array('status_known')[t,idx]&~array('is_st')[t,idx]&~array('is_suspended')[t,idx]
                w=good/good.sum()
            a=array('valuation_adjusted_close')[entry,idx];b=array('valuation_adjusted_close')[end,idx]
            missing=(w>0)&(~np.isfinite(a)|~np.isfinite(b)|(a<=0))
            for j in np.flatnonzero(missing):
                symbol=symbols[int(idx[j])];event=events.loc[symbol] if symbol in events.index else None
                rows.append({'horizon':horizon,'decision_date':str(cal[t].date()),'entry_date':str(cal[entry].date()),'end_date':str(cal[end].date()),
                  'symbol':symbol,'reference_weight':float(w[j]),'has_conversion_instruction':bool(event.has_conversion_instruction) if event is not None else False,
                  'successor':str(event.successor) if event is not None and pd.notna(event.successor) else None,
                  'status':'event ledger application required' if event is not None and event.has_conversion_instruction else 'terminal settlement or missing valid mark unresolved',
                  'impute_zero_payout_or_reweight_remaining_stocks':False})
    write_json(OUT/'evaluation/unresolved_probe_outcomes.json',{'affected_positions':len(rows),'positions':rows,
      'risk_fitting_blocked':False,'future_strategy_ledger_requires_resolution_if_held':True})

def audit():
    cal,_=metadata();checks=[]
    def check(label,success,detail):checks.append({'check':label,'pass':bool(success),'detail':detail})
    c=cfg();selection=read(OUT/'marginal_selection.json');joint=read(OUT/'joint_selection.json')
    check('no_return_forecast_in_selection',not selection['risk_model_selected_using_return_forecasts'] and not joint['return_forecasts_used'],'Risk validation only')
    check('config_not_changed',sha256(CONFIG)==selection['config_sha256']==joint['config_sha256'],sha256(CONFIG))
    check('dependence_config_not_changed',sha256(ROOT/'config/risk_dependence_v1.json')==joint['dependence_config_sha256'],'Constant correlation target')
    source='\n'.join((ROOT/'scripts/risk_model'/name).read_text('utf-8') for name in ['common.py','marginal.py','joint.py','stress.py','probes.py','overlay.py','portfolio_interface.py'])
    check('risk_sources_do_not_read_return_model_outputs','output/return_v1' not in source and "array('features40')" not in source,
      'Risk estimator, sampler, stress and probes have no return prediction input')
    for r in fits():
        check(r['fit_id']+'_fit_precedes_decisions',pd.Timestamp(r['fit_cutoff'])<pd.Timestamp(r['first_effective_date']),r['fit_cutoff'])
    for t in np.unique(np.r_[plan(),len(cal)-1]):
        folder=OUT/f'snapshots/{cal[t].date()}';done=read(folder/'complete.json');signals=pd.read_parquet(folder/'risk_signals.parquet')
        C=np.load(folder/'arithmetic_covariance21.npy');R=np.load(folder/'arithmetic_scenarios21.npy',mmap_mode='r')
        check(str(cal[t].date())+'_finite',np.isfinite(C).all() and np.isfinite(R).all(),'No infinite paths dropped')
        check(str(cal[t].date())+'_arithmetic_covariance',np.allclose(C,np.cov(np.asarray(R,float),rowvar=False),atol=1e-10),'Computed from arithmetic scenarios')
        check(str(cal[t].date())+'_dimensions',R.shape==(10000,len(signals)) and done['path_shape']==[22,10000,len(signals)],str(R.shape))
        cert=read(folder/'risk_budget_feasibility.json');check(str(cal[t].date())+'_reference_feasible',cert['full_universe_reference_feasible'],cert['active_stocks'])
        pressure=read(folder/'stress_complete.json');check(str(cal[t].date())+'_past_stress_only',pressure['all_historical_stress_dates_known_at_decision'],'No future crisis replay')
        history=pd.read_parquet(folder/'stress_reference_losses.parquet').historical_date.dropna()
        check(str(cal[t].date())+'_historical_dates_verified',history.le(cal[t]).all(),'Compared actual historical scenario dates with decision date')
        check(str(cal[t].date())+'_bridge_zero',bool(np.all(np.load(folder/'holding_cumulative_log_paths.npy',mmap_mode='r')[0]==0)),'Entry to holding path starts at zero')
        final=np.load(folder/'holding_cumulative_log_paths.npy',mmap_mode='r')[-1]
        check(str(cal[t].date())+'_holding_matches_arithmetic_returns',np.allclose(np.expm1(final),R,atol=2e-6,rtol=2e-6),'Bridge excluded; 21 held increments')
        check(str(cal[t].date())+'_coherent_risk_contributions',
          abs(signals.reference_ES95_contribution.sum()-cert['reference_unexpected_ES95_budget'])<1e-6 and
          abs(signals.reference_volatility_contribution.sum()-cert['reference_sigma21_budget'])<1e-8,'Euler contributions sum to reference ES and volatility')
        overlay=read(folder/'market_risk_overlay.json')
        check(str(cal[t].date())+'_market_overlay_feasible',overlay['scaled_reference_feasible'] and 0<overlay['gross_equity_cap']<=1,
          'Scaled reference and cash meet independent market risk budget')
    p=pd.read_parquet(OUT/'evaluation/quarterly_parameter_history.parquet')
    check('stationary_positive_dynamics',p.persistence_max.lt(.995).all() and p.alpha_min.gt(0).all(),'Alpha+beta<0.995')
    check('all_optimizers_converged',p.converged.all(),int((~p.converged).sum()))
    failed=[a for a in checks if not a['pass']];write_json(OUT/'audit.json',{'checks':len(checks),'passed':len(checks)-len(failed),'failed':failed,'results':checks})
    return len(checks),failed

def run_evaluation():
    name=read(OUT/'marginal_complete.json')['selected_model'];q=evaluate_qlike(name);r=residual_diagnostics(name);v=evaluate_probes();count,failed=audit()
    write_json(OUT/'evaluation_complete.json',{'complete':True,'audit_checks':count,'audit_failures':failed,'QLIKE':q,'residuals':r})
    log(f'Evaluation complete: {count} audit checks, {len(failed)} failures')

if __name__=='__main__':run_evaluation()
