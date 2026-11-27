"""POT diagnostics and finite, explicitly hypothetical stress scenarios."""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import genpareto
from .common import *

def fit_evt(state):
    record=state['record'];dest=OUT/f'EVT/{record["fit_id"]}.parquet'
    if dest.exists():return pd.read_parquet(dest)
    cal,_=metadata();cut=cal.searchsorted(pd.Timestamp(record['fit_cutoff']));days=np.arange(cut-1259,cut+1)
    u=state['u'][:,days-int(state['start'])].T.astype(float);member=array('membership')[days-1];g=array('industry_id')[days-1]
    rows=[];c=cfg()
    for industry in range(len(industries())):
        v=u[(g==industry)&member&np.isfinite(u)]
        if len(v)<100:continue
        center=float(v.mean());scale=float(v.std());loss=-(v-center)/max(scale,1e-8)
        for threshold in c['EVT_thresholds']:
            level=float(np.quantile(loss,threshold));excess=loss[loss>level]-level;n=len(excess)
            row={'fit_id':record['fit_id'],'fit_cutoff':cal[cut],'industry_id':industry,'industry_code':industries()[industry],
              'threshold_probability':threshold,'threshold_loss':level,'observations':len(loss),'exceedances':n,
              'raw_pool_mean':center,'raw_pool_std':scale,'fit_usable':n>=c['EVT_min_exceedances'],
              'observations_independent':False,'use':'diagnostic and finite stress, never main unbounded log-return margin'}
            if row['fit_usable']:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore');xi,loc,b=genpareto.fit(excess,floc=0)
                row.update({'shape_xi':float(xi),'scale_beta':float(b),'ES_finite':bool(xi<1),'variance_finite':bool(xi<.5)})
                for q in c['EVT_stress_quantiles']:
                    cond=(q-threshold)/(1-threshold);value=level+float(genpareto.ppf(cond,xi,loc=0,scale=b))
                    row[f'loss_q{str(q).replace(".","p")}']=value
                    row[f'ES_q{str(q).replace(".","p")}']=float((value+b-xi*level)/(1-xi)) if xi<1 else None
                row['fit_usable']=bool(np.isfinite(xi)&np.isfinite(b)&(b>0)&np.isfinite(row['loss_q0p999']))
            rows.append(row)
    frame=pd.DataFrame(rows);write_frame(dest,frame);return frame

def build_stress(t,name):
    from .joint import load_state,reference_weights
    cal,symbols=metadata();folder=OUT/f'snapshots/{cal[t].date()}'
    if (folder/'stress_complete.json').exists():return
    state=load_state(t,name);evt=fit_evt(state);idx=np.load(folder/'dependence_and_margins.npz')['idx'];N=len(idx)
    w=reference_weights(t,idx);g=array('industry_id')[t,idx];rel=t+1-int(state['start']);sigma=np.sqrt(state['h'][idx,rel])
    benchmark=pd.read_parquet(ROOT/'data/csi800_completion/model_inputs/benchmark_total_return_indices.parquet')
    benchmark=benchmark[benchmark.order_book_id.eq('H00906.INDX')].set_index('date').close.reindex(cal)
    m=np.log(benchmark/benchmark.shift()).to_numpy();dates=np.arange(max(1,t-251),t+1);stock=np.asarray(array('log_return_one_day')[dates][:,idx],float)
    beta=np.ones(N);count=np.zeros(N,int)
    for j in range(N):
        good=np.isfinite(stock[:,j])&np.isfinite(m[dates]);n=int(good.sum());count[j]=n
        if n>=60:
            z=m[dates][good];z=z-z.mean();y=stock[good,j];variance=z@z
            estimate=float(z@(y-y.mean())/variance) if variance>1e-12 else 1.
            beta[j]=n/(n+60)*estimate+60/(n+60)
    shock_rows=[];vectors=[]
    def add(label,values,source,**extra):
        values=np.asarray(values,float)
        if not np.isfinite(values).all():raise FloatingPointError('Invalid finite stress')
        shock_rows.append({'stress_id':label,'decision_date':cal[t],'reference_simple_return':float(values@w),
          'reference_loss':float(-values@w),'kind':source,'joint_probability_claimed':False,**extra});vectors.append(values)
    for shock in cfg()['stress_market_simple_returns']:
        add(f'market_{int(-100*shock)}pct',np.expm1(beta*np.log1p(shock)),'hypothetical market beta shock',market_return=shock)
    primary=evt[evt.threshold_probability.eq(.95)&evt.fit_usable]
    for q in cfg()['EVT_stress_quantiles']:
        tail=np.full(N,np.nan);key=f'loss_q{str(q).replace(".","p")}'
        for row in primary.to_dict('records'):tail[g==row['industry_id']]=row[key]
        fallback=float(np.nanmedian(tail)) if np.isfinite(tail).any() else 5.
        tail=np.where(np.isfinite(tail),tail,fallback)
        add(f'EVT_sector_co_shock_{q}',np.expm1(-sigma*tail),'finite simultaneous sector tail hypothesis',marginal_quantile=q)
    history=np.arange(max(int(state['start']),t-1259),t+1);worst=history[np.argsort(np.where(np.isfinite(m[history]),m[history],np.inf))[:3]]
    for day in worst:
        old=state['u'][idx,day-int(state['start'])].astype(float);known=np.isfinite(old)
        globalmedian=float(np.nanmedian(old)) if known.any() else -3.
        for industry in np.unique(g):
            local=(g==industry)&known;median=float(np.median(old[local])) if local.any() else globalmedian
            old[(g==industry)&~known]=median
        add(f'historical_standardized_{cal[day].date()}',np.expm1(sigma*old),'past standardized shock replay at current volatility',historical_date=cal[day],history_known_at_decision=bool(day<=t))
    # A finite co-crash also models dependence deterioration; liquidity haircut is explicit and hypothetical.
    signal=pd.read_parquet(folder/'risk_signals.parquet');illiquid=signal.liquidity_warning.to_numpy()
    add('market_minus10_with_illiquidity',np.maximum(-1,np.expm1(beta*np.log(.9))-.02*illiquid),'hypothetical common crash plus 2pct haircut on low ADV decile',haircut_is_estimated=False)
    np.savez_compressed(folder/'stress_stock_returns.npz',idx=idx,returns=np.asarray(vectors,np.float32),stress_ids=np.asarray([r['stress_id'] for r in shock_rows]))
    write_frame(folder/'stress_reference_losses.parquet',pd.DataFrame(shock_rows))
    write_frame(folder/'risk_only_market_betas.parquet',pd.DataFrame({'symbol':np.array(symbols)[idx],'beta':beta,'observations':count}))
    # Gap losses remain separate from one-session likelihood and finite empirical margins.
    gap=array('gap_log_return')[history][:,idx];interval=array('return_interval_sessions')[history][:,idx]
    ti,si=np.where((interval>1)&np.isfinite(gap))
    events=pd.DataFrame({'date':cal[history[ti]],'symbol':np.array(symbols)[idx[si]],'sessions':interval[ti,si],
      'gap_log_return':gap[ti,si],'gap_simple_return':np.expm1(gap[ti,si]),'used_as_one_day_innovation':False})
    write_frame(folder/'historical_gap_events.parquet',events)
    write_json(folder/'stress_complete.json',{'complete':True,'stress_count':len(vectors),'gap_event_count':len(events),
      'all_historical_stress_dates_known_at_decision':True,'finite_stress_only':True,'liquidity_cost_empirically_estimated':False})

def run_stress(available_only=False):
    cal,_=metadata();name=read(OUT/'marginal_complete.json')['selected_model']
    count=0
    schedule=np.unique(np.r_[plan(),len(cal)-1])
    for t in schedule:
        if available_only and not (OUT/f'snapshots/{cal[t].date()}/complete.json').exists():continue
        build_stress(int(t),name);count+=1
    if not available_only:write_json(OUT/'stress_complete.json',{'complete':True,'snapshot_count':count})

if __name__=='__main__':run_stress()
