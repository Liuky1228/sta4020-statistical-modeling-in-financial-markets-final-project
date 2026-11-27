"""Decision-time eligibility, realized targets and non-overlapping execution calendar."""
import numpy as np
import pandas as pd
from .core import OUT,config,metadata,array,write_frame,write_json,log

PRIOR_TARGETS=[f'{kind}_{h}' for h in (5,21) for kind in ('R','V','M','E')]

def horizon_targets(close,observed,market,h):
    """Origin t -> buy t+1 close -> end t+h+1 close; M is log drawdown magnitude."""
    T,N=close.shape
    out=np.full((T,N,4),np.nan,dtype=np.float32)
    simple=np.full((T,N),np.nan,dtype=np.float32)
    for t in range(T-h-1):
        path=np.asarray(close[t+1:t+h+2],float)
        present=np.asarray(observed[t+1:t+h+2],bool)&np.isfinite(path)&(path>0)
        endpoints=present[0]&present[-1]
        r=np.full(N,np.nan)
        r[endpoints]=np.log(path[-1,endpoints]/path[0,endpoints])
        out[t,:,0]=r;simple[t]=np.expm1(r)
        complete=present.all(axis=0)
        if complete.any():
            logp=np.log(path[:,complete]);returns=np.diff(logp,axis=0)
            out[t,complete,1]=np.std(returns,axis=0,ddof=1)
            out[t,complete,2]=np.max(np.maximum.accumulate(logp,axis=0)-logp,axis=0)
        m=np.asarray(market[t+2:t+h+2],float)
        if np.isfinite(m).all():out[t,:,3]=r-m.sum()
    return out,simple

def build_samples():
    cfg=config();calendar,symbols=metadata();T,N=len(calendar),len(symbols)
    eligible=array('inference_eligible');C=array('adjusted_close');obs=array('observed')
    prior=[];simple=None
    for h in cfg['forecast_horizons']:
        p,s=horizon_targets(C,obs,array('equal_weight_market_log_return'),h)
        prior.append(p)
        if h==21:simple=s
    prior=np.concatenate(prior,axis=2)
    core=array('core_present');valid=array('feature_valid_count')
    yearly=[]
    for year in sorted(set(calendar.year[calendar.year>=2010])):
        ti,si=np.where(eligible&(calendar.year==year)[:,None])
        end=ti+22;complete=end<T
        target_count=np.zeros(len(ti),np.int32);future_rows=np.ones(len(ti),bool)
        for k in range(2,23):
            inside=ti+k<T;safe=np.minimum(ti+k,T-1)
            target_count+=np.where(inside,valid[safe,si],0)
            future_rows &=inside&core[safe,si]
        future_fraction=target_count/(21*40)
        priors=prior[ti,si]
        prior_ok=np.isfinite(priors).all(axis=1)
        main=simple[ti,si];log_target=prior[ti,si,4]
        def dates(indices):
            d=np.full(len(indices),np.datetime64('NaT'),dtype='datetime64[ns]')
            ok=indices<T;d[ok]=calendar.to_numpy()[indices[ok]];return d
        f=pd.DataFrame({'row_id':ti.astype(np.int64)*N+si,'symbol':np.asarray(symbols)[si],
          'symbol_index':si.astype(np.int16),'origin_index':ti.astype(np.int32),
          'decision_date':calendar[ti],'context_start_index':ti-125,'context_end_index':ti,
          'execution_index':ti+1,'execution_date':dates(ti+1),'target_first_index':ti+2,
          'target_first_date':dates(ti+2),'target_end_index':end,'target_end_date':dates(end),
          'right_censored':~complete,'return_21_simple':main,'return_21_log':log_target,
          'future_feature_fraction':future_fraction,'S1_label_valid':prior_ok,
          'S2_label_valid':prior_ok&future_rows&(future_fraction>=cfg['minimum_context_feature_fraction']),
          'S3_label_valid':np.isfinite(main)})
        for j,name in enumerate(PRIOR_TARGETS):f[name]=priors[:,j]
        write_frame(OUT/f'samples/samples_{year}.parquet',f)
        yearly.append({'year':int(year),'inference_origins':len(f),'S1':int(f.S1_label_valid.sum()),
          'S2':int(f.S2_label_valid.sum()),'S3':int(f.S3_label_valid.sum()),'right_censored':int(f.right_censored.sum())})
        log(f'samples {year}: {len(f):,} past-only origins')
    start=calendar.searchsorted(pd.Timestamp(cfg['primary_OOS_start']))
    decisions=np.arange(start,T,21);end=decisions+22
    schedule=pd.DataFrame({'decision_index':decisions,'decision_date':calendar[decisions],
      'execution_date':[calendar[t+1] if t+1<T else pd.NaT for t in decisions],
      'holding_end_date':[calendar[t+22] if t+22<T else pd.NaT for t in decisions],
      'complete_holding':end<T})
    write_frame(OUT/'execution/rebalance_schedule.parquet',schedule)
    write_json(OUT/'samples/metadata.json',{'prior_target_order':PRIOR_TARGETS,'annual':yearly,
      'M_definition':'nonnegative maximum log peak-to-trough loss, includes entry close',
      'S1_requires':'All eight realized targets finite, V/M require genuine observations throughout each holding path',
      'S2_future_target':'Training only: rows t+2 through t+22; never passed to inference',
      'S3_requires':'Genuine positive endpoint quotes; internal suspensions allowed; not an execution-feasibility label',
      'eligibility':'Past/current information only; future availability and endpoint executability never filter inference',
      'row_id':'calendar_index * number_of_symbols + symbol_index'})

def load_samples():
    return pd.concat([pd.read_parquet(p) for p in sorted((OUT/'samples').glob('samples_*.parquet'))],ignore_index=True)
