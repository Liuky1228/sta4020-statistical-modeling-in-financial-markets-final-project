"""Forty causal features; NaNs and packed missing masks remain explicit."""
import warnings
import numpy as np
import pandas as pd
from .core import ROOT,OUT,FEATURES,config,metadata,array,save_array,rolling_mean,rolling_std,rolling_sum,min_periods,consecutive_count,packed_missing,write_frame,write_json,log,one_day_and_gap_returns

def momentum(c,n):
    out=np.full(c.shape,np.nan)
    out[n:]=np.log(c[n:]/c[:-n])
    return out

def rolling_drawdown(c,n,ratio=.8,chunk=32):
    out=np.full(c.shape,np.nan)
    for lo in range(0,c.shape[1],chunk):
        hi=min(c.shape[1],lo+chunk)
        window=np.lib.stride_tricks.sliding_window_view(c[:,lo:hi],n,axis=0)
        good=np.isfinite(window)
        peaks=np.maximum.accumulate(np.where(good,window,-np.inf),axis=-1)
        with np.errstate(invalid='ignore',divide='ignore'),warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            dd=np.nanmin(np.where(good,window/peaks-1,np.nan),axis=-1)
        dd[good.sum(axis=-1)<min_periods(n,ratio)]=np.nan
        out[n-1:,lo:hi]=dd
    return out

def average_pair_correlation(returns,pool,n=63,min_assets=20):
    out=np.full(len(returns),np.nan);counts=np.zeros(len(returns),np.int16)
    complete=rolling_sum(np.isfinite(returns).astype(float),n,n)
    for t in range(n-1,len(returns)):
        selected=pool[t]&(complete[t]==n)
        if selected.sum()<min_assets:
            continue
        w=returns[t-n+1:t+1,selected]
        scale=w.std(axis=0,ddof=1)
        w=w[:,scale>1e-12];scale=scale[scale>1e-12]
        m=len(scale);counts[t]=m
        if m<min_assets:
            continue
        z=(w-w.mean(axis=0))/scale
        out[t]=np.clip(((z.sum(axis=1)**2).sum()/(n-1)-m)/(m*(m-1)),-1,1)
    return out,counts

def build_features():
    cfg=config();calendar,symbols=metadata();T,N=len(calendar),len(symbols)
    c=np.array(array('adjusted_close'));o=array('adjusted_open');h=array('adjusted_high');l=array('adjusted_low')
    volume=array('volume');amount=array('amount');obs=array('observed');listed=array('listed')
    core=array('core_present');membership=array('membership')
    r,gap,interval=one_day_and_gap_returns(c,obs)
    save_array('log_return_one_day',r);save_array('gap_log_return',gap);save_array('return_interval_sessions',interval)
    simple=np.expm1(r)
    ratio=cfg['rolling_minimum_observation_fraction']
    features=[]
    def add(a):
        value=np.asarray(a,dtype=np.float32)
        value[~np.isfinite(value)]=np.nan
        features.append(value)
    add(r)
    for n in [5,10,21,63,126]:add(momentum(c,n))
    stock_vol={}
    for n in [5,21,63,126]:
        v=rolling_std(r,n,ratio);add(v)
        if n==21:stock_vol[21]=v
    add(np.sqrt(rolling_mean(np.minimum(r,0)**2,21,ratio)))
    for n in [5,21,63]:add(c/rolling_mean(c,n,ratio)-1)
    add(np.log(c/o));add(np.log(h/l))
    previous=np.full(c.shape,np.nan);previous[1:]=c[:-1]
    add(rolling_mean(np.abs(np.log(o/previous)),21,ratio))
    vm=rolling_mean(volume,21,ratio);qm=rolling_mean(amount,21,ratio)
    add(volume/vm-1);add(amount/qm-1);add(rolling_mean(volume,5,ratio)/vm-1)
    with np.errstate(divide='ignore',invalid='ignore'):
        logv=np.where(volume>0,np.log(volume),np.nan)
    add(rolling_std(logv,21,ratio))
    add(rolling_mean(np.where(amount>0,np.abs(simple)/amount,np.nan),21,ratio))
    add(rolling_drawdown(c,21,ratio));add(rolling_drawdown(c,63,ratio))
    benchmark=pd.read_parquet(ROOT/'data/csi800_completion/model_inputs/benchmark_total_return_indices.parquet')
    b=benchmark[benchmark.order_book_id.eq(cfg['market_proxy'])].set_index('date').close.reindex(calendar).to_numpy(float)
    assert np.isfinite(b).all()
    br=np.r_[np.nan,np.log(b[1:]/b[:-1])]
    bm={n:np.r_[np.full(n,np.nan),np.log(b[n:]/b[:-n])] for n in [5,21,63]}
    add(momentum(c,21)-bm[21][:,None])
    means=rolling_mean(r,63,ratio)
    # Pair-valid moments are computed on matching dates for each stock/benchmark pair.
    both=np.isfinite(r)&np.isfinite(br[:,None])
    paired_r=np.where(both,r,np.nan);paired_b=np.where(both,br[:,None],np.nan)
    mean_r=rolling_mean(paired_r,63,ratio);mean_b=rolling_mean(paired_b,63,ratio)
    cov=rolling_mean(paired_r*paired_b,63,ratio)-mean_r*mean_b
    var_r=rolling_mean(paired_r**2,63,ratio)-mean_r**2
    var_b=rolling_mean(paired_b**2,63,ratio)-mean_b**2
    add(np.where(var_b>1e-16,cov/var_b,np.nan))
    add(np.where((var_b>1e-16)&(var_r>1e-16),cov/np.sqrt(var_b*var_r),np.nan))
    add(np.where(h>l,(c-l)/(h-l),np.nan))
    for values in [br,bm[5],bm[21],bm[63]]:
        add(np.broadcast_to(values[:,None],(T,N)))
    for n in [5,21,63]:
        add(np.broadcast_to(pd.Series(br).rolling(n,min_periods=min_periods(n,ratio)).std(ddof=1).to_numpy()[:,None],(T,N)))
    pool=membership&listed&obs
    valid=pool&np.isfinite(r)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        dispersion=np.nanstd(np.where(valid,r,np.nan),axis=1,ddof=1)
        breadth=np.sum(valid&(r>0),axis=1)/np.maximum(1,valid.sum(axis=1))
        meanvol=np.nanmean(np.where(pool,stock_vol[21],np.nan),axis=1)
        ew_simple=np.nanmean(np.where(valid,simple,np.nan),axis=1)
    small=valid.sum(axis=1)<cfg['market_minimum_cross_section']
    dispersion[small]=np.nan;breadth[small]=np.nan;ew_simple[small]=np.nan
    for values in [dispersion,breadth,meanvol]:add(np.broadcast_to(values[:,None],(T,N)))
    corr,paired_count=average_pair_correlation(r,pool,min_assets=cfg['market_minimum_cross_section'])
    add(np.broadcast_to(corr[:,None],(T,N)))
    pool_amount=np.nansum(np.where(pool,amount,np.nan),axis=1)
    pool_amount[pool.sum(axis=1)<cfg['market_minimum_cross_section']]=np.nan
    amount_state=pool_amount/pd.Series(pool_amount).rolling(21,min_periods=min_periods(21,ratio)).mean().to_numpy()-1
    add(np.broadcast_to(amount_state[:,None],(T,N)))
    assert len(features)==40
    path=OUT/'matrices/features40.npy'
    target=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(T,N,40))
    for j,a in enumerate(features):target[:,:,j]=a
    target.flush()
    valid_count=np.isfinite(target).sum(axis=2).astype(np.uint8)
    save_array('feature_valid_count',valid_count)
    row_run=consecutive_count(core&listed)
    history_count=rolling_sum(obs.astype(float),cfg['raw_history_sessions'],cfg['raw_history_sessions'])
    context_coverage=rolling_sum(valid_count.astype(float),cfg['context_sessions'],cfg['context_sessions'])/(40*cfg['context_sessions'])
    eligible=(membership&listed&obs&array('status_known')&~array('is_st')&~array('is_suspended')
      &(row_run>=cfg['raw_history_sessions'])
      &(history_count>=np.ceil(cfg['raw_history_sessions']*cfg['minimum_history_quote_fraction']))
      &(context_coverage>=cfg['minimum_context_feature_fraction'])
      &(valid_count>=np.ceil(40*cfg['minimum_origin_feature_fraction'])))
    eligible[calendar<pd.Timestamp(cfg['sample_start'])]=False
    save_array('inference_eligible',eligible)
    save_array('context_feature_coverage',context_coverage.astype(np.float32))
    save_array('equal_weight_market_log_return',np.log1p(ew_simple))
    market=pd.DataFrame({'trade_date':calendar,'market_proxy_close':b,'market_log_return':br,
      'pool_observed_count':pool.sum(axis=1),'valid_one_day_return_count':valid.sum(axis=1),
      'pair_correlation_asset_count':paired_count,'equal_weight_market_log_return':np.log1p(ew_simple),
      'pool_amount':pool_amount,'inference_eligible_count':eligible.sum(axis=1)})
    write_frame(OUT/'market_context.parquet',market)
    totals=[]
    for year in sorted(set(calendar.year)):
        ti,si=np.where(core&(calendar.year==year)[:,None])
        values=np.asarray(target[ti,si,:])
        f=pd.DataFrame(values,columns=FEATURES)
        f.insert(0,'row_id',ti.astype(np.int64)*N+si)
        f.insert(1,'symbol',np.array(symbols)[si]);f.insert(2,'trade_date',calendar[ti])
        f['missing_mask']=packed_missing(values)
        f['feature_valid_count']=valid_count[ti,si]
        f['context_feature_coverage']=context_coverage[ti,si].astype(np.float32)
        f['inference_eligible']=eligible[ti,si]
        f['in_csi800']=membership[ti,si]
        write_frame(OUT/f'features/features_{year}.parquet',f)
        totals.append({'year':int(year),'rows':len(f),'eligible':int(f.inference_eligible.sum()),'missing_fraction':float(np.isnan(values).mean())})
        log(f'40 features {year}: {len(f):,} rows; {f.inference_eligible.sum():,} inference candidates')
    write_json(OUT/'feature_metadata.json',{'feature_order':FEATURES,'market_proxy':cfg['market_proxy'],'windows_use_past_only':True,
      'missing_mask_bit_j':'bit j=1 means feature j is missing; no raw-price filling','feature_min_periods':cfg['rolling_minimum_observation_fraction'],
      'pair_correlation_rule':cfg['mean_pair_correlation'],'annual':totals})
