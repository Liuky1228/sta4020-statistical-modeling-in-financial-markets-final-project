import numpy as np
import pandas as pd
from .common import *

def ridge_fit(xchunks,alpha):
    A=None;B=None;yy=None;n=0
    for x,y in xchunks:
        a=np.column_stack([np.asarray(x,float),np.ones(len(x))]);y=np.asarray(y,float)
        if y.ndim==1:y=y[:,None]
        if A is None:A=np.zeros((a.shape[1],a.shape[1]));B=np.zeros((a.shape[1],y.shape[1]));yy=np.zeros(y.shape[1])
        A+=a.T@a;B+=a.T@y;yy+=(y*y).sum(axis=0);n+=len(a)
    penalty=np.eye(len(A))*alpha;penalty[-1,-1]=0
    beta=np.linalg.solve(A+penalty,B)
    residual_mean=(B[-1]-A[-1]@beta)/n
    variance=(yy-2*(beta*B).sum(axis=0)+(beta*(A@beta)).sum(axis=0))/n-residual_mean**2
    scales=np.sqrt(np.maximum(variance,cfg()['residual_variance_floor']))
    return beta,scales,n

def build_s1():
    f=samples();X=array('features40');calendar,symbols=metadata();T,N=len(calendar),len(symbols)
    dest=OUT/'priors';dest.mkdir(parents=True,exist_ok=True)
    raw=np.lib.format.open_memmap(dest/'raw8.npy',mode='w+',dtype=np.float32,shape=(T,N,8));raw[:]=np.nan
    residuals={};manifest=[]
    for year in range(2012,2027):
        mask=train_mask(f,year,'S1');train=f.loc[mask]
        scaler=read(DATA/f'scalers/S1_{year}.json')['X']
        def chunks():
            for a in range(0,len(train),65536):
                q=train.iloc[a:a+65536];x,_=normalize(X[q.origin_index.to_numpy(),q.symbol_index.to_numpy()],scaler)
                yield x,q[PRIOR_TARGETS].to_numpy(float)
        beta,scale,n=ridge_fit(chunks(),cfg()['ridge_alpha']);residuals[str(year)]=scale.tolist()
        pred=f[f.decision_date.dt.year.eq(year)];out=[]
        for a in range(0,len(pred),65536):
            q=pred.iloc[a:a+65536];ti=q.origin_index.to_numpy();si=q.symbol_index.to_numpy()
            x,_=normalize(X[ti,si],scaler);p=x@beta[:-1]+beta[-1];raw[ti,si]=p
            frame=q[['row_id','decision_date','target_end_date']].copy()
            for j,name in enumerate(PRIOR_TARGETS):frame[f'raw_{name}']=p[:,j]
            frame['S1_fit_cutoff']=pd.Timestamp(year,1,1)-pd.Timedelta(days=1)
            frame['S1_latest_training_label_end']=train.target_end_date.max()
            out.append(frame)
        write_frame(dest/f'raw_prior_{year}.parquet',pd.concat(out,ignore_index=True))
        np.savez(dest/f'ridge_{year}.npz',beta=beta,residual_scale=scale)
        item={'prediction_year':year,'fit_cutoff':str(pd.Timestamp(year,1,1)-pd.Timedelta(days=1)),
          'prediction_count':len(pred),'training':stage_provenance(f,mask),'residual_scale':scale.tolist()}
        assert pd.Timestamp(item['training']['latest_label_end'])<pd.Timestamp(year,1,1)
        manifest.append(item);log(f'S1 {year}: fit {n:,}, predict {len(pred):,}')
    raw.flush()
    write_json(dest/'manifest.json',{'annual':manifest,'residual_scales':residuals,'raw_prediction_units':PRIOR_TARGETS,
      'config_sha256':sha256(CFG_PATH),'historical_priors_are_out_of_year':True,
      'normalization':'Normalize these frozen raw predictions with outer deep-training-only common target moments, never refit historical priors with later outcomes.'})
