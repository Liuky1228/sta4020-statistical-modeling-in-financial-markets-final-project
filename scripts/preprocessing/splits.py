"""Annual purged selectors and training-only preprocessing statistics. No model fitting."""
import hashlib
import numpy as np
import pandas as pd
from .core import OUT,FEATURES,config,metadata,array,write_json,write_frame,log
from .samples import load_samples,PRIOR_TARGETS

def select_training(samples,start,cutoff,label):
    return (samples.decision_date.ge(pd.Timestamp(start))&samples.decision_date.le(cutoff)
      &samples.target_end_date.notna()&samples.target_end_date.le(cutoff)&samples[label].astype(bool))

def moments(chunks,names,minimum_std=1e-12):
    n=np.zeros(len(names),np.int64);mean=np.zeros(len(names));M2=np.zeros(len(names))
    for chunk in chunks:
        a=np.asarray(chunk,float).reshape(-1,len(names))
        if not len(a):continue
        finite=np.isfinite(a);count=finite.sum(axis=0)
        local=np.divide(np.where(finite,a,0).sum(axis=0),count,out=np.zeros(len(names)),where=count>0)
        ss=np.where(finite,a-local,0);ss=(ss*ss).sum(axis=0)
        combined=n+count;delta=local-mean
        M2+=ss+np.divide(delta*delta*n*count,combined,out=np.zeros(len(names)),where=combined>0)
        mean+=np.divide(delta*count,combined,out=np.zeros(len(names)),where=combined>0);n=combined
    std=np.sqrt(np.divide(M2,n,out=np.zeros(len(names)),where=n>0))
    return {'features':names,'count':n.tolist(),'mean':np.where(n>0,mean,0).tolist(),
      'std':np.maximum(std,minimum_std).tolist(),'zero_or_missing_variance':((std<minimum_std)|(n==0)).tolist(),
      'ddof':0,'fit_on':'Finite values from the selected training rows only'}

def normalize(values,scaler,clip=8):
    values=np.asarray(values,float);missing=~np.isfinite(values)
    z=np.clip((values-np.array(scaler['mean']))/np.array(scaler['std']),-clip,clip)
    return np.where(missing,0,z).astype(np.float32),missing

def matrix_chunks(matrix,mask):
    for start in range(0,len(mask),64):
        yield matrix[start:start+64][mask[start:start+64]]

def context_union(selected,shape,length=126):
    origins=np.zeros(shape,bool)
    origins[selected.origin_index.to_numpy(),selected.symbol_index.to_numpy()]=True
    t=np.arange(shape[0],dtype=np.int32)[:,None]
    nearest=np.minimum.accumulate(np.where(origins,t,shape[0])[::-1],axis=0)[::-1]
    return (nearest<shape[0])&(nearest-t<length)

def selection_record(selected,cutoff):
    ids=np.sort(selected.row_id.to_numpy(np.int64))
    return {'count':len(selected),'fit_cutoff':str(cutoff.date()),
      'first_origin':str(selected.decision_date.min()),'last_origin':str(selected.decision_date.max()),
      'latest_label_end':str(selected.target_end_date.max()),
      'sorted_row_ids_sha256':hashlib.sha256(ids.tobytes()).hexdigest()}

def build_splits():
    cfg=config();calendar,symbols=metadata();T,N=len(calendar),len(symbols)
    samples=load_samples();features=array('features40');records=[]
    for year in range(2012,2027):
        cutoff=calendar[calendar.searchsorted(pd.Timestamp(f'{year}-01-01'))-1]
        s1=samples.loc[select_training(samples,cfg['S1_start'],cutoff,'S1_label_valid')]
        x=moments((features[g.origin_index.to_numpy(),g.symbol_index.to_numpy()] for _,g in s1.groupby(s1.decision_date.dt.year)),FEATURES)
        y=moments((s1[PRIOR_TARGETS].to_numpy(),),PRIOR_TARGETS)
        record={'prediction_year':year,'S1':selection_record(s1,cutoff)}
        write_json(OUT/f'scalers/S1_{year}.json',{'selection':record['S1'],'X':x,'Y8':y,
          'required_next_step':'Fit Ridge on this history, then generate held-out-year predictions and historical residual scales. Realized Y8 must never be used as inference priors.'})
        if year>=cfg['first_deep_validation_year']:
            stages={}
            for stage,label in [('S2','S2_label_valid'),('S3','S3_label_valid')]:
                selected=samples.loc[select_training(samples,cfg['S2_S3_start'],cutoff,label)]
                stages[stage]=selection_record(selected,cutoff)
                if stage=='S2':
                    mask=context_union(selected,(T,N),cfg['context_sessions'])
                    context_scaler=moments(matrix_chunks(features,mask),FEATURES)
                    prior_scaler=moments((selected[PRIOR_TARGETS].to_numpy(),),PRIOR_TARGETS)
                    write_json(OUT/f'scalers/S2_{year}.json',{'selection':stages[stage],
                      'context_unique_rows':int(mask.sum()),'X':context_scaler,'Y8_reference_only':prior_scaler,
                      'future_target_scaling':'Apply this same historical-context X scaler; do not refit on future windows',
                      'P16_scaler':'Not fitted here. Fit to historical out-of-block S1 predictions and residual scales once S1 exists.'})
                else:
                    ys=moments((selected[['return_21_simple','return_21_log']].to_numpy(),),['return_21_simple','return_21_log'])
                    write_json(OUT/f'scalers/S3_{year}.json',{'selection':stages[stage],'target_diagnostics':ys,
                      'X_scaler':f'S2_{year}.json','primary_target':cfg['primary_return_target'],
                      'loss':cfg['primary_return_loss'],'target_diagnostics_are_not_model_predictions':True})
            record.update(stages)
        records.append(record);log(f'annual training boundary/scalers {year}')
    origin_calendar=pd.DataFrame({'decision_date':calendar})
    origin_calendar['role']=np.select([calendar.year<2012,calendar.year<2018,calendar.year<2020,calendar.year<2026],
      ['S1_seed','deep_initial_training','development_validation','primary_OOS'],default='confirmation')
    origin_calendar['S1_prediction_block']=calendar.year
    origin_calendar['deep_model_prediction_block']=np.where(calendar.year>=2018,calendar.year,-1)
    write_frame(OUT/'splits/origin_calendar.parquet',origin_calendar)
    write_json(OUT/'splits/annual_manifest.json',{'protocol':cfg['transformer_protocol'],'annual':records,
      'selector':'decision_date >= stage_start AND target_end_date <= previous-year last session AND stage_label_valid',
      'embargo':'Purge all not-yet-realized labels at every fit boundary; no extra arbitrary embargo needed for causal past-only inputs',
      'OOS_updates':'Prior OOS observations may enter later annual training only after realization. Architecture and tuning rules must be fixed before OOS.',
      'missing_transform':'Featurewise training finite mean/std; clip +/-8; missing standardized value=0 AND return a separate missing mask',
      'not_original_paper_split':True,'no_models_fitted':True})

def build_risk_scalers():
    cfg=config();calendar,symbols=metadata();T,N=len(calendar),len(symbols)
    r=array('log_return_one_day');z=array('company_features6');member=array('membership')
    manifests=[]
    for year in range(2018,2027):
        for month in (1,4,7,10):
            first=calendar.searchsorted(pd.Timestamp(year,month,1))
            if first>=T:continue
            cutoff=first-1;start=max(1,cutoff-cfg['risk_parameter_lookback_sessions']+1)
            def chunks():
                for a in range(start,cutoff+1,64):
                    b=min(a+64,cutoff+1)
                    mask=member[a-1:b-1]&np.isfinite(r[a:b])
                    yield z[a-1:b-1][mask]
            scaler=moments(chunks(),cfg['company_features'])
            record={'fit_id':f'{year}Q{(month-1)//3+1}','first_effective_date':str(calendar[first].date()),
              'fit_cutoff':str(calendar[cutoff].date()),'first_outcome_date':str(calendar[start].date()),
              'last_outcome_date':str(calendar[cutoff].date()),'calendar_sessions':cutoff-start+1,
              'member_at':'outcome previous exchange session','company_information_at':'outcome previous exchange session',
              'gap_returns':'Excluded from one-day likelihood; separate gap table retained',
              'usable_one_day_returns':int((member[start-1:cutoff]&np.isfinite(r[start:cutoff+1])).sum())}
            write_json(OUT/f'scalers/risk_{record["fit_id"]}.json',{'selection':record,'X6':scaler})
            manifests.append(record)
    write_json(OUT/'splits/risk_quarterly_manifest.json',{'fits':manifests,'GARCH_X_not_yet_fitted':True,
      're_filter_requirement':'Re-filter available historical observations after each parameter refit; retain gap likelihood rules',
      'coefficient_constraint':'Company coefficients and GARCH dynamics are estimated later, not chosen by this preprocessing'})
