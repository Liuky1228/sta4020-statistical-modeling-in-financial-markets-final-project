"""Small NumPy reader; downstream Torch datasets can wrap it without changing timing."""
import json
import numpy as np
import pandas as pd
from .core import OUT,array,config
from .splits import normalize

class SampleStore:
    def __init__(self,year,mode='inference',fit_cutoff=None,stage='S3'):
        if mode not in ('inference','training'):raise ValueError('Unknown mode')
        if stage not in ('S2','S3'):raise ValueError('Unknown stage')
        if mode=='training' and fit_cutoff is None:raise ValueError('Training requires a fit cutoff')
        self.mode=mode;self.cutoff=pd.Timestamp(fit_cutoff) if fit_cutoff else None;self.stage=stage
        self.rows=pd.read_parquet(OUT/f'samples/samples_{year}.parquet')
        self.X=array('features40')
        self.clip=config()['input_clip_standard_deviations']

    def get(self,index,scaler,include_future=False):
        if include_future and (self.mode!='training' or self.stage!='S2'):
            raise ValueError('Future encoder inputs are restricted to S2 training')
        r=self.rows.iloc[index];t=int(r.origin_index);s=int(r.symbol_index)
        if self.mode=='training':
            if pd.isna(r.target_end_date) or r.target_end_date>self.cutoff or not r[f'{self.stage}_label_valid']:
                raise ValueError('Unrealized or invalid training target')
        x,mask=normalize(self.X[t-125:t+1,s],scaler,self.clip)
        item={'row_id':int(r.row_id),'decision_date':r.decision_date,'context':x,'context_missing':mask}
        if self.mode=='training':
            item['return_21_simple']=float(r.return_21_simple)
            if include_future:
                y,ymask=normalize(self.X[t+2:t+23,s],scaler,self.clip)
                item.update(future_features=y,future_missing=ymask)
        return item

def validate_prior_predictions(predictions):
    """A later S1 output must carry its provenance before it may enter S2/S3."""
    required=['row_id','decision_date','S1_fit_cutoff','S1_latest_training_label_end']+[f'P{j}' for j in range(16)]
    if not set(required)<=set(predictions):raise ValueError('Missing S1 prior values or historical fit provenance')
    if predictions.row_id.duplicated().any():raise ValueError('Duplicate prior rows')
    decision=pd.to_datetime(predictions.decision_date);cut=pd.to_datetime(predictions.S1_fit_cutoff)
    end=pd.to_datetime(predictions.S1_latest_training_label_end)
    if not (end.le(cut)&cut.lt(decision)).all():raise ValueError('S1 priors leak unrevealed targets')
    if not np.isfinite(predictions[[f'P{j}' for j in range(16)]].to_numpy()).all():raise ValueError('Missing prior values')
    return True
