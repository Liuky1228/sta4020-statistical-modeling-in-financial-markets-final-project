import json,os,time
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing.core import ROOT,OUT as DATA,FEATURES,array,metadata,write_json,write_frame,sha256
from preprocessing.samples import PRIOR_TARGETS
from preprocessing.splits import normalize
OUT=ROOT/'output/return_v1'
CFG_PATH=ROOT/'config/return_v1.json'

def cfg():return json.loads(CFG_PATH.read_text('utf-8'))
def read(path):return json.loads(Path(path).read_text('utf-8'))
def log(s):print(time.strftime('%H:%M:%S'),s,flush=True)
def samples():
    cols=['row_id','origin_index','symbol_index','decision_date','target_end_date','S1_label_valid','S2_label_valid','S3_label_valid','return_21_simple','return_21_log']+PRIOR_TARGETS
    return pd.concat([pd.read_parquet(p,columns=cols) for p in sorted((DATA/'samples').glob('samples_*.parquet'))],ignore_index=True)
def train_mask(f,year,stage):
    cut=pd.Timestamp(year,1,1)
    start='2010-01-01' if stage=='S1' else '2012-01-01'
    return f.decision_date.ge(start)&f.target_end_date.lt(cut)&f[f'{stage}_label_valid'].astype(bool)
def val_mask(f,year,stage):
    return f.decision_date.dt.year.eq(year)&f.target_end_date.le(pd.Timestamp(year,12,31))&f[f'{stage}_label_valid'].astype(bool)
def coordinate_normalizer(year):return read(DATA/f'scalers/S2_{year}.json')['Y8_reference_only']
def prior16(raw,years,residuals,norm):
    m=np.asarray(norm['mean']);s=np.maximum(norm['std'],cfg()['P_target_std_floor'])
    p=np.clip((raw-m)/s,-8,8)
    scale=np.asarray([residuals[str(int(y))] for y in years])
    logs=np.log(np.maximum(scale/s,1e-4))
    return np.concatenate([p,logs],axis=1).astype(np.float32)

def stage_provenance(f,mask):
    q=f.loc[mask]
    return {'count':len(q),'first_origin':str(q.decision_date.min()),'last_origin':str(q.decision_date.max()),
      'latest_label_end':str(q.target_end_date.max()),'sorted_row_ids_sha256':__import__('hashlib').sha256(np.sort(q.row_id.to_numpy(np.int64)).tobytes()).hexdigest()}
