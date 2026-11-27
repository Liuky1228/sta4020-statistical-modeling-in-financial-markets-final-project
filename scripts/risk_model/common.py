import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing.core import ROOT,OUT as DATA,array,metadata,write_json,write_frame,sha256
OUT=ROOT/'output/risk_v1'
CONFIG=ROOT/'config/risk_v1.json'
def cfg():return json.loads(CONFIG.read_text('utf-8'))
def read(path):return json.loads(Path(path).read_text('utf-8'))
def log(s):print(time.strftime('%H:%M:%S'),s,flush=True)
def fits():return read(DATA/'splits/risk_quarterly_manifest.json')['fits']
def industries():return read(DATA/'company/metadata.json')['industry_codes']
def tag(penalty):return 'X_'+str(penalty).replace('.','p')
def plan():
    cal,_=metadata();anchor=cal.searchsorted(pd.Timestamp('2020-01-01'))
    candidates=np.arange(anchor-21*((anchor-cal.searchsorted(pd.Timestamp('2018-01-01')))//21),len(cal),21)
    return candidates[candidates>=cal.searchsorted(pd.Timestamp('2018-01-01'))]
def fit_for_date(t):
    cal,_=metadata();pos=[cal.searchsorted(pd.Timestamp(x['first_effective_date'])) for x in fits()]
    return fits()[int(np.searchsorted(pos,t,side='right')-1)]

def loss_tail(loss,q):
    """Fractional-tail CVaR, exact empirical mass including VaR boundary ties."""
    a=np.sort(np.asarray(loss,float));n=len(a);v=float(np.quantile(a,q,method='inverted_cdf'))
    es=float(v+np.maximum(a-v,0).sum()/(n*(1-q)))
    return v,es
