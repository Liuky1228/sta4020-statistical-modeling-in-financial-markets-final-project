import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'data/csi800_completion'
OUT=ROOT/'data/processed_v1'
CONFIG_PATH=ROOT/'config/preprocessing_v1.json'
FEATURES=[
 'log_return_1','momentum_5','momentum_10','momentum_21','momentum_63','momentum_126',
 'volatility_5','volatility_21','volatility_63','volatility_126','downside_volatility_21',
 'ma_deviation_5','ma_deviation_21','ma_deviation_63','intraday_log_return','log_range',
 'overnight_gap_abs_21','relative_volume_21','relative_amount_21','volume_ma5_ma21',
 'log_volume_std_21','amihud_21','drawdown_21','drawdown_63','relative_momentum_21',
 'market_beta_63','market_correlation_63','close_position',
 'market_log_return_1','market_momentum_5','market_momentum_21','market_momentum_63',
 'market_volatility_5','market_volatility_21','market_volatility_63','cross_section_dispersion',
 'up_breadth','average_stock_volatility_21','average_pair_correlation_63','pool_amount_relative_21']

def config():
    return json.loads(CONFIG_PATH.read_text('utf-8'))

def log(message):
    print(time.strftime('%H:%M:%S'),message,flush=True)

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),'utf-8')

def write_frame(path,frame):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_parquet(path,index=False,compression='zstd')

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):
            h.update(b)
    return h.hexdigest()

def save_array(name,array):
    p=OUT/'matrices'/f'{name}.npy';p.parent.mkdir(parents=True,exist_ok=True)
    np.save(p,array)

def array(name,mmap=True):
    return np.load(OUT/'matrices'/f'{name}.npy',mmap_mode='r' if mmap else None)

def metadata():
    d=json.loads((OUT/'metadata.json').read_text('utf-8'))
    return pd.DatetimeIndex(d['calendar']),d['symbols']

def packed_missing(values):
    mask=np.zeros(values.shape[0],dtype=np.uint64)
    for j in range(values.shape[1]):
        mask|=(~np.isfinite(values[:,j])).astype(np.uint64)<<np.uint64(j)
    return mask

def consecutive_count(valid):
    valid=np.asarray(valid,bool)
    out=np.zeros(valid.shape,dtype=np.int32)
    for t in range(len(valid)):
        out[t]=np.where(valid[t],out[t-1]+1 if t else 1,0)
    return out

def rolling_sum(a,n,min_count=1):
    return pd.DataFrame(a).rolling(n,min_periods=min_count).sum().to_numpy()

def min_periods(n,ratio):
    return max(2,int(np.ceil(n*ratio)))

def rolling_mean(a,n,ratio=.8):
    return pd.DataFrame(a).rolling(n,min_periods=min_periods(n,ratio)).mean().to_numpy()

def rolling_std(a,n,ratio=.8):
    return pd.DataFrame(a).rolling(n,min_periods=min_periods(n,ratio)).std(ddof=1).to_numpy()

def one_day_and_gap_returns(close,observed):
    close=np.asarray(close,float);observed=np.asarray(observed,bool)&np.isfinite(close)&(close>0)
    daily=np.full(close.shape,np.nan)
    gap=np.full(close.shape,np.nan)
    interval=np.zeros(close.shape,dtype=np.int16)
    last_price=np.full(close.shape[1],np.nan);last_idx=np.full(close.shape[1],-1,dtype=np.int32)
    for t in range(len(close)):
        valid=observed[t]&np.isfinite(last_price)
        gap[t,valid]=np.log(close[t,valid]/last_price[valid])
        interval[t,valid]=t-last_idx[valid]
        one=valid&(interval[t]==1)
        daily[t,one]=gap[t,one]
        last_price[observed[t]]=close[t,observed[t]]
        last_idx[observed[t]]=t
    return daily,gap,interval

def causal_valuation(close,observed,listed):
    close=np.asarray(close,float);listed=np.asarray(listed,bool)
    observed=np.asarray(observed,bool)&np.isfinite(close)&(close>0)&listed
    marked=np.full(close.shape,np.nan);age=np.full(close.shape,-1,dtype=np.int16)
    previous=np.full(close.shape[1],np.nan);last=np.full(close.shape[1],-1,dtype=np.int32)
    for t in range(len(close)):
        previous=np.where(listed[t],previous,np.nan)
        last=np.where(listed[t],last,-1)
        previous[observed[t]]=close[t,observed[t]];last[observed[t]]=t
        marked[t]=np.where(listed[t],previous,np.nan)
        known=listed[t]&np.isfinite(previous)
        age[t,known]=t-last[known]
    return marked,age
