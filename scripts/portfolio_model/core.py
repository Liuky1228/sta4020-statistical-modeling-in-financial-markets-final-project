import json
from functools import lru_cache
import numpy as np
import pandas as pd
from preprocessing.core import ROOT,array,metadata,write_json,write_frame,sha256
from risk_model.common import fits,industries,fit_for_date,read,log,plan,loss_tail
OUT=ROOT/'output/portfolio_v1';CONFIG=ROOT/'config/portfolio_v1.json'
def cfg():return read(CONFIG)

class Inputs:
    def __init__(self):
        self.cal,self.symbols=metadata();self.T=len(self.cal);self.N=len(self.symbols);self.ids={s:i for i,s in enumerate(self.symbols)}
        self.arrays={};self.mu=np.full((self.T,self.N),np.nan,np.float32);self.provenance=[]
        for path in sorted((ROOT/'output/return_v1/signals').glob('signals_*.parquet')):
            f=pd.read_parquet(path);t=self.cal.get_indexer(f.decision_date);i=f.symbol.map(self.ids).to_numpy()
            if (pd.to_datetime(f.model_fit_cutoff)>=pd.to_datetime(f.decision_date)).any():raise AssertionError('Return fit reaches decision')
            if (pd.to_datetime(f.latest_training_label_end)>pd.to_datetime(f.model_fit_cutoff)).any():raise AssertionError('Unmatured return training labels')
            self.mu[t,i]=f.predicted_return_21_simple.to_numpy(np.float32)
            self.provenance.append({'path':str(path.relative_to(ROOT)),'sha256':sha256(path),'rows':len(f)})
        obs=self.a('observed');ti=np.arange(self.T,dtype=np.int32)[:,None]
        self.last_quote=np.maximum.accumulate(np.where(obs,ti,-1),axis=0).astype(np.int32)
        self.rf=np.zeros(self.T)
        f=pd.read_parquet(ROOT/'data/csi800_completion/model_inputs/risk_free_proxy_daily.parquet');pos=self.cal.get_indexer(f.trade_date);ok=pos>=0
        if (pd.to_datetime(f.loc[ok,'rate_date'])>pd.to_datetime(f.loc[ok,'previous_trading_date'])).any():raise AssertionError('Future risk-free rate')
        self.rf[pos[ok]]=f.loc[ok,'rf_proxy_return'].to_numpy(float)
        self.regular=set(int(t) for t in plan());self.events=self.event_instructions()
    def a(self,name):
        if name not in self.arrays:self.arrays[name]=array(name)
        return self.arrays[name]
    def eligible(self,t):
        return self.a('membership')[t]&self.a('listed')[t]&self.a('status_known')[t]&self.a('can_buy')[t]&np.isfinite(self.mu[t])
    def event_instructions(self):
        f=pd.read_parquet(ROOT/'data/processed_v1/events/share_conversion_instructions.parquet')
        rows=[]
        for r in f[f.usable_conversion_instruction].to_dict('records'):
            if pd.Timestamp(r['effective_date'])<self.cal[0]:continue
            rows.append({'old':r['old_symbol'],'new':r['new_symbol'],'effective':str(pd.Timestamp(r['effective_date']).date()),
              'ratio':float(r['new_shares_per_old_share']),'unlock':str(pd.Timestamp(r['new_code_first_trading_date']).date()) if pd.notna(r['new_code_first_trading_date']) else None,
              'source':r['official_source_url'] or r['source'],'use_as_predictor':False})
        # Public notices supplement missing final share conversions. These govern ledger settlement only.
        rows.extend([
          {'old':'000540.XSHE','new':'000540.XSHE','external_label':'400174.OTC','effective':'2023-06-30','ratio':1.,'unlock':None,
           'external_unquoted':True,'source':'https://static.cninfo.com.cn/finalpage/2023-07-07/1217260200.PDF',
           'valuation':'last observable predecessor value, no assumed liquidation; zero-value sensitivity separately reported','use_as_predictor':False},
          {'old':'601989.XSHG','new':'600150.XSHG','effective':'2025-09-05','ratio':.1339,'unlock':'2025-09-16',
           'source':'https://static.cninfo.com.cn/finalpage/2025-09-04/1224636691.PDF','unlock_source':'https://static.cninfo.com.cn/finalpage/2025-09-12/1224653315.PDF','use_as_predictor':False},
          {'old':'601198.XSHG','new':'601995.XSHG','effective':'2026-10-19','ratio':.4376,'unlock':'2026-10-29',
           'source':'https://static.cninfo.com.cn/finalpage/2026-10-16/1225606336.PDF','unlock_source':'https://static.cninfo.com.cn/finalpage/2026-10-27/1225627350.PDF','use_as_predictor':False},
          {'old':'601059.XSHG','new':'601995.XSHG','effective':'2026-10-19','ratio':.5210,'unlock':'2026-10-29',
           'source':'https://static.cninfo.com.cn/finalpage/2026-10-16/1225606336.PDF','unlock_source':'https://static.cninfo.com.cn/finalpage/2026-10-27/1225627350.PDF','use_as_predictor':False}])
        for row in rows:
            if row['old']=='600837.XSHG':row['unlock']='2025-03-17';row['unlock_source']='https://static.cninfo.com.cn/finalpage/2025-03-14/1222789432.PDF'
            if row['old']=='300114.XSHE':row['unlock']='2025-02-17';row['source']='https://disc.static.szse.cn/disc/disk03/finalpage/2025-02-15/cedb693a-f5ee-4463-9682-ea33d406b569.PDF'
        write_json(OUT/'inputs/conversion_instructions.json',rows)
        return rows

def calibrate_alpha(data):
    path=OUT/'alpha_calibration.json'
    if path.exists():return read(path)
    end=data.cal.searchsorted(pd.Timestamp('2019-12-31'));numerator=0.;denominator=0.;rows=0;dates=0
    C=data.a('adjusted_close')
    for t in range(data.cal.searchsorted(pd.Timestamp('2018-01-01')),end-21):
        if t+22>end:continue
        ok=data.eligible(t)&np.isfinite(C[t+1])&np.isfinite(C[t+22])&(C[t+1]>0)
        if ok.sum()<30:continue
        mu=data.mu[t,ok].astype(float);y=C[t+22,ok]/C[t+1,ok]-1
        x=mu-mu.mean();y=y-y.mean();numerator+=float(np.mean(x*y));denominator+=float(np.mean(x*x));rows+=int(ok.sum());dates+=1
    slope=max(0,float(numerator/denominator));result={'slope':slope,'complete_label_rows':rows,'dates':dates,
      'label_end_at_or_before':'2019-12-31','method':'date-balanced cross-sectional no-intercept slope, floored at zero',
      'config_sha256':sha256(CONFIG),'test_labels_used':False}
    write_json(path,result);return result

