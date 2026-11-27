"""Check saved forecasts against causal FFT evaluation on real input windows."""
import sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/analysis'))
from fit_linear_history import FFTDesign,read,OUT
from preprocessing.core import array,metadata,write_json
from return_model.common import prior16
import numpy as np
import pandas as pd
import torch

parser=argparse.ArgumentParser();parser.add_argument('--available-only',action='store_true');args=parser.parse_args()
cal,symbols=metadata();raw=array('features40');rawp=np.load(ROOT/'output/return_v1/priors/raw8.npy',mmap_mode='r').reshape(-1,8)
res=read(ROOT/'output/return_v1/priors/manifest.json')['residual_scales'];records=[]
for selected,subdir in [('locked_selection.json','predictions'),('ranking_selection.json','predictions_rank')]:
    penalty=read(OUT/selected)['lambda']
    for year in [2018,2020,2026]:
        if args.available_only and not (OUT/f'{subdir}/predictions_{year}.parquet').exists():continue
        f=pd.read_parquet(OUT/f'{subdir}/predictions_{year}.parquet')
        ids=f.symbol_index.value_counts().index[:2].to_numpy();q=f[f.symbol_index.isin(ids)].groupby('symbol_index',group_keys=False).tail(12).sort_values(['origin_index','symbol_index'])
        start=int(q.origin_index.min())-125;end=int(q.origin_index.max())+1
        scaler=read(ROOT/f'data/processed_v1/scalers/S2_{year}.json')['X'];a=np.asarray(raw[start:end,ids],dtype='float32');missing=~np.isfinite(a)
        z=np.where(missing,0,np.clip((a-np.asarray(scaler['mean'],'float32'))/np.asarray(scaler['std'],'float32'),-8,8));x=np.concatenate([z,missing.astype('float32')],2)
        mapping={s:i for i,s in enumerate(ids)};rows=(q.origin_index.to_numpy()-start)*2+q.symbol_index.map(mapping).to_numpy()
        p=prior16(rawp[q.row_id.to_numpy()],np.repeat(year,len(q)),res,read(ROOT/f'data/processed_v1/scalers/S2_{year}.json')['Y8_reference_only'])
        design=FFTDesign(len(x),2,80,rows,p,np.ones(len(q),'float32')/len(q),lambda a,b:x[:,a:b])
        with np.load(OUT/f'models/{year}/lambda_{penalty:g}/coefficients.npz') as m:theta=torch.as_tensor(m['theta'],device='cuda');scale=float(m['target_std']);intercept=float(m['intercept'])
        value=design.forward(theta).cpu().numpy()*scale+intercept
        error=float(np.max(abs(value-q.predicted_return_21_simple.to_numpy())))
        assert error<5e-6,(selected,year,error)
        boundary=int(q.origin_index.median())-start;x[boundary:]+=3
        changed=FFTDesign(len(x),2,80,rows,p,np.ones(len(q),'float32')/len(q),lambda a,b:x[:,a:b])
        after=changed.forward(theta).cpu().numpy()*scale+intercept;past=(q.origin_index.to_numpy()-start)<boundary
        causal_error=float(np.max(abs(value[past]-after[past])))
        assert causal_error<5e-6,(selected,year,causal_error)
        records.append({'selection':selected,'year':year,'checked_forecasts':len(q),'FFT_vs_saved_direct_forecast_max_error':error,
            'future_feature_perturbation_past_forecast_max_error':causal_error,'passed':True})
write_json(OUT/'real_input_forecast_validation.json',{'passed':True,'all_six_model_year_cases_checked':len(records)==6,'checks':records})
print(json.dumps(records,indent=2))
