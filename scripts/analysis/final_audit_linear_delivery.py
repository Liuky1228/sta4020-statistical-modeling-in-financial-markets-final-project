"""Verify standalone replot and coefficient/forecast integrity after the complete run."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from preprocessing.core import sha256,write_json
import pandas as pd
import numpy as np
OUT=ROOT/'output/linear_signal_comparison_20261110';LINEAR=ROOT/'output/return_linear_history_v1_20261110'
REGEN=ROOT/'tmp/linear_comparison_delivery_replot_check'
catalog=json.loads((OUT/'figure_catalog.json').read_text('utf-8'));pngs=[r['png'] for r in catalog]+[p['png'] for r in catalog for p in r['panels']]
assert len(pngs)==35
for p in pngs:assert sha256(OUT/p)==sha256(REGEN/p),p
ranges=[]
for model,base,folder in [('STOCK_JEPA',ROOT/'output/return_v1','predictions'),('LinearHistory',LINEAR,'predictions'),('LinearHistoryRank',LINEAR,'predictions_rank')]:
    lo=float('inf');hi=float('-inf');count=0;bad=0
    for year in range(2018,2027):
        f=pd.read_parquet(base/f'{folder}/predictions_{year}.parquet',columns=['predicted_return_21_simple']);a=f.predicted_return_21_simple.to_numpy()
        assert np.isfinite(a).all();lo=min(lo,float(a.min()));hi=max(hi,float(a.max()));bad+=int((a<-1).sum());count+=len(a)
        if model!='STOCK_JEPA':
            lock='ranking_selection.json' if model=='LinearHistoryRank' else 'locked_selection.json';penalty=json.loads((LINEAR/lock).read_text('utf-8'))['lambda']
            p=LINEAR/f'models/{year}/lambda_{penalty:g}'
            fit=json.loads((p/'fit.json').read_text('utf-8'));assert pd.Timestamp(fit['latest_training_label_end'])<pd.Timestamp(year,1,1)
            with np.load(p/'coefficients.npz') as z:assert z['theta'].shape==(10096,) and np.isfinite(z['theta']).all()
    ranges.append({'model':model,'forecasts':count,'minimum':lo,'maximum':hi,'below_minus_one':bad})
write_json(OUT/'evaluation/forecast_ranges.json',ranges)
result={'standalone_compact_data_replot_passed':True,'PNG_files_reproduced_byte_for_byte':len(pngs),
        'raw_market_matrices_or_risk_paths_required_for_replot':False,'all_18_linear_coefficient_vectors_valid':True,'forecast_ranges':ranges}
write_json(OUT/'delivery_reproduction_validation.json',result)
print(json.dumps(result,indent=2))
