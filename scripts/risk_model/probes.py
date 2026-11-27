"""Daily and holding-horizon reference risk tests. These are not strategy returns."""
import numpy as np
import pandas as pd
import torch
from .common import *
from .joint import load_state,reference_weights,observed_probe,scalar_risk

def run_probes(through_year=None):
    cal,_=metadata();name=read(OUT/'marginal_complete.json')['selected_model'];schedule=plan();rows=[]
    selection_hash=sha256(OUT/'joint_selection.json')
    torch.set_num_threads(4)
    for k,t in enumerate(schedule):
        if through_year is not None and cal[t].year>through_year:break
        folder=OUT/f'snapshots/{cal[t].date()}';dest=folder/'daily_reference_probes.parquet'
        if dest.exists():
            cached_frame=pd.read_parquet(dest)
            if 'dependence_selection_sha256' in cached_frame and cached_frame.dependence_selection_sha256.eq(selection_hash).all():
                rows.append(cached_frame);continue
        ids=np.load(folder/'dependence_and_margins.npz')['idx'];template=torch.as_tensor(np.load(folder/'daily_innovation_template.npy'),device='cuda')
        stop=int(schedule[k+1]) if k+1<len(schedule) else len(cal);local=[];cached={}
        for day in range(int(t),stop):
            rec=fit_for_date(day)['fit_id']
            for model in (name,'GARCH'):
                if (model,rec) not in cached:cached[(model,rec)]=load_state(day,model)
            w=reference_weights(day,ids);wg=torch.as_tensor(w,dtype=torch.float32,device='cuda')
            actual=observed_probe(ids,w,day,day+1)
            for model,label in ((name,'GARCH_X'),('GARCH','GARCH_control')):
                state=cached[(model,rec)];h=state['h'][ids,day+1-int(state['start'])]
                sd=torch.as_tensor(np.sqrt(h),device='cuda');p=(torch.expm1(template*sd)@wg).cpu().numpy()
                local.append({'decision_date':cal[day],'model':label,'snapshot_date':cal[t],
                  'dependence_variant':'constant_correlation',
                  'dependence_selection_sha256':selection_hash,
                  'active_stocks':int((w>0).sum()),'scenario_mean':float(p.mean()),'sigma':float(p.std(ddof=1)),
                  **{'raw_'+key:value for key,value in scalar_risk(-p).items()},
                  **{'unexpected_'+key:value for key,value in scalar_risk(-(p-p.mean())).items()},**actual})
        frame=pd.DataFrame(local);write_frame(dest,frame);rows.append(frame)
        log(f'daily reference probes {cal[t].date()} through {cal[stop-1].date()}')
        del template,cached;torch.cuda.empty_cache()
    result=pd.concat(rows,ignore_index=True)
    if through_year is not None:
        write_frame(OUT/f'validation/daily_probes_through_{through_year}.parquet',result);return
    write_frame(OUT/'evaluation/daily_reference_probes.parquet',result)
    holding=pd.concat([pd.read_parquet(OUT/f'snapshots/{cal[t].date()}/reference_21day_probe.parquet') for t in schedule],ignore_index=True)
    write_frame(OUT/'evaluation/holding_21day_probes.parquet',holding)
    write_json(OUT/'probes_complete.json',{'complete':True,'daily_forecasts':len(result),'holding_forecasts':len(holding),
      'reference_portfolio_is_alpha_strategy':False,'missing_outcomes_dropped_from_forecast_file':False})

if __name__=='__main__':run_probes()
