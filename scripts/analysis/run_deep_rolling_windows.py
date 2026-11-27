"""Train isolated rolling S2/S3 histories with frozen S1 and original model math."""
import os,sys,json,time,gc,shutil,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ.setdefault(name,'4')
import numpy as np
import pandas as pd
import torch
from preprocessing.core import metadata,array,FEATURES,sha256,write_json,write_frame
from preprocessing.samples import PRIOR_TARGETS
from preprocessing.splits import moments,context_union,matrix_chunks,selection_record
from return_model import common as common
from return_model import train as training
from return_model.device_data import DeviceData
from return_model.common import samples,stage_provenance

CFG=ROOT/'config/deep_window_comparison_20261110.json'
OUT=ROOT/'output/deep_window_comparison_20261110'
BASE=ROOT/'output/return_v1'
def read(p):return json.loads(Path(p).read_text('utf-8'))
def log(s):print(time.strftime('%H:%M:%S'),s,flush=True)
def window_start(year,width):return pd.Timestamp(max(2012,year-width),1,1)
def rolling_mask(f,year,stage,width):
    return f.decision_date.ge(window_start(year,width))&f.target_end_date.lt(pd.Timestamp(year,1,1))&f[f'{stage}_label_valid'].astype(bool)

class RollingData(DeviceData):
    def __init__(self,year,folder,scaler_path,train_frame):
        self.device=torch.device('cuda');self.year=year;self.calendar,self.symbols=metadata();self.N=len(self.symbols)
        self.norm=read(scaler_path)['Y8_reference_only'];self.res={k:v for k,v in read(BASE/'priors/manifest.json')['residual_scales'].items() if int(k)<=year}
        self.raw=np.load(BASE/'priors/raw8.npy',mmap_mode='r').reshape(-1,8)
        self.cutoff=self.calendar[self.calendar.searchsorted(pd.Timestamp(year,1,1))-1]
        scaler=read(scaler_path)['X'];source=array('features40');T=self.calendar.searchsorted(pd.Timestamp(year+1,1,1));N=self.N;D=40
        self.x=torch.empty((T*N,D),dtype=torch.bfloat16,device='cuda');self.missing=torch.empty((T*N,D),dtype=torch.bool,device='cuda')
        mean=np.asarray(scaler['mean'],'float32');std=np.asarray(scaler['std'],'float32')
        for a in range(0,T,64):
            b=min(a+64,T);v=np.asarray(source[a:b],dtype='float32').reshape(-1,40);missing=~np.isfinite(v);v=np.where(missing,0,np.clip((v-mean)/std,-8,8))
            self.x[a*N:b*N]=torch.from_numpy(v).to(device='cuda',dtype=torch.bfloat16);self.missing[a*N:b*N]=torch.from_numpy(missing).to('cuda')
        self.offset_context=torch.arange(-125,1,device='cuda')*N;self.offset_future=torch.arange(2,23,device='cuda')*N
        write_json(folder/f'models/{year}/P16_coordinates.json',{'outer_prediction_year':year,'common_target_normalizer':self.norm,
            'historical_block_residual_scales':self.res,'raw_prior_manifest_sha256':sha256(BASE/'priors/manifest.json'),
            'feature_scaler_sha256':sha256(scaler_path),'S1_is_fixed_expanding':True,'historical_raw_priors_refitted':False,
            'feature_rows_loaded_through':str(self.calendar[T-1]),'future_targets_allowed_through':str(self.cutoff)})
        log(f'Rolling GPU inputs ready: {year}; {torch.cuda.memory_allocated()/2**30:.2f} GiB')
    def batch(self,ids,future=False):
        if future:
            end=np.asarray(ids,dtype='int64')//self.N+22
            if not (self.calendar[end]<=self.cutoff).all():raise AssertionError('Teacher target reaches prediction-year future')
        return super().batch(ids,future)

def make_scaler(f,year,width,folder):
    path=folder/f'scalers/S2_{year}.json';planpath=folder/f'models/{year}/window_manifest.json'
    calendar,symbols=metadata();cutoff=calendar[calendar.searchsorted(pd.Timestamp(year,1,1))-1]
    masks={stage:rolling_mask(f,year,stage,width) for stage in ['S2','S3']}
    record={'prediction_year':year,'rolling_years':width,'origin_lower_bound':str(window_start(year,width).date()),
        'fit_cutoff':str(cutoff.date()),'experiment_config_sha256':sha256(CFG),'base_return_config_sha256':sha256(common.CFG_PATH),
        'S1_policy':'fixed original annual expanding priors','S2':stage_provenance(f,masks['S2']),'S3':stage_provenance(f,masks['S3'])}
    assert all(pd.Timestamp(record[s]['latest_label_end'])<=cutoff for s in ['S2','S3'])
    if planpath.exists():assert read(planpath)==record,'Existing fold contract changed'
    else:write_json(planpath,record)
    if path.exists():return path,record
    if width==8 and year<=2020:
        original=read(ROOT/f'data/processed_v1/scalers/S2_{year}.json')
        assert original['selection']['sorted_row_ids_sha256']==record['S2']['sorted_row_ids_sha256']
        write_json(path,original)
    else:
        selected=f.loc[masks['S2']];mask=context_union(selected,(len(calendar),len(symbols)),126)
        features=array('features40');x=moments(matrix_chunks(features,mask),FEATURES);p=moments((selected[PRIOR_TARGETS].to_numpy(),),PRIOR_TARGETS)
        write_json(path,{'selection':selection_record(selected,cutoff),'context_unique_rows':int(mask.sum()),'X':x,'Y8_reference_only':p,
            'fit_scope':'rolling S2 training contexts and completed historical labels only','S1_policy':'fixed expanding predictions, transformed into rolling outer coordinates'})
        del mask;gc.collect()
    write_json(folder/f'scalers/S3_{year}.json',{'selection':record['S3'],'target':'21-session arithmetic return','X_scaler':path.name,'history_years':width})
    return path,record

def export_signals(folder,year):
    p=folder/f'predictions/predictions_{year}.parquet';frame=pd.read_parquet(p)
    original=pd.read_parquet(BASE/f'predictions/predictions_{year}.parquet',columns=['row_id'])
    assert frame.row_id.equals(original.row_id)
    cols=['row_id','symbol','decision_date','execution_date','predicted_return_21_simple','model_fit_cutoff','latest_training_label_end']
    signal=frame[cols].copy();signal['forecast_horizon_sessions']=21;signal['execution_lag_sessions']=1
    assert np.isfinite(signal.predicted_return_21_simple).all() and signal.model_fit_cutoff.lt(signal.decision_date).all()
    assert signal.latest_training_label_end.le(signal.model_fit_cutoff).all()
    write_frame(folder/f'signals/signals_{year}.parquet',signal);return len(signal)

def reuse_identical(year,folder,record,scaler):
    assert record['rolling_years']==8 and year<=2020
    for stage,epoch in [('S2',1),('S3',2)]:
        src=BASE/f'models/{year}/{stage}_epoch{epoch}.pt';ck=torch.load(src,map_location='cpu',weights_only=False)
        assert ck['training']==record[stage]
        assert ck['config_sha256']==sha256(common.CFG_PATH)
        shutil.copy2(src,folder/f'models/{year}'/src.name)
        trace=BASE/f'models/{year}/{stage}_trace.json'
        if trace.exists():shutil.copy2(trace,folder/f'models/{year}'/trace.name)
        del ck
    original_scaler=read(ROOT/f'data/processed_v1/scalers/S2_{year}.json')
    assert read(scaler)['X']==original_scaler['X'] and read(scaler)['Y8_reference_only']==original_scaler['Y8_reference_only']
    (folder/'predictions').mkdir(exist_ok=True);shutil.copy2(BASE/f'predictions/predictions_{year}.parquet',folder/f'predictions/predictions_{year}.parquet')
    shutil.copy2(BASE/f'models/{year}/P16_coordinates.json',folder/f'models/{year}/P16_coordinates.json')
    write_json(folder/f'models/{year}/reused_identical_fold.json',{'reused':True,'same_S2_and_S3_row_hashes':True,'same_preprocessing':True,
        'source_prediction_sha256':sha256(BASE/f'predictions/predictions_{year}.parquet'),'reason':'rolling lower bound equals original 2012 start'})

def clear_scratch(folder,year):
    cache=folder/f'encoded/{year}';manifest=cache/'manifest.json'
    if manifest.exists():shutil.copy2(manifest,folder/f'models/{year}/encoded_training_manifest.json')
    removed=[];size=0
    for name in ['descriptors.npy','sample_positions.npy','manifest.json']:
        p=cache/name
        if p.exists():
            assert p.resolve().is_relative_to(folder.resolve()) and 'deep_window_comparison_20261110' in p.resolve().parts
            size+=p.stat().st_size;p.unlink();removed.append(name)
    write_json(folder/f'models/{year}/scratch_cleanup.json',{'removed_only_new_fold_cache':removed,'bytes':size,'original_caches_touched':False})
    return size

def prepare_snapshot():
    path=OUT/'original_input_manifest.json'
    if path.exists():return read(path)
    original=read(ROOT/'output/linear_signal_comparison_20261110/original_input_manifest.json')
    for r in original['files']:assert sha256(ROOT/r['path'])==r['sha256'],r['path']
    paths=[ROOT/'scripts/return_model/train.py',ROOT/'scripts/return_model/network.py',ROOT/'scripts/return_model/device_data.py',ROOT/'scripts/return_model/common.py']
    original['files'].extend({'path':str(p.relative_to(ROOT)),'sha256':sha256(p),'bytes':p.stat().st_size} for p in paths)
    write_json(path,original);return original

def run(width,f):
    folder=OUT/f'returns/Rolling{width}';folder.mkdir(parents=True,exist_ok=True);settings=read(CFG)
    lock={'window_years':width,'S2_epochs':1,'S3_epochs':2,'max_updates_per_epoch':1000,'S1_fixed_expanding':True,
        'experiment_config_sha256':sha256(CFG),'source_original_selection_sha256':sha256(BASE/'locked_selection.json'),'test_results_used_for_tuning':False}
    if (folder/'protocol_locked.json').exists():assert read(folder/'protocol_locked.json')==lock
    else:write_json(folder/'protocol_locked.json',lock)
    training.OUT=folder;training.train_mask=lambda frame,year,stage:rolling_mask(frame,year,stage,width)
    years=settings['development_years']+settings['primary_test_years']+[settings['confirmation_year']];annual=[]
    for year in years:
        started=time.monotonic();scaler,record=make_scaler(f,year,width,folder);done=folder/f'models/{year}/fold_complete.json'
        if done.exists():
            previous=read(done);assert previous['experiment_config_sha256']==sha256(CFG)
            assert sha256(folder/f'predictions/predictions_{year}.parquet')==previous['prediction_sha256'];annual.append(previous);log(f'Rolling{width} {year} complete, verified');continue
        log(f'BEGIN Rolling{width} {year}: origins from {record["origin_lower_bound"]}, S2={record["S2"]["count"]:,}, S3={record["S3"]["count"]:,}')
        if width==8 and year<=2020:reuse_identical(year,folder,record,scaler)
        else:
            cache=folder/f'encoded/{year}'
            if (cache/'manifest.json').exists() and not (cache/'descriptors.npy').exists():(cache/'manifest.json').unlink()
            data=RollingData(year,folder,scaler,f)
            training.train_S2(year,f,data,1,False);training.encode(year,f,data,1)
            del data;gc.collect();torch.cuda.empty_cache()
            training.train_S3(year,f,2,False);training.predict_year(year,f,2)
            for stage,epoch in [('S2',1),('S3',2)]:
                ck=torch.load(folder/f'models/{year}/{stage}_epoch{epoch}.pt',map_location='cpu',weights_only=False)
                assert ck['training']==record[stage];del ck
        count=export_signals(folder,year);gc.collect();torch.cuda.empty_cache();removed=clear_scratch(folder,year)
        item={'prediction_year':year,'rolling_years':width,'experiment_config_sha256':sha256(CFG),'prediction_rows':count,
            'prediction_sha256':sha256(folder/f'predictions/predictions_{year}.parquet'),'S2':record['S2'],'S3':record['S3'],
            'scratch_bytes_removed':removed,'elapsed_seconds':time.monotonic()-started,'reused_identical_original':width==8 and year<=2020}
        write_json(done,item);annual.append(item);log(f'COMPLETE Rolling{width} {year}: {count:,} forecasts; scratch cleared {removed/2**30:.2f} GiB')
        write_json(OUT/'progress.json',{'variant':f'Rolling{width}','completed_years':[r['prediction_year'] for r in annual],'last_completed_year':year,'new_cache_bytes_removed':sum(r['scratch_bytes_removed'] for r in annual)})
    write_json(folder/'return_complete.json',{'complete':True,'annual':annual,'experiment_config_sha256':sha256(CFG),'no_OOS_tuning':True})

def self_test():
    f=pd.DataFrame({'decision_date':pd.to_datetime(['2014-12-31','2015-01-02','2019-11-29','2019-12-02']),
        'target_end_date':pd.to_datetime(['2015-02-02','2015-02-03','2019-12-31','2020-01-02']),
        'S2_label_valid':[True]*4,'S3_label_valid':[True]*4})
    assert rolling_mask(f,2020,'S2',5).tolist()==[False,True,True,False]
    assert rolling_mask(f,2020,'S3',8).tolist()==[True,True,True,False]
    assert window_start(2018,8)==pd.Timestamp('2012-01-01')
    assert window_start(2026,8)==pd.Timestamp('2018-01-01') and window_start(2026,5)==pd.Timestamp('2021-01-01')
    changed=f.copy();changed['return_21_simple']=[0.,0.,0.,1e9]
    assert rolling_mask(changed,2020,'S3',5).equals(rolling_mask(f,2020,'S3',5))
    write_json(OUT/'window_selector_tests.json',{'passed':True,'lower_bound_enforced':True,'unmatured_labels_purged':True,
        '2012_earliest_origin_respected':True,'2026_starts_match_plan':True,'future_outcome_values_do_not_change_selector':True})
    log('Rolling selector boundary tests passed')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--windows',type=int,nargs='+',default=[8,5]);ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    OUT.mkdir(exist_ok=True);self_test()
    if args.self_test:return
    torch.set_num_threads(4);assert torch.cuda.is_available();assert set(args.windows)<=set([8,5])
    snapshot=prepare_snapshot();c=common.cfg();assert c['max_updates_per_epoch']==1000
    lock=read(BASE/'locked_selection.json');assert lock['S2_epochs']==1 and lock['S3_epochs']==2
    write_json(OUT/'fixed_protocol.json',{'config':read(CFG),'original_return_config_sha256':sha256(common.CFG_PATH),
        'original_portfolio_config_sha256':sha256(ROOT/'config/portfolio_v1.json'),'trainer_wrapper_sha256':sha256(__file__),
        'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),'epochs_not_retuned':True})
    f=samples()
    for width in args.windows:run(width,f)
    for r in snapshot['files']:assert sha256(ROOT/r['path'])==r['sha256'],r['path']
    write_json(OUT/'training_complete.json',{'windows':args.windows,'complete':True,'original_files_unchanged':len(snapshot['files'])})
    log('Requested rolling training complete')

if __name__=='__main__':main()
