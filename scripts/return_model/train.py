import contextlib,gc,math,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from .common import *
from .network import Representation,Readout
from .device_data import DeviceData

def setup(seed):
    torch.manual_seed(seed);np.random.seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True

def amp():return torch.autocast('cuda',dtype=torch.bfloat16)
def load(path):return torch.load(path,map_location='cuda',weights_only=False)

@torch.no_grad()
def evaluate_S2(model,data,ids):
    model.eval();total=np.zeros(2);count=0
    for a in range(0,len(ids),cfg()['inference_batch_size']):
        b=ids[a:a+cfg()['inference_batch_size']]
        with amp():loss=model.losses(*data.batch(b,True),update_stats=False)
        total+=np.array([v.item() for v in loss])*len(b);count+=len(b)
    return {'anchor':total[0]/count,'revision':total[1]/count,'total':total.sum()/count,'samples':count}

def train_S2(year,f,data,epochs,validation=False):
    c=cfg();folder=OUT/f'models/{year}';folder.mkdir(parents=True,exist_ok=True)
    setup(c['seed']+year);rng=np.random.default_rng(c['seed']+year)
    mask=train_mask(f,year,'S2');ids=f.loc[mask,'row_id'].to_numpy(np.int64)
    valids=None
    if validation:
        valid=f.loc[val_mask(f,year,'S2'),'row_id'].to_numpy(np.int64)
        vrng=np.random.default_rng(c['seed']+10*year)
        valids=np.sort(vrng.choice(valid,min(len(valid),c['validation_S2_samples_per_year']),replace=False))
    model=Representation(c).cuda()
    oa=torch.optim.AdamW(model.anchor.parameters(),lr=c['S2_lr'],weight_decay=c['S2_weight_decay'])
    orv=torch.optim.AdamW(list(model.encoder.parameters())+list(model.revision.parameters()),lr=c['S2_lr'],weight_decay=c['S2_weight_decay'])
    trace=[];steps=min(c['max_updates_per_epoch'],math.ceil(len(ids)/c['batch_size']))
    for epoch in range(1,epochs+1):
        dest=folder/f'S2_epoch{epoch}.pt'
        if dest.exists():
            ck=load(dest)
            if ck['config_sha256']!=sha256(CFG_PATH):raise ValueError('S2 checkpoint config mismatch')
            model.load_state_dict(ck['model']);oa.load_state_dict(ck['anchor_optimizer']);orv.load_state_dict(ck['revision_optimizer'])
            rng.bit_generator.state=ck['numpy_rng'];torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
            trace.append(ck['metrics']);log(f'S2 {year} epoch {epoch} resumed');continue
        model.train();running=np.zeros(2);started=time.monotonic()
        # Deterministic random permutation without replacement within the budgeted epoch.
        chosen=rng.permutation(ids)[:steps*c['batch_size']]
        for step,a in enumerate(range(0,len(chosen),c['batch_size']),1):
            batch=chosen[a:a+c['batch_size']];oa.zero_grad(set_to_none=True);orv.zero_grad(set_to_none=True)
            with amp():la,lr=model.losses(*data.batch(batch,True));loss=la+lr
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite representation loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.anchor.parameters(),c['gradient_clip'],error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(list(model.encoder.parameters())+list(model.revision.parameters()),c['gradient_clip'],error_if_nonfinite=True)
            oa.step();orv.step();model.ema();running+=[la.item(),lr.item()]
            if step%100==0 or step==1:
                status={'stage':'S2','year':year,'epoch':epoch,'step':step,'steps':steps,'loss':(running/step).tolist(),
                  'seconds_per_step':(time.monotonic()-started)/step,'cuda_peak_GB':torch.cuda.max_memory_allocated()/1e9}
                write_json(OUT/'progress.json',status);log(str(status))
        metrics={'epoch':epoch,'train_anchor':running[0]/step,'train_revision':running[1]/step,
          'updates':step,'seconds':time.monotonic()-started}
        if valids is not None:metrics['validation']=evaluate_S2(model,data,valids)
        torch.save({'model':model.state_dict(),'anchor_optimizer':oa.state_dict(),'revision_optimizer':orv.state_dict(),
          'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),
          'config_sha256':sha256(CFG_PATH),'metrics':metrics,'training':stage_provenance(f,mask)},dest)
        trace.append(metrics);write_json(folder/'S2_trace.json',trace);log(f'S2 {year} epoch {epoch} complete: {metrics}')
    del model,oa,orv;torch.cuda.empty_cache()
    return trace

@torch.no_grad()
def encode(year,f,data,epoch):
    folder=OUT/f'encoded/{year}';folder.mkdir(parents=True,exist_ok=True)
    checkpoint=OUT/f'models/{year}/S2_epoch{epoch}.pt'
    selected=train_mask(f,year,'S3')|f.decision_date.dt.year.eq(year)
    positions=np.flatnonzero(selected).astype(np.int32);ids=f.iloc[positions].row_id.to_numpy(np.int64)
    stamp={'checkpoint_sha256':sha256(checkpoint),'config_sha256':sha256(CFG_PATH),
      'rows':len(positions),'row_ids_sha256':__import__('hashlib').sha256(ids.tobytes()).hexdigest(),
      'dtype':'float16','features':312,'future_window_used':False}
    if (folder/'manifest.json').exists() and read(folder/'manifest.json')==stamp:
        log(f'encoded cache {year} verified');return
    model=Representation().cuda();model.load_state_dict(load(checkpoint)['model']);model.eval()
    output=np.lib.format.open_memmap(folder/'descriptors.npy',mode='w+',dtype=np.float16,shape=(len(ids),312))
    np.save(folder/'sample_positions.npy',positions)
    batch=cfg()['inference_batch_size'];start=time.monotonic()
    for a in range(0,len(ids),batch):
        with amp():values=model.descriptors(*data.batch(ids[a:a+batch]))
        values=values.float().cpu().numpy()
        if not np.isfinite(values).all():raise FloatingPointError('Non-finite encoded readout descriptors')
        output[a:a+len(values)]=values
        if a%(batch*500)==0:
            log(f'encode {year}: {a:,}/{len(ids):,}')
            write_json(OUT/'progress.json',{'stage':'encode','year':year,'rows_complete':a,'rows_total':len(ids),'elapsed_seconds':time.monotonic()-start})
    output.flush();write_json(folder/'manifest.json',stamp)
    del model,output;torch.cuda.empty_cache()

@torch.no_grad()
def readout_predict(model,x,indices,mean,std):
    model.eval();result=np.empty(len(indices),np.float32);batch=4096
    for a in range(0,len(indices),batch):
        ii=torch.as_tensor(indices[a:a+batch],device='cuda')
        with amp():pred=model(x[ii])
        result[a:a+len(ii)]=pred.float().cpu().numpy()*std+mean
    return result

def train_S3(year,f,epochs,validation=False):
    c=cfg();setup(c['seed']+2*year);rng=np.random.default_rng(c['seed']+2*year)
    folder=OUT/f'models/{year}';cache=OUT/f'encoded/{year}'
    positions=np.load(cache/'sample_positions.npy');q=f.iloc[positions].reset_index(drop=True)
    raw=np.load(cache/'descriptors.npy',mmap_mode='r')
    x=torch.from_numpy(np.array(raw)).to(device='cuda',dtype=torch.float16)
    train=train_mask(q,year,'S3').to_numpy();val=val_mask(q,year,'S3').to_numpy() if validation else None
    label=q.return_21_simple.to_numpy(np.float32);mean=float(label[train].mean(dtype=np.float64));std=float(label[train].std(dtype=np.float64))
    std=max(std,1e-12);target=torch.tensor((label-mean)/std,device='cuda')
    train_indices=np.flatnonzero(train);days=q.origin_index.to_numpy()
    groups=[g for g in np.split(train_indices,np.flatnonzero(np.diff(days[train_indices]))+1) if len(g)]
    model=Readout().cuda();optim=torch.optim.AdamW(model.parameters(),lr=c['S3_lr'],weight_decay=c['S3_weight_decay']);trace=[]
    for epoch in range(1,epochs+1):
        dest=folder/f'S3_epoch{epoch}.pt'
        if dest.exists():
            ck=load(dest)
            if ck['config_sha256']!=sha256(CFG_PATH):raise ValueError('S3 checkpoint config mismatch')
            model.load_state_dict(ck['model']);optim.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['numpy_rng']
            torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
            trace.append(ck['metrics']);log(f'S3 {year} epoch {epoch} resumed');continue
        model.train();losses=[];started=time.monotonic()
        chosen=rng.permutation(len(groups))[:c['max_updates_per_epoch']]
        for gi in chosen:
            ii=torch.as_tensor(groups[gi],device='cuda');optim.zero_grad(set_to_none=True)
            with amp():pred=model(x[ii]);loss=nn.functional.mse_loss(pred.float(),target[ii])
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite readout MSE')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),c['gradient_clip'],error_if_nonfinite=True);optim.step();losses.append(loss.item())
        metrics={'epoch':epoch,'train_date_mean_standardized_MSE':float(np.mean(losses)),'updates':len(losses),'seconds':time.monotonic()-started}
        if validation:
            vi=np.flatnonzero(val);pred=readout_predict(model,x,vi,mean,std)
            vf=pd.DataFrame({'date':q.iloc[vi].decision_date.to_numpy(),'square_error':(pred-label[vi])**2})
            metrics['validation_arithmetic_date_mean_MSE']=float(vf.groupby('date').square_error.mean().mean())
            metrics['validation_samples']=len(vi)
        torch.save({'model':model.state_dict(),'optimizer':optim.state_dict(),'numpy_rng':rng.bit_generator.state,
          'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state(),'mean':mean,'std':std,
          'config_sha256':sha256(CFG_PATH),'training':stage_provenance(q,train),'metrics':metrics},dest)
        trace.append(metrics);write_json(folder/'S3_trace.json',trace)
        write_json(OUT/'progress.json',{'stage':'S3','year':year,**metrics});log(f'S3 {year}: {metrics}')
    del x,target,model,optim;gc.collect();torch.cuda.empty_cache()
    return trace

def predict_year(year,f,epoch):
    cache=OUT/f'encoded/{year}';positions=np.load(cache/'sample_positions.npy');q=f.iloc[positions].reset_index(drop=True)
    selected=np.flatnonzero(q.decision_date.dt.year.eq(year))
    raw=np.load(cache/'descriptors.npy',mmap_mode='r');x=torch.from_numpy(np.array(raw[selected])).to('cuda')
    model=Readout().cuda();ck=load(OUT/f'models/{year}/S3_epoch{epoch}.pt');model.load_state_dict(ck['model'])
    pred=readout_predict(model,x,np.arange(len(selected)),ck['mean'],ck['std'])
    out=q.iloc[selected][['row_id','origin_index','symbol_index','decision_date','target_end_date','S3_label_valid','return_21_simple','return_21_log']].copy()
    cal,symbols=metadata();out['symbol']=np.asarray(symbols)[out.symbol_index.to_numpy()]
    out['execution_date']=[cal[int(t)+1] if t+1<len(cal) else pd.NaT for t in out.origin_index]
    out['predicted_return_21_simple']=pred
    out['model_fit_cutoff']=cal[cal.searchsorted(pd.Timestamp(year,1,1))-1]
    out['latest_training_label_end']=pd.Timestamp(ck['training']['latest_label_end'])
    assert out.latest_training_label_end.lt(out.decision_date).all() and np.isfinite(pred).all()
    write_frame(OUT/f'predictions/predictions_{year}.parquet',out)
    del model,x;torch.cuda.empty_cache();log(f'predicted {year}: {len(out):,} rows')

def run_deep():
    if not torch.cuda.is_available():raise RuntimeError('CUDA runtime unavailable; refuse silently replacing full workflow with CPU smoke training')
    c=cfg();f=samples();lockpath=OUT/'locked_selection.json'
    write_json(OUT/'runtime.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),
      'GPU_bytes':torch.cuda.get_device_properties(0).total_memory,'seed_rule':'S2 seed4020+year, S3 seed4020+2*year','single_seed_run':True,
      'config_sha256':sha256(CFG_PATH)})
    if not lockpath.exists():
        for year in c['validation_years']:
            data=DeviceData(year);train_S2(year,f,data,c['S2_max_epochs'],True);del data;torch.cuda.empty_cache()
        scores=[]
        for epoch in range(1,c['S2_max_epochs']+1):
            v=[read(OUT/f'models/{y}/S2_trace.json')[epoch-1]['validation']['total'] for y in c['validation_years']]
            scores.append(float(np.mean(v)))
        chosen_S2=int(np.argmin(scores))+1
        write_json(OUT/'S2_development_selection.json',{'epoch':chosen_S2,'mean_validation_losses':scores,'years':c['validation_years']})
        for year in c['validation_years']:
            data=DeviceData(year);encode(year,f,data,chosen_S2);del data;torch.cuda.empty_cache()
            train_S3(year,f,c['S3_max_epochs'],True)
        s3scores=[float(np.mean([read(OUT/f'models/{y}/S3_trace.json')[e-1]['validation_arithmetic_date_mean_MSE'] for y in c['validation_years']])) for e in range(1,c['S3_max_epochs']+1)]
        lock={'S2_epochs':chosen_S2,'S3_epochs':int(np.argmin(s3scores))+1,'S2_scores':scores,'S3_scores':s3scores,
          'validation_years':c['validation_years'],'latest_validation_label_end':'2019-12-31','config_sha256':sha256(CFG_PATH),
          'OOS_metrics_used_for_selection':False,'selection_rule':c['selection_rule']}
        write_json(lockpath,lock);log(f'LOCKED selection {lock}')
    lock=read(lockpath)
    if lock['config_sha256']!=sha256(CFG_PATH):raise ValueError('Locked config changed')
    for year in c['validation_years']:predict_year(year,f,lock['S3_epochs'])
    for year in c['OOS_years']:
        if (OUT/f'predictions/predictions_{year}.parquet').exists():
            log(f'prediction {year} already complete');continue
        data=DeviceData(year);train_S2(year,f,data,lock['S2_epochs']);encode(year,f,data,lock['S2_epochs'])
        del data;gc.collect();torch.cuda.empty_cache()
        train_S3(year,f,lock['S3_epochs']);predict_year(year,f,lock['S3_epochs'])
    write_json(OUT/'deep_complete.json',{'years':c['validation_years']+c['OOS_years'],'locked_selection':lock,'complete':True})
