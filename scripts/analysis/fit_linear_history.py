"""Full 126-day linear ridge control, with a matrix-free FFT design on CUDA."""
import os,sys,json,time,hashlib,gc,argparse,math
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
import torch
from preprocessing.core import array,metadata,sha256,write_json,write_frame
from return_model.common import prior16
from return_model.evaluate import metric_tables

CFG=ROOT/'config/linear_history_comparison_20261110.json'
OUT=ROOT/'output/return_linear_history_v1_20261110'
L=126
def log(s):print(time.strftime('%H:%M:%S'),s,flush=True)
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def setting():return read(CFG)

class FFTDesign:
    """Causal lag design: sum_l x[t-l,n,f]*beta[l,f], plus sparse-row priors."""
    def __init__(self,T,N,F,rows,prior,weights,loader,length=L):
        self.T,self.N,self.F,self.L=T,N,F,length
        self.nfft=1<<int(math.ceil(math.log2(T+length-1)))
        self.rows=torch.as_tensor(rows,device='cuda',dtype=torch.long)
        self.prior=torch.as_tensor(prior,device='cuda',dtype=torch.float32)
        self.w=torch.as_tensor(weights,device='cuda',dtype=torch.float32)
        self.dim=length*F+prior.shape[1]
        self.fft=torch.empty((N,self.nfft//2+1,F),device='cuda',dtype=torch.complex64)
        for lo in range(0,N,setting()['FFT_stock_chunk']):
            hi=min(lo+setting()['FFT_stock_chunk'],N)
            x=torch.as_tensor(loader(lo,hi),device='cuda',dtype=torch.float32).permute(1,2,0).contiguous()
            z=torch.fft.rfft(x,n=self.nfft,dim=-1)
            self.fft[lo:hi]=z.permute(0,2,1)
            del x,z
        self.precondition=torch.ones(self.dim,device='cuda')
        if F==80:self.precondition[:length*F].reshape(length,F)[:,40:]=.05
        if prior.shape[1]:self.precondition[length*F:]=((self.prior-self.w@self.prior)**2*self.w[:,None]).sum(0).clamp_min(.01)
    def forward(self,theta):
        b=theta[:self.L*self.F].reshape(self.L,self.F)
        bf=torch.fft.rfft(b,n=self.nfft,dim=0)
        pred=torch.empty((self.T,self.N),device='cuda')
        for lo in range(0,self.N,setting()['FFT_stock_chunk']):
            hi=min(lo+setting()['FFT_stock_chunk'],self.N)
            pf=(self.fft[lo:hi]*bf[None,:,:]).sum(-1)
            pred[:,lo:hi]=torch.fft.irfft(pf,n=self.nfft,dim=1)[:,:self.T].T
        y=pred.reshape(-1)[self.rows]
        if self.prior.shape[1]:y=y+self.prior@theta[self.L*self.F:]
        return y
    def adjoint(self,residual):
        grid=torch.zeros((self.T*self.N,),device='cuda');grid[self.rows]=residual
        rf=torch.fft.rfft(grid.reshape(self.T,self.N).T,n=self.nfft,dim=1)
        gradient=torch.zeros((self.nfft//2+1,self.F),device='cuda',dtype=torch.complex64)
        for lo in range(0,self.N,setting()['FFT_stock_chunk']):
            hi=min(lo+setting()['FFT_stock_chunk'],self.N)
            gradient+=(self.fft[lo:hi].conj()*rf[lo:hi,:,None]).sum(0)
        b=torch.fft.irfft(gradient,n=self.nfft,dim=0)[:self.L].reshape(-1)
        return torch.cat([b,self.prior.T@residual])
    def fit(self,y,penalty,warm=None,maxiter=None,tol=None):
        cfg=setting();maxiter=maxiter or cfg['CG_max_iterations'];tol=tol or cfg['CG_relative_tolerance']
        target=torch.as_tensor(y,device='cuda',dtype=torch.float32)
        mean=float((self.w*target).sum());std=float(torch.sqrt((self.w*(target-mean)**2).sum()).clamp_min(1e-8))
        target=(target-mean)/std
        rhs=self.adjoint(self.w*target);denom=float(torch.linalg.vector_norm(rhs))
        def A(v):
            p=self.forward(v);p-=self.w@p
            return self.adjoint(self.w*p)+penalty*v
        theta=torch.zeros(self.dim,device='cuda') if warm is None else torch.as_tensor(warm,device='cuda').clone()
        r=rhs-A(theta);z=r/(self.precondition+penalty);p=z.clone();rz=torch.dot(r.double(),z.double());trace=[];started=time.monotonic()
        for k in range(maxiter):
            ap=A(p);alpha=rz/torch.dot(p.double(),ap.double())
            theta.add_(p,alpha=float(alpha));r.add_(ap,alpha=-float(alpha))
            if (k+1)%25==0:r=rhs-A(theta)
            rel=float(torch.linalg.vector_norm(r))/max(denom,1e-20)
            if (k+1)%25==0 or rel<tol:
                trace.append({'iteration':k+1,'relative_normal_equation_residual':rel,'seconds':time.monotonic()-started})
                log(f'lambda={penalty:g} iteration={k+1} residual={rel:.3g} seconds={time.monotonic()-started:.1f}')
            if rel<tol:
                r=rhs-A(theta);rel=float(torch.linalg.vector_norm(r))/max(denom,1e-20)
                if rel<tol:break
            z=r/(self.precondition+penalty);next_rz=torch.dot(r.double(),z.double());p=z+float(next_rz/rz)*p;rz=next_rz
        else:raise RuntimeError(f'CG failed convergence at lambda={penalty}: {rel}')
        fitted=self.forward(theta);intercept=-float(self.w@fitted)
        loss=float((self.w*(fitted+intercept-target)**2).sum())
        return {'theta':theta.cpu().numpy(),'intercept':mean+std*intercept,'target_std':std,
                'relative_normal_equation_residual':rel,'iterations':k+1,'trace':trace,
                'training_date_mean_MSE':std**2*loss,'seconds':time.monotonic()-started}

def smoke_test():
    rng=np.random.default_rng(4020);T,N,F,length=37,7,3,5;x=rng.normal(size=(T,N,F)).astype('float32')
    ts=np.repeat(np.arange(length-1,T),N);ns=np.tile(np.arange(N),T-length+1);rows=ts*N+ns
    p=rng.normal(size=(len(rows),2)).astype('float32');w=np.ones(len(rows),dtype='float32')/len(rows)
    design=FFTDesign(T,N,F,rows,p,w,lambda a,b:x[:,a:b],length)
    dense=np.concatenate([np.stack([x[t-np.arange(length),n].ravel() for t,n in zip(ts,ns)]),p],1).astype('float64')
    v=rng.normal(size=design.dim).astype('float32');r=rng.normal(size=len(rows)).astype('float32')
    forward=design.forward(torch.tensor(v,device='cuda')).cpu().numpy()
    adjoint=design.adjoint(torch.tensor(r,device='cuda')).cpu().numpy()
    assert np.allclose(forward,dense@v,atol=1e-5)
    assert np.allclose(adjoint,dense.T@r,atol=2e-5)
    y=rng.normal(size=len(rows)).astype('float32');fit=design.fit(y,.1,tol=3e-6)
    m=dense.mean(0);a=dense-m;yc=y-y.mean();beta=np.linalg.solve(a.T@a/len(a)+np.eye(design.dim)*.1,a.T@yc/len(a))
    actual=fit['theta']*fit['target_std']
    assert np.allclose(actual,beta,atol=1e-5)
    before=forward[ts<20].copy();x[20:]+=100
    changed=FFTDesign(T,N,F,rows,p,w,lambda a,b:x[:,a:b],length)
    after=changed.forward(torch.tensor(v,device='cuda')).cpu().numpy()[ts<20]
    assert np.allclose(before,after,atol=2e-4)
    report={'passed':True,'causal_forward_matches_explicit_lags':True,'adjoint_matches_dense_transpose':True,
            'ridge_coefficients_match_dense_closed_form':True,'future_feature_perturbation_does_not_change_past':True}
    OUT.mkdir(exist_ok=True);write_json(OUT/'operator_validation.json',report);log(str(report))

class Experiment:
    def __init__(self):
        self.cal,self.symbols=metadata();self.N=len(self.symbols);self.X=array('features40')
        cols=['row_id','origin_index','symbol_index','decision_date','target_end_date','S3_label_valid','return_21_simple']
        self.samples=pd.concat([pd.read_parquet(p,columns=cols) for p in sorted((ROOT/'data/processed_v1/samples').glob('samples_*.parquet'))],ignore_index=True)
        self.raw=np.load(ROOT/'output/return_v1/priors/raw8.npy',mmap_mode='r').reshape(-1,8)
        self.res=read(ROOT/'output/return_v1/priors/manifest.json')['residual_scales']
    def p16(self,rows,year):
        years=self.cal.year.to_numpy()[np.asarray(rows)//self.N]
        p=prior16(self.raw[rows],years,self.res,read(ROOT/f'data/processed_v1/scalers/S2_{year}.json')['Y8_reference_only'])
        assert np.isfinite(p).all()
        return p
    def fit_year(self,year,penalties):
        completed=[OUT/f'models/{year}/lambda_{p:g}/fit.json' for p in penalties]
        if all(p.exists() for p in completed):
            assert all(read(p)['config_sha256']==sha256(CFG) for p in completed)
            log(f'All requested fits already complete for {year}');return
        cut=pd.Timestamp(year,1,1);f=self.samples
        train=f[f.decision_date.ge('2012-01-01')&f.target_end_date.lt(cut)&f.S3_label_valid].copy()
        assert train.target_end_date.max()<cut
        start=int(train.origin_index.min())-125;end=int(train.origin_index.max())+1
        scaler=read(ROOT/f'data/processed_v1/scalers/S2_{year}.json')['X']
        mean=np.asarray(scaler['mean'],dtype='float32');std=np.asarray(scaler['std'],dtype='float32')
        def loader(lo,hi):
            raw=np.asarray(self.X[start:end,lo:hi],dtype='float32');missing=~np.isfinite(raw)
            z=np.where(missing,0,np.clip((raw-mean)/std,-8,8))
            return np.concatenate([z,missing.astype('float32')],axis=2)
        counts=train.groupby('origin_index').size();weights=(1/(len(counts)*train.origin_index.map(counts))).to_numpy('float32')
        rows=(train.origin_index.to_numpy()-start)*self.N+train.symbol_index.to_numpy()
        log(f'Loading FFT design year={year} rows={len(train):,} grid={end-start}x{self.N} lambda={penalties}')
        started=time.monotonic();design=FFTDesign(end-start,self.N,80,rows,self.p16(train.row_id.to_numpy(),year),weights,loader)
        log(f'FFT ready in {time.monotonic()-started:.1f}s GPU={torch.cuda.memory_allocated()/2**30:.2f} GiB')
        provenance={'prediction_year':year,'training_rows':len(train),'first_training_origin':str(train.decision_date.min()),
            'latest_training_origin':str(train.decision_date.max()),'latest_training_label_end':str(train.target_end_date.max()),
            'model_fit_cutoff':str(cut-pd.Timedelta(days=1)),'training_row_ids_sha256':hashlib.sha256(np.sort(train.row_id.to_numpy('int64')).tobytes()).hexdigest(),
            'scaler_sha256':sha256(ROOT/f'data/processed_v1/scalers/S2_{year}.json'),'config_sha256':sha256(CFG),'implementation_sha256':sha256(__file__),
            'lag_order':'coefficient index 0 is current decision date, index 125 is oldest context date',
            'selection_or_training_uses_future_labels':False,'feature_information_after_last_training_origin_loaded':False}
        warm=None
        for penalty in sorted(penalties,reverse=True):
            folder=OUT/f'models/{year}/lambda_{penalty:g}';folder.mkdir(parents=True,exist_ok=True)
            done=folder/'fit.json'
            if done.exists():
                previous=read(done);assert previous['config_sha256']==provenance['config_sha256']
                with np.load(folder/'coefficients.npz') as a:warm=a['theta']
                log(f'Reusing completed fit {year} lambda={penalty}');continue
            fit=design.fit(train.return_21_simple.to_numpy('float32'),penalty,warm)
            warm=fit.pop('theta');np.savez(folder/'coefficients.npz',theta=warm,intercept=fit['intercept'],target_std=fit['target_std'])
            write_json(done,{**provenance,'lambda':penalty,**fit})
        del design;gc.collect();torch.cuda.empty_cache()
    def predict(self,year,penalty):
        folder=OUT/f'models/{year}/lambda_{penalty:g}';fit=read(folder/'fit.json')
        frame=pd.read_parquet(ROOT/f'output/return_v1/predictions/predictions_{year}.parquet')
        cols=['row_id','origin_index','symbol_index','decision_date','target_end_date','S3_label_valid','return_21_simple','return_21_log','symbol','execution_date']
        frame=frame[cols].copy();n=len(frame);pred=np.empty(n,dtype='float32')
        with np.load(folder/'coefficients.npz') as a:theta=torch.as_tensor(a['theta'],device='cuda');intercept=float(a['intercept']);ys=float(a['target_std'])
        scaler=read(ROOT/f'data/processed_v1/scalers/S2_{year}.json')['X'];m=np.asarray(scaler['mean'],dtype='float32');s=np.asarray(scaler['std'],dtype='float32')
        beta=theta[:126*80].reshape(126,80);offsets=np.arange(126)[None,:];bs=setting()['forecast_batch']
        for lo in range(0,n,bs):
            hi=min(n,lo+bs);q=frame.iloc[lo:hi];ti=q.origin_index.to_numpy()[:,None]-offsets;si=q.symbol_index.to_numpy()[:,None]
            raw=np.asarray(self.X[ti,si],dtype='float32');missing=~np.isfinite(raw);z=np.where(missing,0,np.clip((raw-m)/s,-8,8))
            z=torch.as_tensor(z,device='cuda');mask=torch.as_tensor(missing,device='cuda',dtype=torch.float32)
            value=(z*beta[None,:,:40]).sum((1,2))+(mask*beta[None,:,40:]).sum((1,2))
            value+=torch.as_tensor(self.p16(q.row_id.to_numpy(),year),device='cuda')@theta[126*80:]
            pred[lo:hi]=value.cpu().numpy()*ys+intercept
        assert np.isfinite(pred).all()
        frame['predicted_return_21_simple']=pred;frame['model_fit_cutoff']=pd.Timestamp(fit['model_fit_cutoff']);frame['latest_training_label_end']=pd.Timestamp(fit['latest_training_label_end'])
        assert frame.model_fit_cutoff.lt(frame.decision_date).all()
        write_frame(folder/'predictions.parquet',frame)
        valid=frame[frame.S3_label_valid&frame.target_end_date.le(pd.Timestamp(year,12,31))]
        _,_,metrics=metric_tables(valid,'predicted_return_21_simple')
        write_json(folder/'validation_metrics.json',metrics);log(f'Predicted {year} lambda={penalty:g} rows={n:,} validation MSE={metrics["date_mean_MSE"]:.8f}')
        return frame,metrics

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke-test',action='store_true');ap.add_argument('--development-only',action='store_true');args=ap.parse_args()
    torch.set_num_threads(4)
    if args.smoke_test:smoke_test();return
    if not read(OUT/'operator_validation.json')['passed']:raise RuntimeError('Run --smoke-test first')
    cfg=setting();e=Experiment();lock=OUT/'locked_selection.json'
    if not lock.exists():
        scores={str(p):[] for p in cfg['ridge_candidates']}
        for year in cfg['validation_years']:
            e.fit_year(year,cfg['ridge_candidates'])
            for p in cfg['ridge_candidates']:
                _,metrics=e.predict(year,p);scores[str(p)].append(metrics['date_mean_MSE'])
        score={k:float(np.mean(v)) for k,v in scores.items()};chosen=float(min(score,key=score.get))
        write_json(lock,{'lambda':chosen,'development_equal_year_MSE':score,'development_year_MSE':scores,
            'selection_uses_test_results':False,'config_sha256':sha256(CFG),'implementation_sha256':sha256(__file__),
            'caveat':cfg['selection_caveat']})
        log(f'LOCKED lambda={chosen:g}, development MSE={score}')
    else:chosen=read(lock)['lambda'];assert read(lock)['config_sha256']==sha256(CFG)
    years=cfg['validation_years']+([] if args.development_only else cfg['test_years'])
    for year in years:
        e.fit_year(year,[chosen]);folder=OUT/f'models/{year}/lambda_{chosen:g}'
        if (folder/'predictions.parquet').exists():frame=pd.read_parquet(folder/'predictions.parquet')
        else:frame,_=e.predict(year,chosen)
        write_frame(OUT/f'predictions/predictions_{year}.parquet',frame)
        columns=['row_id','symbol','decision_date','execution_date','predicted_return_21_simple','model_fit_cutoff','latest_training_label_end']
        signal=frame[columns].copy();signal['forecast_horizon_sessions']=21;signal['execution_lag_sessions']=1
        write_frame(OUT/f'signals/signals_{year}.parquet',signal)
    log('Linear history stage complete')

if __name__=='__main__':main()
