import gc
import numpy as np
import torch
from .common import *

class DeviceData:
    def __init__(self,year,device='cuda'):
        self.device=torch.device(device);self.year=year;self.calendar,self.symbols=metadata();self.N=len(self.symbols)
        self.norm=coordinate_normalizer(year)
        self.res={b:s for b,s in read(OUT/'priors/manifest.json')['residual_scales'].items() if int(b)<=year}
        write_json(OUT/f'models/{year}/P16_coordinates.json',{'outer_prediction_year':year,'common_target_normalizer':self.norm,
          'historical_block_residual_scales':self.res,'raw_prior_manifest_sha256':sha256(OUT/'priors/manifest.json'),
          'feature_scaler_sha256':sha256(DATA/f'scalers/S2_{year}.json'),
          'historical_raw_priors_refitted':False,'normalization_fitted_only_on_outer_training_history':True})
        self.raw=np.load(OUT/'priors/raw8.npy',mmap_mode='r').reshape(-1,8)
        scaler=read(DATA/f'scalers/S2_{year}.json')['X'];source=array('features40');T,N,D=source.shape
        self.x=torch.empty((T*N,D),dtype=torch.bfloat16,device=device)
        self.missing=torch.empty((T*N,D),dtype=torch.bool,device=device)
        for a in range(0,T,64):
            b=min(a+64,T);v=np.asarray(source[a:b],dtype=np.float32).reshape(-1,D);missing=~np.isfinite(v)
            v=np.where(missing,0,np.clip((v-np.array(scaler['mean'],np.float32))/np.array(scaler['std'],np.float32),-8,8))
            self.x[a*N:b*N]=torch.from_numpy(v).to(device=device,dtype=torch.bfloat16)
            self.missing[a*N:b*N]=torch.from_numpy(missing).to(device)
        self.offset_context=torch.arange(-125,1,device=device)*N
        self.offset_future=torch.arange(2,23,device=device)*N
        log(f'GPU normalized inputs ready for {year}')
    def priors(self,ids):
        ids=np.asarray(ids,np.int64)
        years=self.calendar.year.to_numpy()[ids//self.N]
        p=prior16(self.raw[ids],years,self.res,self.norm)
        if not np.isfinite(p).all():raise ValueError('Missing or non-finite historical S1 prior')
        return torch.from_numpy(p).to(self.device)
    def batch(self,ids,future=False):
        ids=np.asarray(ids,np.int64);t=torch.as_tensor(ids,device=self.device)
        if (self.calendar.year.to_numpy()[ids//self.N]>self.year).any():raise ValueError('Origin later than this model year')
        if future and ((ids//self.N)+22>=len(self.calendar)).any():raise ValueError('Unrealized future target window')
        rows=t[:,None]+self.offset_context[None,:]
        x=self.x[rows];m=self.missing[rows];p=self.priors(ids)
        if future:
            rows=t[:,None]+self.offset_future[None,:]
            return x,m,p,self.x[rows],self.missing[rows]
        return x,m,p
