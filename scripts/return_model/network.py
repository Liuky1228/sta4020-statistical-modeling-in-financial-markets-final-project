import copy,math
import torch
from torch import nn
from torch.nn import functional as F
from .common import cfg

GROUPS=[list(range(6))+[11,12,13],list(range(6,11)),[14,15,16,22,23,27],list(range(17,22)),[24,25,26],list(range(28,40))]

class Block(nn.Module):
    def __init__(self,d,h,ff,p):
        super().__init__();self.h=h;self.d=d;self.p=p
        self.ln1=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d);self.proj=nn.Linear(d,d)
        self.ln2=nn.LayerNorm(d);self.ff=nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Dropout(p),nn.Linear(ff,d),nn.Dropout(p))
    def forward(self,x):
        B,L,D=x.shape
        q,k,v=self.qkv(self.ln1(x)).reshape(B,L,3,self.h,D//self.h).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,dropout_p=self.p if self.training else 0)
        x=x+F.dropout(self.proj(a.transpose(1,2).reshape(B,L,D)),p=self.p,training=self.training)
        return x+self.ff(self.ln2(x))

class Encoder(nn.Module):
    def __init__(self,c):
        super().__init__();d=c['latent_dim'];self.c=c
        self.input=nn.Linear(40,d);self.missing=nn.Linear(40,d,bias=False)
        self.cls=nn.Parameter(torch.randn(1,1,d)*.02);self.pos=nn.Parameter(torch.randn(1,127,d)*.02)
        self.mask_token=nn.Parameter(torch.randn(1,1,d)*.02)
        self.blocks=nn.ModuleList([Block(d,c['heads'],c['ff_dim'],c['encoder_dropout']) for _ in range(c['layers'])])
        self.ln=nn.LayerNorm(d)
    def forward(self,x,missing,augment=False):
        B,L,_=x.shape;temporal=None
        if augment:
            x=x.clone();missing=missing.clone()
            for indices in GROUPS:
                hide=torch.rand(B,1,1,device=x.device)<self.c['group_mask_probability']
                x[:,:,indices]=torch.where(hide,0,x[:,:,indices])
                missing[:,:,indices]|=hide
            temporal=torch.zeros(B,L,dtype=torch.bool,device=x.device);positions=torch.arange(L,device=x.device)[None,:]
            active=torch.ones(B,dtype=torch.bool,device=x.device)
            while active.any():
                length=torch.randint(5,22,(B,1),device=x.device)
                start=(torch.rand(B,1,device=x.device)*(L-length+1)).long()
                temporal|=active[:,None]&(positions>=start)&(positions<start+length)
                active=temporal.sum(1)<math.ceil(L*self.c['temporal_mask_fraction'])
        e=self.input(x)+self.missing(missing.to(x.dtype))
        if temporal is not None:e=torch.where(temporal[:,:,None],self.mask_token.to(e.dtype),e)
        e=torch.cat([self.cls.expand(B,-1,-1).to(e.dtype),e],1)+self.pos[:,:L+1].to(e.dtype)
        for block in self.blocks:e=block(e)
        return self.ln(e[:,0])

class Representation(nn.Module):
    def __init__(self,c=None):
        super().__init__();self.c=c or cfg();d=self.c['latent_dim']
        self.encoder=Encoder(self.c)
        self.anchor=nn.Sequential(nn.Linear(16,d),nn.LayerNorm(d),nn.GELU(),nn.Linear(d,d))
        self.revision=nn.Sequential(nn.Linear(2*d,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,d))
        self.teacher=copy.deepcopy(self.encoder).requires_grad_(False)
        self.stable_anchor=copy.deepcopy(self.anchor).requires_grad_(False)
        self.register_buffer('revision_mean',torch.zeros(d));self.register_buffer('revision_var',torch.ones(d))
        self.register_buffer('stat_updates',torch.tensor(0,dtype=torch.long))
    def train(self,mode=True):
        super().train(mode);self.teacher.eval();self.stable_anchor.eval();return self
    def scale(self):return torch.sqrt(self.revision_var+1e-4).clamp_min(1e-3)
    @torch.no_grad()
    def update_stats(self,d):
        self.stat_updates+=1;k=int(self.stat_updates)
        rate=1/k if k<=100 else .01
        self.revision_mean.lerp_(d.float().mean(0),rate)
        self.revision_var.lerp_(d.float().var(0,unbiased=False),rate)
    @torch.no_grad()
    def ema(self):
        for target,source,decay in [(self.teacher,self.encoder,self.c['target_EMA']),(self.stable_anchor,self.anchor,self.c['anchor_EMA'])]:
            for a,b in zip(target.parameters(),source.parameters()):a.lerp_(b,1-decay)
    def losses(self,x,xmissing,p,y,ymissing,update_stats=True):
        with torch.no_grad():
            z=self.teacher(y,ymissing).float();a=self.stable_anchor(p).float();d=z-a
            if update_stats:self.update_stats(d)
            norm=((d-self.revision_mean)/self.scale()).clamp(-8,8)
        h=self.encoder(x,xmissing,augment=self.training)
        q=self.revision(torch.cat([h,a.to(h.dtype)],1)).float()
        online=self.anchor(p).float()
        return F.mse_loss(online,z),F.mse_loss(q,norm)
    def descriptors(self,x,missing,p):
        h=self.encoder(x,missing);a=self.stable_anchor(p)
        q=self.revision(torch.cat([h,a],1)).float()
        delta=self.revision_mean+self.scale()*q
        return torch.cat([x.float().mean(1),p.float(),a.float(),delta],1)

class Readout(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.LayerNorm(312),nn.Linear(312,256),nn.GELU(),nn.Dropout(cfg()['readout_dropout']),nn.Linear(256,1))
    def forward(self,x):return self.net(x).squeeze(-1)
