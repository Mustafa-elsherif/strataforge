"""NumPy inference from non-executable, compressed JSON model exports."""
import json,zlib,base64
from pathlib import Path
from functools import lru_cache
import numpy as np
from .discovery import DEFAULT_COST,DEFAULT_CARBON
ROOT=Path(__file__).parent/'models'
def available_models():return {k:(ROOT/(k+'.b64')).is_file() for k in ('pinn','gnn','diffusion')}
@lru_cache(maxsize=3)
def load(k):
    return json.loads(zlib.decompress(base64.b64decode((ROOT/(k+'.b64')).read_text())))
def linear(x,w,b):return x@np.asarray(w,dtype=np.float32).T+np.asarray(b,dtype=np.float32)
def silu(x):return x/(1+np.exp(-np.clip(x,-50,50)))
def dense(x,layers,activation):
    for i,(w,b) in enumerate(layers):
        x=linear(x,w,b)
        if i<len(layers)-1:x=activation(x)
    return x
def pinn(time):
    d=load('pinn');x=np.linspace(0,1,51,dtype=np.float32);t=np.full_like(x,time)
    p=np.sin(np.pi*x)+t*x*(1-x)*dense(np.stack([x,t],1),d['layers'],np.tanh).ravel()
    exact=np.sin(np.pi*x)*np.exp(-d['alpha']*np.pi**2*time)
    return dict(x=x.tolist(),predicted=p.tolist(),exact=exact.tolist(),rmse=float(np.sqrt(np.mean((p-exact)**2))),scope='Dimensionless mathematical benchmark, not calibrated material heat resistance')
def crystal_cases():
    d=load('gnn');return {'cases':[dict(index=i,formula=x['formula'],sites=len(x['atomic_numbers'])) for i,x in enumerate(d['cases'])]}
def crystal_predict(index):
    d=load('gnn')
    if index<0 or index>=len(d['cases']):raise IndexError(index)
    c=d['cases'][index];s=d['state'];r=np.asarray(c['edges'],dtype=np.float32);z=np.asarray(c['atomic_numbers']);h=np.asarray(s['emb.weight'],dtype=np.float32)[z];w=r@np.asarray(s['edge.weight'],dtype=np.float32).T
    degree=np.maximum(1,(r.sum(-1)>0).sum(1,keepdims=True))
    for i in range(3):
        msg=(w*h[None,:,:]).sum(1)/degree
        x=np.concatenate([h,msg],1)
        h=h+linear(silu(linear(x,s[f'up.{i}.0.weight'],s[f'up.{i}.0.bias'])),s[f'up.{i}.2.weight'],s[f'up.{i}.2.bias'])
    p=float(linear(silu(linear(h.mean(0),s['head.0.weight'],s['head.0.bias'])),s['head.2.weight'],s['head.2.bias'])[0]*d['scale']+d['mean'])
    return dict(formula=c['formula'],prediction_cm_1=p,target_cm_1=c['target_cm_1'],scope='Held-out DFPT target, not measured material or concrete strength')
def diffusion_screen(model,count,seed,age,target,max_cost,max_carbon):
    d=load('diffusion');rng=np.random.default_rng(seed);beta=np.asarray(d['beta']);alpha=1-beta;bar=np.cumprod(alpha);v=rng.normal(size=(count,7)).astype(np.float32)
    for t in reversed(range(len(beta))):
        pred=dense(np.column_stack([v,np.full(count,t/(len(beta)-1))]),d['layers'],silu)
        v=(v-beta[t]/np.sqrt(1-bar[t])*pred)/np.sqrt(alpha[t])
        if t:v+=np.sqrt((1-bar[t-1])/(1-bar[t])*beta[t])*rng.normal(size=v.shape)
    raw=v*np.asarray(d['scale'])+np.asarray(d['mean']);binder=raw[:,:3].sum(1);ratio=raw[:,3]/np.maximum(binder,1);mass=raw.sum(1)
    valid=np.all(raw>=0,axis=1)&np.all(raw>=model.train[:,:7].min(0),axis=1)&np.all(raw<=model.train[:,:7].max(0),axis=1)&(binder>=230)&(binder<=600)&(ratio>=.30)&(ratio<=.65)&(mass>=1900)&(mass<=2600)&(raw[:,0]>=100)
    x=np.column_stack([raw[valid],np.full(int(valid.sum()),age)]);feasible=0
    if len(x):
        p,lo,hi,distance,ood=model.assess(x)
        feasible=int(np.sum((lo>=target)&(~ood)&(x[:,:7]@np.array(DEFAULT_COST)<=max_cost)&(x[:,:7]@np.array(DEFAULT_CARBON)<=max_carbon)))
    return dict(generated=count,screened=int(valid.sum()),feasible=feasible,scope='Learned recipe-vector diffusion, default illustrative cost and carbon coefficients; lab validation required, not molecular generation')
