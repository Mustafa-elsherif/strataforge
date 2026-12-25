"""Actual denoising diffusion on benign measured concrete recipe vectors, offline research."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from strataforge.data import FEATURES,validate
from strataforge.model import split
torch.manual_seed(42);torch.set_num_threads(2)
def main():
    df=validate(pd.read_csv('data/concrete.csv'),measured=True)
    x=df[FEATURES].to_numpy(np.float32);tr,ca,te=split(x)
    raw=x[tr,:7];mu=raw.mean(0);sd=np.maximum(raw.std(0),1e-6);a=torch.tensor((raw-mu)/sd)
    T=64;beta=torch.linspace(.001,.12,T);alpha=1-beta;bar=torch.cumprod(alpha,0)
    model=nn.Sequential(nn.Linear(8,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,7));opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for step in range(1800):
        i=torch.randint(len(a),(128,));t=torch.randint(T,(128,));noise=torch.randn_like(a[i]);xt=bar[t,None].sqrt()*a[i]+(1-bar[t,None]).sqrt()*noise
        p=model(torch.cat([xt,t[:,None]/(T-1)],1));loss=(p-noise).square().mean();opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        v=torch.randn(512,7)
        for t in reversed(range(T)):
            pred=model(torch.cat([v,torch.full((len(v),1),t/(T-1))],1))
            v=(v-beta[t]/(1-bar[t]).sqrt()*pred)/alpha[t].sqrt()
            if t:v+=((1-bar[t-1])/(1-bar[t])*beta[t]).sqrt()*torch.randn_like(v)
        samples=v.numpy()*sd+mu
    binder=samples[:,:3].sum(1);ratio=samples[:,3]/np.maximum(binder,1);mass=samples.sum(1)
    valid=np.all(samples>=0,axis=1)&np.all(samples>=raw.min(0),axis=1)&np.all(samples<=raw.max(0),axis=1)&(binder>=230)&(binder<=600)&(ratio>=.30)&(ratio<=.65)&(mass>=1900)&(mass<=2600)&(samples[:,0]>=100)
    result=dict(model='7-dimensional DDPM denoising network',dataset='UCI concrete, training recipes only',training_rows=len(tr),generated=len(samples),screening_pass=int(valid.sum()),screening_fraction=float(valid.mean()),last_noise_mse=float(loss.detach()),scope='Offline composition vectors only, not molecular or crystal diffusion; no claim of novelty, strength or practical feasibility')
    from scripts.export_utils import save_export
    save_export('diffusion',{'layers':[[l.weight.detach().numpy().tolist(),l.bias.detach().numpy().tolist()] for l in model if isinstance(l,nn.Linear)],'mean':mu.tolist(),'scale':sd.tolist(),'beta':beta.tolist()})
    out=Path('artifacts');out.mkdir(exist_ok=True);(out/'diffusion-report.json').write_text(json.dumps(result,indent=2));print('DIFFUSION_JSON='+json.dumps(result))
if __name__=='__main__':main()
