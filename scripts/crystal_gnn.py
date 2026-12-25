"""Exploratory periodic crystal message passing on Matbench phonons (DFPT targets)."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from matminer.datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error
torch.manual_seed(42);torch.set_num_threads(2)
N=48
def encode(struct):
    z=np.zeros(N,np.int64);mask=np.zeros(N,np.float32);edges=np.zeros((N,N,12),np.float32)
    n=len(struct)
    if n>N or not struct.is_ordered:return None
    z[:n]=[s.specie.Z for s in struct];mask[:n]=1
    d=struct.distance_matrix
    centers=np.linspace(0,6,12)
    rbf=np.exp(-((d[:,:,None]-centers)/.6)**2)*(d[:,:,None]<6)*(d[:,:,None]>.05)
    edges[:n,:n]=rbf
    return z,mask,edges
class GNN(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(119,24,padding_idx=0);self.edge=nn.Linear(12,24,bias=False);self.up=nn.ModuleList([nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,24)) for _ in range(3)]);self.head=nn.Sequential(nn.Linear(24,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,z,mask,r):
        h=self.emb(z);w=self.edge(r);adj=(r.sum(-1)>0).float();degree=adj.sum(2,keepdim=True).clamp(min=1)
        for up in self.up:
            msg=(w*h[:,None,:,:]).sum(2)/degree
            h=(h+up(torch.cat([h,msg],-1)))*mask[:,:,None]
        return self.head(h.sum(1)/mask.sum(1,keepdim=True)).squeeze(-1)
def main():
    df=load_dataset('matbench_phonons')
    rows=[];ys=[];groups=[]
    for s,y in zip(df.structure,df['last phdos peak']):
        a=encode(s)
        if a is not None:rows.append(a);ys.append(float(y));groups.append(s.composition.reduced_formula)
    z,m,r=[torch.from_numpy(np.stack(v)) for v in zip(*rows)];y=np.asarray(ys,np.float32)
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(y,groups=groups))
    mean=float(y[tr].mean());sd=float(y[tr].std());yt=torch.from_numpy((y-mean)/sd);model=GNN();opt=torch.optim.AdamW(model.parameters(),lr=.002)
    rng=np.random.default_rng(42)
    for epoch in range(35):
        model.train()
        for ids in np.array_split(rng.permutation(tr),max(1,len(tr)//24)):
            p=model(z[ids],m[ids],r[ids]);loss=(p-yt[ids]).abs().mean();opt.zero_grad();loss.backward();opt.step()
    model.eval()
    with torch.no_grad():pred=np.concatenate([(model(z[ids],m[ids],r[ids]).numpy()*sd+mean) for ids in np.array_split(te,max(1,len(te)//24))])
    result=dict(model='periodic minimum-image crystal message passing GNN',dataset='matbench_phonons',rows=len(y),train=len(tr),test=len(te),mae_cm_1=float(mean_absolute_error(y[te],pred)),median_baseline_mae_cm_1=float(mean_absolute_error(y[te],np.full(len(te),np.median(y[tr])))),split='reduced-formula grouped holdout, custom not official Matbench folds',scope='DFPT-derived phonon peak; not experimental measurements or concrete strength; <=48 sites, no periodic self-images')
    from scripts.export_utils import save_export
    # Three held-out structures only; model weights and input graph, not test labels for fitting.
    selected=te[np.linspace(0,len(te)-1,3,dtype=int)]
    cases=[]
    for index in selected:
        z0=z[index].numpy();n=int(m[index].sum());r0=r[index,:n,:n].numpy()
        with torch.no_grad(): expected=float(model(z[index:index+1],m[index:index+1],r[index:index+1])[0]*sd+mean)
        cases.append({'formula':groups[index],'atomic_numbers':z0[:n].tolist(),'edges':r0.tolist(),'target_cm_1':float(y[index]),'reference_prediction':expected})
    save_export('gnn',{'state':{k:v.detach().cpu().numpy().tolist() for k,v in model.state_dict().items()},'mean':mean,'scale':sd,'cases':cases})
    out=Path('artifacts');out.mkdir(exist_ok=True);(out/'gnn-report.json').write_text(json.dumps(result,indent=2));print('GNN_JSON='+json.dumps(result))
if __name__=='__main__':main()
