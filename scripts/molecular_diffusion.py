"""Equivariant 3D DDPM for fixed benign glycerol heavy-atom topology.
Computational ETKDG/MMFF conformers, not experimental coordinates or new chemical generation.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from rdkit import Chem
from rdkit.Chem import AllChem
torch.manual_seed(42);torch.set_num_threads(2)
def center(x):return x-x.mean(1,keepdim=True)
class Score(nn.Module):
    def __init__(self,n,adj):
        super().__init__();self.n=n;self.register_buffer('adj',adj)
        self.emb=nn.Embedding(n,12)
        self.net=nn.Sequential(nn.Linear(27,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,x,t):
        b,n,_=x.shape;delta=x[:,:,None,:]-x[:,None,:,:];dist=delta.square().sum(-1,keepdim=True)
        e=self.emb(torch.arange(n,device=x.device));ei=e[None,:,None,:].expand(b,n,n,12);ej=e[None,None,:,:].expand(b,n,n,12)
        a=self.adj[None,:,:,None].expand(b,n,n,1);tt=t[:,None,None,None].expand(b,n,n,1)
        w=self.net(torch.cat([ei,ej,dist,a,tt],-1))
        return center((delta*w).sum(2)/n)
def run():
    mol=Chem.AddHs(Chem.MolFromSmiles('OCC(O)CO'));params=AllChem.ETKDGv3();params.randomSeed=42;params.numThreads=2
    ids=list(AllChem.EmbedMultipleConfs(mol,numConfs=256,params=params))
    if len(ids)<64:raise RuntimeError('Insufficient computed conformers')
    AllChem.MMFFOptimizeMoleculeConfs(mol,numThreads=2,maxIters=300)
    heavy=[a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum()>1];symbols=[mol.GetAtomWithIdx(i).GetSymbol() for i in heavy]
    index={a:i for i,a in enumerate(heavy)};bonds=[(index[b.GetBeginAtomIdx()],index[b.GetEndAtomIdx()]) for b in mol.GetBonds() if b.GetBeginAtomIdx() in index and b.GetEndAtomIdx() in index]
    a=center(torch.tensor(np.stack([mol.GetConformer(i).GetPositions()[heavy] for i in ids]),dtype=torch.float32));scale=float(a.std());a/=scale
    rng=np.random.default_rng(42);perm=rng.permutation(len(a));cut=int(.8*len(a));train=a[perm[:cut]];test=a[perm[cut:]]
    n=len(heavy);adj=torch.zeros(n,n)
    for i,j in bonds:adj[i,j]=adj[j,i]=1
    model=Score(n,adj);opt=torch.optim.AdamW(model.parameters(),lr=.002)
    T=64;beta=torch.linspace(.001,.12,T);alpha=1-beta;bar=torch.cumprod(alpha,0)
    for step in range(1800):
        i=torch.randint(len(train),(48,));t=torch.randint(T,(48,));noise=center(torch.randn_like(train[i]));xt=bar[t,None,None].sqrt()*train[i]+(1-bar[t,None,None]).sqrt()*noise
        pred=model(xt,t.float()/(T-1));loss=(pred-noise).square().mean();opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        t=torch.randint(T,(len(test),));noise=center(torch.randn_like(test));xt=bar[t,None,None].sqrt()*test+(1-bar[t,None,None]).sqrt()*noise
        denoise_mse=float((model(xt,t.float()/(T-1))-noise).square().mean())
        x=center(torch.randn(128,n,3))
        for t in reversed(range(T)):
            pred=model(x,torch.full((len(x),),t/(T-1)))
            x=center((x-beta[t]/(1-bar[t]).sqrt()*pred)/alpha[t].sqrt())
            if t:x+=center(torch.randn_like(x))*((1-bar[t-1])/(1-bar[t])*beta[t]).sqrt()
        v=x.numpy()*scale
    ds=np.linalg.norm(v[:,:,None,:]-v[:,None,:,:],axis=-1);ok=np.ones(len(v),bool)
    for i,j in bonds:ok&=(ds[:,i,j]>=1.15)&(ds[:,i,j]<=1.85)
    for i in range(n):
        for j in range(i+1,n):ok&=ds[:,i,j]>.9
    example=None
    if ok.any():
        example=dict(kind='generated sample passing coarse geometric screening',symbols=symbols,bonds=bonds,coordinates=v[np.where(ok)[0][0]].tolist())
    result=dict(model='E(3)-equivariant vector-score coordinate DDPM',molecule='glycerol, fixed heavy-atom topology',computed_conformers=len(a),train=len(train),test=len(test),heldout_noise_mse=denoise_mse,generated=len(v),screened=int(ok.sum()),example=example,scope='ETKDG/MMFF computational conformers only. Coarse distance screen, not stability, stereochemistry, synthesis, novelty or experimental validation.')
    out=Path('artifacts');out.mkdir(exist_ok=True);(out/'molecular-report.json').write_text(json.dumps(result,indent=2));print('MOLECULE_JSON='+json.dumps(result))
if __name__=='__main__':run()
