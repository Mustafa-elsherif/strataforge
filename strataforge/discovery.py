"""Bounded formulation search, not chemical synthesis or construction approval."""
import numpy as np
from .data import FEATURES
DEFAULT_COST=[.12,.07,.05,.002,.95,.025,.025]
DEFAULT_CARBON=[.85,.12,.08,.0003,1.5,.007,.005]

def pareto(values):
    keep=[]
    for i,v in enumerate(values):
        if not np.any(np.all(values<=v,axis=1)&np.any(values<v,axis=1)):keep.append(i)
    return np.asarray(keep,int)

def generate(model,age,count,seed):
    rng=np.random.default_rng(seed)
    base=model.train[rng.integers(0,len(model.train),count)].copy()
    base[:,:7]*=rng.uniform(.94,1.06,(count,7));base[:,7]=age
    base=np.round(base,2);binder=base[:,:3].sum(1);ratio=base[:,3]/np.maximum(binder,1)
    mass=base[:,:7].sum(1)
    valid=(binder>=230)&(binder<=600)&(ratio>=.30)&(ratio<=.65)&(mass>=1900)&(mass<=2600)&(base[:,0]>=100)
    return np.unique(base[valid],axis=0)

def discover(model,target,age,max_cost,max_carbon,count,seed,cost=DEFAULT_COST,carbon=DEFAULT_CARBON):
    x=generate(model,age,count,seed)
    if not len(x):return dict(candidates=[],evaluated=0,feasible=0,reason='No proposals within screening constraints')
    p,lo,hi,d,ood=model.assess(x);c=x[:,:7]@np.array(cost);e=x[:,:7]@np.array(carbon)
    valid=(lo>=target)&(c<=max_cost)&(e<=max_carbon)&(~ood)
    ix=np.where(valid)[0]; ids=ix[pareto(np.column_stack([-lo[ix],c[ix],e[ix]]))] if len(ix) else np.array([],int)
    ids=sorted(ids,key=lambda i:(e[i],c[i],-lo[i]))[:24]
    def row(i):return dict(id=f'SF-{i:05d}',ingredients=dict(zip(FEATURES,map(float,x[i]))),predicted_mpa=float(p[i]),lower_mpa=float(lo[i]),upper_mpa=float(hi[i]),cost_usd_m3=float(c[i]),carbon_kgco2e_m3=float(e[i]),distance=float(d[i]),out_of_domain=bool(ood[i]),status='LAB_VALIDATION_REQUIRED')
    return dict(candidates=[row(i) for i in ids],evaluated=len(x),feasible=int(valid.sum()),out_of_domain=int(ood.sum()),cost_basis='illustrative USD/kg; user editable',carbon_basis='illustrative kgCO2e/kg; not verified EPD',agents=[{'name':'Formulation proposer','result':f'{len(x)} bounded recipes generated'},{'name':'Property analyst','result':'Tree ensemble + split conformal interval'},{'name':'Economics and carbon','result':'Scenario-weighted costs and emissions; not market quotes'},{'name':'Scientific critic','result':f'{int(ood.sum())} OOD proposals excluded; lab validation mandatory'}],limitations='Research candidates only. No structural use, manufacturing recipe approval, validated lifecycle assessment or claim of novelty.')
