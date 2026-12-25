"""Group-disjoint train/calibration/test split; split conformal uncertainty."""
import math
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from .scientific import PhysicsRegressor
from .data import FEATURES,TARGET,validate

def groups(x):
    return np.unique(np.round(x[:,:7],1),axis=0,return_inverse=True)[1]

def split(x):
    g=groups(x)
    rest,test=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42).split(x,groups=g))
    tr,ca=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=43).split(x[rest],groups=g[rest]))
    return rest[tr],rest[ca],test

def metrics(y,p):
    return dict(mae=float(mean_absolute_error(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),r2=float(r2_score(y,p)))

class Predictor:
    def __init__(self,df,source):
        validate(df); self.source=source; self.x=df[FEATURES].to_numpy(float); self.y=df[TARGET].to_numpy(float)
        tr,ca,te=split(self.x); self.train=self.x[tr]; self.test=te
        self.models={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=3)), 'extra_trees':ExtraTreesRegressor(n_estimators=160,min_samples_leaf=2,random_state=42,n_jobs=1), 'hist_gradient':HistGradientBoostingRegressor(max_iter=220,l2_regularization=2,random_state=42)}
        self.models['physics_neural']=PhysicsRegressor()
        for m in self.models.values(): m.fit(self.x[tr],self.y[tr])
        self.primary=('extra_trees','hist_gradient')
        residual=np.abs(self.y[ca]-self.predict(self.x[ca])); rank=min(len(residual),math.ceil((len(residual)+1)*.90))
        self.q=float(np.sort(residual)[rank-1]); pred=self.predict(self.x[te])
        self.mean=self.train.mean(0);self.scale=np.maximum(self.train.std(0),1e-8)
        self.nn=NearestNeighbors(n_neighbors=1).fit((self.train-self.mean)/self.scale)
        cal_dist=self.distance(self.x[ca]);self.ood_threshold=float(np.quantile(cal_dist,.95))
        self.report=dict(source=source,rows=len(df),train=len(tr),calibration=len(ca),test=len(te),split='recipe-group-disjoint 60/20/20 approximately',nominal_coverage=.90,conformal_radius_mpa=self.q,test_coverage=float(np.mean(np.abs(self.y[te]-pred)<=self.q)),ensemble=metrics(self.y[te],pred),baselines={n:metrics(self.y[te],m.predict(self.x[te])) for n,m in self.models.items()},ood_threshold=self.ood_threshold,physics_model='Positive strength, nondecreasing age by construction; separate research comparator',limitations='Conformal coverage is marginal under exchangeability; optimizer-selected or out-of-domain candidates have no guarantee. No external lab validation.')
    def predict(self,x): return np.mean([self.models[n].predict(x) for n in self.primary],axis=0)
    def distance(self,x): return self.nn.kneighbors((x-self.mean)/self.scale)[0][:,0]
    def assess(self,x):
        x=np.asarray(x,float);p=self.predict(x);d=self.distance(x);outside=(d>self.ood_threshold)|np.any((x<self.train.min(0))|(x>self.train.max(0)),axis=1)
        return p,np.maximum(0,p-self.q),p+self.q,d,outside
