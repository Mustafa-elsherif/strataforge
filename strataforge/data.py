"""UCI Yeh concrete data, measured compressive strength. Synthetic fixture only for tests."""
from pathlib import Path
from urllib.request import urlopen, Request
from io import BytesIO
import zipfile, hashlib
import numpy as np
import pandas as pd

FEATURES=['cement','slag','fly_ash','water','superplasticizer','coarse_aggregate','fine_aggregate','age']
TARGET='strength_mpa'
URL='https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip'
DOI='10.24432/C5PK67'

def acquire(output):
    with urlopen(Request(URL,headers={'User-Agent':'StrataForge research data fetch'}),timeout=60) as r:
        raw=r.read(2_000_001)
    if len(raw)>2_000_000: raise ValueError('Unexpected archive size')
    with zipfile.ZipFile(BytesIO(raw)) as z:
        names=[n for n in z.namelist() if n.lower().endswith('.xls')]
        if len(names)!=1 or z.getinfo(names[0]).file_size>2_000_000: raise ValueError('Unexpected workbook')
        df=pd.read_excel(BytesIO(z.read(names[0])),engine='xlrd')
    df.columns=FEATURES+[TARGET]
    validate(df,measured=True)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(output,index=False)
    return {'archive_sha256':hashlib.sha256(raw).hexdigest(),'csv_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'doi':DOI,'rows':len(df),'source':URL}

def validate(df,measured=False):
    if list(df.columns)!=FEATURES+[TARGET]: raise ValueError('Unexpected feature schema')
    a=df.to_numpy(float)
    if not np.isfinite(a).all() or (a<0).any() or (df.age<1).any() or (df[TARGET]<=0).any(): raise ValueError('Invalid dataset values')
    if measured and len(df)!=1030: raise ValueError('Expected 1,030 UCI measurements')
    return df

def fixture(n=400,seed=42):
    rng=np.random.default_rng(seed)
    c=rng.uniform(170,450,n);s=rng.uniform(0,180,n);f=rng.uniform(0,120,n);w=rng.uniform(145,220,n)
    p=rng.uniform(0,15,n);g=rng.uniform(850,1100,n);a=rng.uniform(600,850,n);age=rng.choice([7,14,28,56,90],n)
    y=8+30*np.log1p(age)/np.log(91)+18*(c+.65*s+.35*f)/w-0.012*(g+a)+rng.normal(0,2,n)
    return pd.DataFrame(np.column_stack([c,s,f,w,p,g,a,age,np.maximum(2,y)]),columns=FEATURES+[TARGET])
