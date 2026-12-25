import numpy as np
import pytest
from fastapi.testclient import TestClient
from strataforge.data import fixture,FEATURES
from strataforge.model import Predictor,split,groups
from strataforge.discovery import pareto,discover
from strataforge.physics import simulate
from strataforge.api import create_app

@pytest.fixture(scope='module')
def model():return Predictor(fixture(),'SYNTHETIC FIXTURE')

def test_split():
    x=fixture()[FEATURES].to_numpy();x=np.concatenate([x,x]);g=groups(x);a,b,c=split(x)
    assert not set(g[a])&set(g[b]) and not set(g[a])&set(g[c]) and not set(g[b])&set(g[c])

def test_interval(model):
    p,l,u,d,o=model.assess(model.train[:5]);assert np.all(l<=p) and np.all(p<=u) and np.all(d<1e-7)

def test_pareto():assert set(pareto(np.array([[1,2],[2,1],[3,3]])))=={0,1}

def test_ood(model):assert model.assess(np.array([[9999]*8]))[-1][0]

def test_discovery(model):
    a=discover(model,10,28,1000,1000,500,42);b=discover(model,10,28,1000,1000,500,42)
    assert a==b and a['evaluated']>0 and len(a['candidates'])>0
    for x in a['candidates']:assert x['lower_mpa']>=10 and not x['out_of_domain'] and x['status']=='LAB_VALIDATION_REQUIRED'

def test_empty(model):assert not discover(model,80,28,.1,.1,100,1)['candidates']

def test_sim():
    d=simulate([250,100,50,160,5,1000,750]);assert sum(d['volume_fractions'])==pytest.approx(1);assert d['reuss_gpa']<=d['voigt_gpa']
@pytest.mark.parametrize('v',[[0]*7,[-1]*7,[1]*6])
def test_bad_sim(v):
    with pytest.raises(ValueError):simulate(v)

def test_api():
    with TestClient(create_app(fixture_mode=True)) as c:
        assert 'SYNTHETIC' in c.get('/health').json()['source'];assert c.get('/').status_code==200
        assert c.get('/api/benchmark').json()['nominal_coverage']==.9
        assert c.post('/api/discover',json={'target_mpa':10,'count':200}).status_code==200
        assert c.post('/api/discover',json={'count':999999}).status_code==422
        assert c.post('/api/discover',json={'cost':[-1]*7}).status_code==422
        assert c.get('/api/graph').json()['edges']
