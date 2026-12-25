import numpy as np
from strataforge.data import fixture,FEATURES
from strataforge.scientific import PhysicsRegressor,thermal_reference
from strataforge.agents import review
from fastapi.testclient import TestClient
from strataforge.api import create_app

def test_monotone():
    d=fixture(100);x=d[FEATURES].to_numpy();m=PhysicsRegressor().fit(x,d.strength_mpa.to_numpy())
    x=np.tile(x[0],(5,1));x[:,7]=[1,7,28,90,365]
    p=m.predict(x);assert (p>0).all() and (np.diff(p)>=0).all()

def test_thermal():
    a=thermal_reference(1e-6,.15,0,20);b=thermal_reference(1e-6,.15,3600,20)
    assert abs(a['max_rise_c']-20)<1e-8 and b['max_rise_c']<20
    assert abs(b['temperature_rise_c'][0])<1e-10 and abs(b['temperature_rise_c'][-1])<1e-10

def test_review_no_key(monkeypatch):
    monkeypatch.delenv('STRATAFORGE_LLM_KEY',raising=False)
    r=review({'agents':[],'candidates':[]});assert r['mode']=='deterministic' and r['lab_validation_required']

def test_api_new():
    with TestClient(create_app(fixture_mode=True)) as c:
        assert c.post('/api/thermal',json={}).status_code==200
        assert c.post('/api/thermal',json={'thickness':0}).status_code==422
        assert c.post('/api/review',json={'target_mpa':10}).status_code==200
        assert c.post('/api/review',content=b'x'*64001).status_code==413
