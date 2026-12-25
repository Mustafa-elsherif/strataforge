import pytest
from strataforge.learned import available_models,pinn,crystal_predict,load,diffusion_screen
from strataforge.model import Predictor
from strataforge.data import fixture
def test_pinn_export():
    assert available_models()['pinn']
    assert pinn(.5)['rmse']<.03
def test_gnn_export():
    assert available_models()['gnn']
    for i,c in enumerate(load('gnn')['cases']):
        assert abs(crystal_predict(i)['prediction_cm_1']-c['reference_prediction'])<.05
def test_diffusion_export():
    assert available_models()['diffusion']
    m=Predictor(fixture(),'SYNTHETIC FIXTURE')
    r=diffusion_screen(m,32,42,28,10,500,1000)
    assert r['generated']==32 and 0<=r['feasible']<=r['screened']<=32
