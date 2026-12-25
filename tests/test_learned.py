import pytest
from strataforge.learned import available_models,pinn,crystal_predict,load
def test_pinn_export():
    if not available_models()['pinn']:pytest.skip('export not installed')
    assert pinn(.5)['rmse']<.03
def test_gnn_export():
    if not available_models()['gnn']:pytest.skip('export not installed')
    for i,c in enumerate(load('gnn')['cases']):
        assert abs(crystal_predict(i)['prediction_cm_1']-c['reference_prediction'])<.05
