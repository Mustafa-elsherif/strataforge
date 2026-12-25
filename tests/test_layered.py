import numpy as np
import pytest
from strataforge.layered import layered_heat
def test_equilibrium():
    d=layered_heat([.075,.075],[1.4,.25],[2e6,1e6],3600,20,20,20)
    assert np.allclose(d['temperature_c'],20)
def test_bounded():
    d=layered_heat([.075,.075],[1.4,.25],[2e6,1e6],3600,20,40,20)
    assert min(d['temperature_c'])>=20-1e-8 and max(d['temperature_c'])<=40+1e-8
def test_invalid():
    with pytest.raises(ValueError):layered_heat([.075,.075],[0,1],[2e6,1e6],3600,20,40,20)
