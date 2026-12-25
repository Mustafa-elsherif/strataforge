from strataforge.molecular import molecule_report
import numpy as np
def test_molecular_evidence():
    d=molecule_report()
    assert d['generated']==128 and 0<d['screened']<=128
    e=d['example']
    assert len(e['symbols'])==6 and np.asarray(e['coordinates']).shape==(6,3)
    assert np.isfinite(e['coordinates']).all()
