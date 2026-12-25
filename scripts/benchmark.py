import argparse,json
from pathlib import Path
import pandas as pd
from strataforge.data import validate,fixture
from strataforge.model import Predictor
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixture',action='store_true');a=p.parse_args()
    d=fixture() if a.fixture else validate(pd.read_csv('data/concrete.csv'),measured=True)
    m=Predictor(d,'SYNTHETIC TEST FIXTURE' if a.fixture else 'UCI 10.24432/C5PK67 measured data');out=Path('artifacts');out.mkdir(exist_ok=True);(out/('fixture-report.json' if a.fixture else 'measured-report.json')).write_text(json.dumps(m.report,indent=2));print(json.dumps(m.report,indent=2))
