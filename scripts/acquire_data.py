from strataforge.data import acquire
from pathlib import Path
import json
if __name__=='__main__':
    report=acquire('data/concrete.csv');Path('data/provenance.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
