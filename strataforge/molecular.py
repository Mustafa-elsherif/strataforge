import json
from pathlib import Path
def molecule_report():
    return json.loads((Path(__file__).parent/'static'/'molecular-report.json').read_text())
