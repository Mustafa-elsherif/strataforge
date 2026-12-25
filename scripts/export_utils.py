"""Transparent model parameters; compressed log transport for release artifacts."""
import json,zlib,base64
from pathlib import Path
def save_export(name,model):
    out=Path('artifacts');out.mkdir(exist_ok=True)
    data=json.dumps(model,separators=(',',':')).encode()
    (out/(name+'-model.json')).write_bytes(data)
    encoded=base64.b64encode(zlib.compress(data,9)).decode()
    # Chunked lines avoid log line length limits.
    for i in range(0,len(encoded),8000):print('MODEL_CHUNK_'+name+'='+encoded[i:i+8000])
