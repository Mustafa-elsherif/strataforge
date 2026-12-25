"""Published price indices with direct BLS, FRED and explicitly dated snapshot fallback."""
import csv,time,json,math
from io import StringIO
from urllib.request import urlopen,Request
from threading import Lock
SERIES={'cement':'PCU327310327310','ready_mix_concrete':'PCU327320327320'}
SNAPSHOT={'PCU327310327310':353.235,'PCU327320327320':402.369}
CACHE={};LOCK=Lock()
def read(url):
    with urlopen(Request(url,headers={'User-Agent':'StrataForge research contact via GitHub'}),timeout=5) as r:raw=r.read(500001)
    if len(raw)>500000:raise ValueError('Source too large')
    return raw
def fetch_bls(code):
    d=json.loads(read('https://api.bls.gov/publicAPI/v2/timeseries/data/'+code))
    if d.get('status')!='REQUEST_SUCCEEDED':raise ValueError('BLS unavailable')
    rows=d['Results']['series'][0]['data']
    return sorted((r['year']+'-'+r['period'][1:]+'-01',float(r['value'])) for r in rows if r['period'] in {'M%02d'%i for i in range(1,13)} and r['value']!='-')
def fetch_fred(code):
    raw=read('https://fred.stlouisfed.org/graph/fredgraph.csv?id='+code)
    return sorted((r.get('observation_date',r.get('DATE')),float(r[code])) for r in csv.DictReader(StringIO(raw.decode())) if r.get(code) not in ('','.','NaN',None))
def market_snapshot():
    now=time.time()
    with LOCK:
        if CACHE.get('until',0)>now:return CACHE['value']
        rows=[]
        for label,code in SERIES.items():
            source='https://fred.stlouisfed.org/series/'+code
            result=None
            for provider,fetch in [('BLS',fetch_bls),('FRED',fetch_fred)]:
                try:
                    vals=fetch(code);vals=[(d,v) for d,v in vals if d and math.isfinite(v)]
                    date,v=vals[-1]
                    result=dict(label=label,series=code,date=date,index=v,source=source,status='retrieved '+provider,history=[{'date':d,'index':v} for d,v in vals[-13:]])
                    break
                except (OSError,ValueError,KeyError,IndexError,TypeError):pass
            if result is None:
                result=dict(label=label,series=code,date='2026-10-01',index=SNAPSHOT[code],source=source,status='dated snapshot; upstream unavailable',snapshot_retrieved='2026-12-25')
            rows.append(result)
        result=dict(series=rows,scope='US BLS monthly producer price indices, not supplier quotes or USD/kg; data subject to revisions',epd_source='https://www.buildingtransparency.org/tools/ec3/',carbon_status='User-provided verified EPD factors required')
        CACHE.update(until=now+3600,value=result);return result
