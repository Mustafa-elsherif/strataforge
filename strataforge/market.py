"""Public monthly US producer price indices, never converted to supplier prices."""
import csv,time
from io import StringIO
from urllib.request import urlopen,Request
from threading import Lock

SERIES={'cement':'PCU327310327310','cement_and_concrete':'PCU32733273'}
CACHE={};LOCK=Lock()
def market_snapshot():
    now=time.time()
    with LOCK:
        if CACHE.get('until',0)>now:return CACHE['value']
        rows=[]
        for label,code in SERIES.items():
            source='https://fred.stlouisfed.org/series/'+code
            try:
                url='https://fred.stlouisfed.org/graph/fredgraph.csv?id='+code
                with urlopen(Request(url,headers={'User-Agent':'StrataForge public research'}),timeout=6) as r:
                    raw=r.read(500_001)
                if len(raw)>500_000:raise ValueError('Source too large')
                vals=[(x.get('observation_date',x.get('DATE')),float(x[code])) for x in csv.DictReader(StringIO(raw.decode())) if x.get(code) not in ('','.','NaN',None)]
                date,v=vals[-1]
                rows.append(dict(label=label,series=code,date=date,index=v,source=source,status='retrieved',history=[{'date':d,'index':v} for d,v in vals[-13:]]))
            except (OSError,ValueError,KeyError,IndexError):rows.append(dict(label=label,series=code,source=source,status='unavailable'))
        result=dict(series=rows,scope='US BLS producer price indices via FRED; monthly, not live supplier quotes or USD/kg',epd_source='https://www.buildingtransparency.org/tools/ec3/',carbon_status='User-provided verified EPD factors required; no universal live carbon rate')
        CACHE.update(until=now+900,value=result);return result
