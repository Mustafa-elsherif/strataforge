"""Exercise the public measured-data service with non-confidential research inputs."""
import json,time,os
from urllib.error import HTTPError
from urllib.request import Request,urlopen

url=os.getenv("STRATAFORGE_TEST_URL","https://strataforge-demo.onrender.com")
def call(path,body=None):
    data=None if body is None else json.dumps(body).encode()
    request=Request(url+path,data=data,headers={"Content-Type":"application/json","User-Agent":"StrataForge smoke test"})
    for left in range(9,-1,-1):
        try:
            with urlopen(request,timeout=90) as r:return json.load(r)
        except HTTPError as e:
            # A push starts this check and a new deployment together, and the host answers 502 while it changes over.
            if e.code not in (502,503,504) or not left:raise
            time.sleep(12)
for i in range(12):
    try:
        h=call("/health")
        if h["status"]=="ok" and "UCI measured" in h["source"]:break
    except Exception as e:print("Cloud readiness:",type(e).__name__)
    time.sleep(8)
else:raise RuntimeError("Measured deployment unavailable")
b=call("/api/benchmark")
assert b["rows"]==1030 and "SYNTHETIC" not in b["source"]
r=call("/api/discover",{"target_mpa":15,"count":1500,"max_cost":500,"max_carbon":1000})
assert r["evaluated"]>0 and r["candidates"]
for c in r["candidates"]:
    assert c["lower_mpa"]>=15 and not c["out_of_domain"] and c["status"]=="LAB_VALIDATION_REQUIRED"
s=call("/api/simulate",{"masses":[r["candidates"][0]["ingredients"][k] for k in ["cement","slag","fly_ash","water","superplasticizer","coarse_aggregate","fine_aggregate"]]})
assert abs(sum(s["volume_fractions"])-1)<1e-9 and s["reuss_gpa"]<=s["voigt_gpa"]
assert call("/api/graph")["nodes"]
if h.get('version')=='0.2.0':
    thermal=call('/api/thermal',{})
    assert thermal['max_rise_c']<20
    review=call('/api/review',{'target_mpa':15})
    assert review['lab_validation_required']
    market=call('/api/market')
    assert len(market['series'])==2
    print('MARKET_STATUS='+json.dumps(market))
    print('V2_VERIFIED=thermal, review, market endpoint')
    try: models=call('/api/models')
    except Exception: models={}
    if all(models.get(k) for k in ('pinn','gnn','diffusion')):
        p=call('/api/pinn',{'time':.5});assert p['rmse']<.03
        c=call('/api/crystals/0');assert c['prediction_cm_1']>0
        d=call('/api/diffusion',{'count':64,'target_mpa':10,'max_cost':500,'max_carbon':1000});assert d['generated']==64
        print('LEARNED_LIVE='+json.dumps({'pinn_rmse':p['rmse'],'crystal':c,'diffusion':d}))
print("LIVE_VERIFIED="+json.dumps({"rows":b["rows"],"evaluated":r["evaluated"],"feasible":r["feasible"],"returned":len(r["candidates"]),"ensemble":b["ensemble"],"coverage":b["test_coverage"],"simulation":True,"graph":True}))
