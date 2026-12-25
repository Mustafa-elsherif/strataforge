"""Bounded deterministic evidence review; optional server-configured LLM, no tools or execution."""
import os,json
from urllib.request import urlopen,Request
from threading import Lock
LOCK=Lock()
def provider_status():
    return 'configured, not automatically verified' if os.getenv('STRATAFORGE_LLM_KEY') and os.getenv('STRATAFORGE_LLM_MODEL') and os.getenv('STRATAFORGE_ENABLE_PAID_LLM')=='1' else 'not configured; deterministic review active'
def review(result):
    core=dict(agents=result.get('agents',[]),candidate_count=len(result.get('candidates',[])),limits=result.get('limitations','No candidates.'),mode='deterministic',lab_validation_required=True)
    key=os.getenv('STRATAFORGE_LLM_KEY');model=os.getenv('STRATAFORGE_LLM_MODEL')
    if not key or not model or os.getenv('STRATAFORGE_ENABLE_PAID_LLM')!='1':return core
    if not LOCK.acquire(blocking=False):return dict(core,provider_status='busy')
    try:
        evidence={'candidate_count':core['candidate_count'],'evaluated':result.get('evaluated',0),'feasible':result.get('feasible',0),'limits':core['limits']}
        body={'model':model,'messages':[{'role':'system','content':'You are a concrete materials research reviewer. Summarize uncertainty and validation needs only. Never propose synthesis instructions, new chemical formulas, market prices, safety certification, or patent claims. Separate evidence from assumptions.'},{'role':'user','content':json.dumps(evidence)}],'max_tokens':250}
        req=Request('https://api.openai.com/v1/chat/completions',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
        with urlopen(req,timeout=15) as r:d=json.loads(r.read(250000))
        text=d['choices'][0]['message']['content']
        return dict(core,mode='LLM-assisted review',commentary=str(text)[:2000],provider_status='response received; unverified narrative')
    except (OSError,ValueError,KeyError,IndexError,TypeError):return dict(core,provider_status='unavailable')
    finally:LOCK.release()
