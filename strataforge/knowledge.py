"""Small auditable evidence graph; optional bounded public literature metadata retrieval."""
import json,os
from urllib.parse import urlencode
from urllib.request import urlopen,Request
NODES=[{'id':'uci','type':'dataset','label':'Yeh concrete compressive strength','url':'https://doi.org/10.24432/C5PK67'},{'id':'paper','type':'paper','label':'Modeling of strength of high-performance concrete using artificial neural networks','url':'https://doi.org/10.1016/S0008-8846(98)00165-3'},{'id':'strength','type':'property','label':'Measured compressive strength (MPa)'},{'id':'mix','type':'formulation','label':'Seven ingredients and curing age'},{'id':'carbon','type':'assumption','label':'Scenario carbon coefficients; not EPDs'}]
EDGES=[['paper','describes','uci'],['uci','measures','strength'],['uci','contains','mix'],['mix','screened_using','carbon']]
def graph():return {'nodes':NODES,'edges':EDGES,'scope':'Curated seed graph, not millions of papers or patents'}
def search(query):
    params={'search':query,'per_page':5,'select':'id,display_name,publication_year,doi,cited_by_count'}
    if os.getenv('OPENALEX_API_KEY'):params['api_key']=os.environ['OPENALEX_API_KEY']
    url='https://api.openalex.org/works?'+urlencode(params)
    with urlopen(Request(url,headers={'User-Agent':'StrataForge/0.1'}),timeout=12) as r: d=json.loads(r.read(250000))
    return [{'id':w.get('id'),'title':w.get('display_name'),'year':w.get('publication_year'),'doi':w.get('doi'),'citations':w.get('cited_by_count')} for w in d.get('results',[])]
