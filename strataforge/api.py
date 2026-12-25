import os
from pathlib import Path
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI,HTTPException,Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field,ConfigDict
from . import __version__
from .data import fixture,validate,FEATURES
from .model import Predictor
from .discovery import discover,DEFAULT_COST,DEFAULT_CARBON
from .physics import simulate
from .knowledge import graph,search
from .scientific import thermal_reference
from .layered import layered_heat
from .molecular import molecule_report
from .market import market_snapshot
from .agents import review, provider_status
from .limits import BodyLimit
from .learned import available_models, pinn, crystal_cases, crystal_predict, diffusion_screen

class Request(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    target_mpa:float=Field(35,ge=5,le=80)
    age_days:int=Field(28,ge=1,le=365)
    max_cost:float=Field(150,gt=0,le=1000)
    max_carbon:float=Field(350,gt=0,le=2000)
    count:int=Field(1500,ge=100,le=3000)
    seed:int=Field(42,ge=0,le=2147483647)
    cost:list[float]=Field(default_factory=lambda:DEFAULT_COST.copy(),min_length=7,max_length=7)
    carbon:list[float]=Field(default_factory=lambda:DEFAULT_CARBON.copy(),min_length=7,max_length=7)
class SimRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    masses:list[float]=Field(min_length=7,max_length=7)

class ThermalRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    diffusivity:float=Field(.000001,ge=.00000001,le=.0001)
    thickness:float=Field(.15,ge=.01,le=1)
    seconds:float=Field(3600,ge=0,le=86400)
    amplitude:float=Field(20,ge=0,le=80)
class LayeredRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    thickness_m:list[float]=Field(default_factory=lambda:[.075,.075],min_length=2,max_length=4)
    conductivity:list[float]=Field(default_factory=lambda:[1.4,.25],min_length=2,max_length=4)
    volumetric_capacity:list[float]=Field(default_factory=lambda:[2_000_000,1_000_000],min_length=2,max_length=4)
    seconds:float=Field(3600,gt=0,le=86400)
    initial_c:float=Field(20,ge=0,le=80)
    left_c:float=Field(40,ge=0,le=100)
    right_c:float=Field(20,ge=0,le=100)
class LearnedThermalRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    time:float=Field(.5,ge=0,le=1)
class DiffusionRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    count:int=Field(128,ge=16,le=256)
    seed:int=Field(42,ge=0,le=2147483647)
    target_mpa:float=Field(20,ge=5,le=80)
    age_days:int=Field(28,ge=1,le=365)
    max_cost:float=Field(150,gt=0,le=1000)
    max_carbon:float=Field(350,gt=0,le=2000)
class ReviewRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    target_mpa:float=Field(25,ge=5,le=80)
    age_days:int=Field(28,ge=1,le=365)
    max_cost:float=Field(150,gt=0,le=1000)
    max_carbon:float=Field(350,gt=0,le=2000)

def create_app(data_path=None,fixture_mode=False):
    @asynccontextmanager
    async def lifespan(app):
        path=Path(data_path or os.getenv('STRATAFORGE_DATA','data/concrete.csv'))
        if fixture_mode or os.getenv('STRATAFORGE_FIXTURE')=='1': df=fixture();source='SYNTHETIC TEST FIXTURE — NOT MEASURED'
        elif path.exists():df=validate(pd.read_csv(path),measured=True);source='UCI measured concrete compressive strength, DOI 10.24432/C5PK67'
        else:raise RuntimeError('Measured dataset missing: run python -m scripts.acquire_data; fixture mode explicitly opt-in')
        app.state.model=Predictor(df,source);yield
    app=FastAPI(title='StrataForge Materials Discovery',version=__version__,lifespan=lifespan)
    app.add_middleware(BodyLimit,max_bytes=64_000)
    @app.get('/health')
    def health():return {'status':'ok','version':__version__,'source':app.state.model.source}
    @app.get('/api/benchmark')
    def benchmark():return app.state.model.report
    @app.post('/api/discover')
    def run(r:Request):
        if any(x<0 or x>10000 for x in r.cost+r.carbon):raise HTTPException(422,'Scenario coefficients must be in [0, 10000]')
        result=discover(app.state.model,r.target_mpa,r.age_days,r.max_cost,r.max_carbon,r.count,r.seed,r.cost,r.carbon)
        result['source']=app.state.model.source;return result
    @app.post('/api/simulate')
    def simulation(r:SimRequest):
        try:return simulate(r.masses)
        except ValueError as e:raise HTTPException(422,str(e)) from e
    @app.post('/api/thermal')
    def thermal(r:ThermalRequest):return thermal_reference(r.diffusivity,r.thickness,r.seconds,r.amplitude)
    @app.get('/api/market')
    def market():return market_snapshot()
    @app.post('/api/layered')
    def layer_sim(r:LayeredRequest):
        try:return layered_heat(r.thickness_m,r.conductivity,r.volumetric_capacity,r.seconds,r.initial_c,r.left_c,r.right_c)
        except ValueError as e:raise HTTPException(422,str(e)) from e
    @app.get('/api/molecule')
    def molecule():
        try:return molecule_report()
        except FileNotFoundError as e:raise HTTPException(503,'Molecular research results not yet installed') from e
    @app.get('/api/models')
    def learned_models():return available_models()
    @app.post('/api/pinn')
    def learned_heat(r:LearnedThermalRequest):
        try:return pinn(r.time)
        except FileNotFoundError as e:raise HTTPException(503,'Research model export unavailable') from e
    @app.get('/api/crystals')
    def crystals():
        try:return crystal_cases()
        except FileNotFoundError as e:raise HTTPException(503,'Research model export unavailable') from e
    @app.get('/api/crystals/{index}')
    def crystal(index:int):
        try:return crystal_predict(index)
        except IndexError as e:raise HTTPException(404,'Unknown held-out case') from e
        except FileNotFoundError as e:raise HTTPException(503,'Research model export unavailable') from e
    @app.post('/api/diffusion')
    def learned_diffusion(r:DiffusionRequest):
        if 'SYNTHETIC' in app.state.model.source:raise HTTPException(503,'Measured-data screening required')
        try:return diffusion_screen(app.state.model,r.count,r.seed,r.age_days,r.target_mpa,r.max_cost,r.max_carbon)
        except FileNotFoundError as e:raise HTTPException(503,'Research model export unavailable') from e
    @app.get('/api/capabilities')
    def caps():return {'version':__version__,'llm':provider_status(),'physics':'monotonic strength comparator and analytical heat equation','crystal':'held-out graph inference when export installed','diffusion':'concrete recipe DDPM when export installed','cost':'scenario estimates, not quotes'}
    @app.post('/api/review')
    def agent_review(r:ReviewRequest):
        result=discover(app.state.model,r.target_mpa,r.age_days,r.max_cost,r.max_carbon,1000,42)
        return review(result)
    @app.get('/api/graph')
    def knowledge():return graph()
    @app.get('/api/literature')
    def literature(q:str=Query(min_length=3,max_length=100)):
        try:return {'results':search(q),'source':'OpenAlex metadata; not full-text or verified claims'}
        except (OSError,ValueError,TimeoutError) as e:raise HTTPException(503,'Literature provider unavailable') from e
    root=Path(__file__).parent/'static';app.mount('/static',StaticFiles(directory=root),name='static')
    @app.api_route('/',methods=['GET','HEAD'],include_in_schema=False)
    def index():return FileResponse(root/'index.html')
    return app
app=create_app()
