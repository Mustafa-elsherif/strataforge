# StrataForge — Materials Discovery Engine
**Research prototype by Mustafa Elsherif.**

AI-assisted low-carbon concrete formulation screening with uncertainty-aware strength prediction and multi-objective optimization. This is not a claim of new material invention, structural certification, live market pricing, or laboratory validation.

## Run
```bash
python -m venv .venv
# activate the environment
pip install -r requirements-dev.txt
python -m scripts.acquire_data
python -m scripts.benchmark
uvicorn strataforge.api:app --host 127.0.0.1 --port 8000
```
Open http://localhost:8000; API docs `/docs`. Docker builds fetch the measured data and train on startup. To test without internet, `STRATAFORGE_FIXTURE=1 uvicorn strataforge.api:app` explicitly uses a synthetic fixture. Never treat fixture results as scientific evidence.

## Implemented
- Official UCI data ingestion, schema validation, hashes and source attribution.
- Recipe-group-disjoint split, Ridge baseline, ExtraTrees and histogram gradient boosting ensemble, split conformal intervals and nearest-neighbor OOD screening.
- Reproducible bounded candidate generation, non-dominated Pareto filtering, editable cost and emission scenario inputs, deterministic specialist modules.
- Illustrative phase-volume and elastic bound calculation; 3D schematic composition visualization, not atomic simulation.
- Curated evidence graph; optional OpenAlex metadata search; no bulk scraping or patent claims.
- Custom responsive laboratory UI, JSON exports, FastAPI, Docker, CI and Render deployment specification.

## Scientific limitations and roadmap
The dataset contains 1,030 measured concrete strengths, not material thermal resistance, durability, biodegradation or synthesis feasibility. Model uncertainty is marginal, not a guarantee on selected candidates. Costs and carbon coefficients are placeholders editable by the user, not current market quotes or verified EPDs. No construction use is approved. GNNs, PINNs, atomic diffusion models, validated multiphysics, full-text/patent ingestion, distributed graph storage, LLM agents and IP novelty review are **not implemented**. See [architecture](docs/ARCHITECTURE.md) and [data](docs/DATA.md).

## Tests
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q`

Project code rights reserved pending owner's license choice. Third-party licenses apply separately.
