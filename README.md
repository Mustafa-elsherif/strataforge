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
Open http://localhost:8000 or the [cloud demo](https://strataforge-demo.onrender.com); API docs `/docs`. Docker builds fetch the measured data and train on startup. To test without internet, `STRATAFORGE_FIXTURE=1 uvicorn strataforge.api:app` explicitly uses a synthetic fixture. Never treat fixture results as scientific evidence.

## Implemented
- Official UCI data ingestion, schema validation, hashes and source attribution.
- Recipe-group-disjoint split, Ridge baseline, ExtraTrees and histogram gradient boosting ensemble, split conformal intervals and nearest-neighbor OOD screening.
- Reproducible bounded candidate generation, non-dominated Pareto filtering, editable cost and emission scenario inputs, deterministic specialist modules.
- Illustrative phase-volume and elastic bound calculation; 3D schematic composition visualization, not atomic simulation.
- Curated evidence graph; optional OpenAlex metadata search; no bulk scraping or patent claims.
- Custom responsive laboratory UI, JSON exports, FastAPI, Docker, CI and Render deployment specification.

## Verified measured benchmark
GitHub Actions trained on 653 rows, calibrated on 185 and tested on 192 recipe-group-disjoint rows, using the UCI 1,030 measured experiments. The ensemble achieved MAE 3.9902 MPa, RMSE 5.3150 MPa and R² 0.8821. The 90% nominal split-conformal interval covered 96.875% of the held-out rows; this does not imply coverage for optimizer-selected recipes. [Report](benchmarks/measured-report.json) · [data provenance](benchmarks/data-provenance.json) · [CI](https://github.com/Mustafa-elsherif/strataforge/actions/runs/51759265668). Browser checks passed desktop and mobile against the explicitly synthetic test fixture.

## v0.2 Scientific Studio
Apple-inspired original light interface with native system fonts, adaptive two-stage screening, physics-inspired monotonic neural comparator, analytical thermal model, public monthly market indices, optional LLM research review, and offline PINN/GNN/DDPM workflows. See [scientific tracks](docs/SCIENCE.md). Upstream MatterGen is documented but not installed or executed. No market quotes, universal carbon factors or validated material thermal properties are claimed.

## Scientific research results
GNN on Matbench phonons: MAE 84.77 cm⁻¹ versus median baseline 299.12 (custom formula-group holdout). Heat PINN: RMSE 0.0002505 against dimensionless analytical reference. Concrete DDPM: 223/512 samples pass initial constraints. See [science report](docs/SCIENCE.md), [workflow](https://github.com/Mustafa-elsherif/strataforge/actions/runs/51760515317), and `benchmarks/`. Separate optional MatterGen local adapter and offline small open-weight LLM reviewer are provided; neither implies production-grade agents or validated novel materials.

## Scientific limitations and roadmap
The dataset contains 1,030 measured concrete strengths, not material thermal resistance, durability, biodegradation or synthesis feasibility. Model uncertainty is marginal, not a guarantee on selected candidates. Costs and carbon coefficients are placeholders editable by the user, not current market quotes or verified EPDs. No construction use is approved. GNN, PINN and formulation DDPM have separate research workflows; atomic diffusion, validated multiphysics, full-text/patent ingestion, distributed graph storage, autonomous LLM agents and IP novelty review remain unverified or absent. See [architecture](docs/ARCHITECTURE.md) and [data](docs/DATA.md).

## Tests
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q`

Project code rights reserved pending owner's license choice. Third-party licenses apply separately.
