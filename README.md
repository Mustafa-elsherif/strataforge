# StrataForge

**Searches for concrete mixes that are strong enough, cheaper and lighter on carbon, and says how sure it is.**

[**Open the demo**](https://strataforge-demo.onrender.com) · [API](https://strataforge-demo.onrender.com/docs) · [Architecture](docs/ARCHITECTURE.md) · [Science](docs/SCIENCE.md) · [Data](docs/DATA.md)

*The demo runs on a free server that sleeps. The first visit takes about a minute.*

Say how strong the concrete must be, and how much it may cost and emit. StrataForge tries thousands of mixes, drops those unlike anything that was ever measured, and shows the ones that cannot be improved in one respect without losing in another.

## What was measured

Strength is learned from 1,030 laboratory tests published by UCI. Mixes with the same recipe were kept on one side of the split, so the test holds only recipes that the model never saw.

![Error on recipes that it never saw. Mean absolute error in MPa on 192 tests. Shorter is better.](docs/diagrams/results.webp)

| Model | Mean error on 192 unseen tests |
|---|---:|
| Ridge regression | 7.74 MPa |
| Network that must respect physics | 6.71 MPa |
| Gradient boosting | 4.18 MPa |
| Extra trees | 4.12 MPa |
| **The ensemble in use** | **3.99 MPa** (R² 0.882) |

Its 90% ranges held the truth 96.9% of the time on these tests. That promise does not extend to mixes that the search itself picked. [Full report](benchmarks/measured-report.json).

Beside it are three smaller studies, each with a report in [`benchmarks/`](benchmarks):

| Study | Result |
|---|---|
| Graph network, vibration of crystals (Matbench) | Mean error 84.8 cm⁻¹, against 299.1 for always guessing the median |
| Network that solves the heat equation | Error 0.00025 against the exact solution |
| Diffusion model that proposes mixes | 223 of 512 pass the first checks |

## How it works

![How it works. 1,030 tests: Real concrete, grouped by recipe. Ensemble: Strength, with a range. Search: Thousands of mixes. Limits: Unlike anything ever measured? (Dropped). Best trade-offs: None can improve without losing something.](docs/diagrams/how-it-works.webp)

## Run it

```sh
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m scripts.acquire_data                    # the UCI tests, checked by hash
python -m scripts.benchmark
uvicorn strataforge.api:app --port 8000           # then open http://localhost:8000
python -m pytest -q
```

Without internet, `STRATAFORGE_FIXTURE=1` runs it on made-up data that is marked as such.

## What it is not

No mix from here has been made in a laboratory, and none may be built with. The data hold strength only: nothing on durability, fire or how easily a mix pours. Costs and carbon factors are examples that you can change, not quotes or certified declarations.

Made by [Mustafa ElSherif](https://github.com/Mustafa-elsherif). Data and libraries keep their own licences.
