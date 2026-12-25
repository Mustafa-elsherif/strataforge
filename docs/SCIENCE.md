# Scientific research tracks
- Concrete: UCI experimental compressive strength. The monotonic composition network is a physics-inspired comparator, not a PDE PINN.
- Heat PINN: PyTorch autograd residual of dimensionless 1D heat equation, exact initial and boundary constraints, compared against an analytical solution. Does not establish measured material heat resistance.
- GNN: Matbench phonons, 1,265 original structures; filtered to ordered structures with at most 48 sites. Custom reduced-formula group holdout, not official folds. Targets computed with DFPT, not lab measurements. Cite Dunn et al., 2020 (https://doi.org/10.1038/s41524-020-00406-3) and Miranda et al., 2018 (https://doi.org/10.1038/sdata.2018.65); dataset via matminer.
- DDPM: trained on UCI concrete recipe vectors only. Evaluates mathematical screening pass rates, not predictive performance, novel material or synthesis. Optional upstream MatterGen integration is documented separately, not executed.
- Market: BLS/FRED monthly US producer indices, not supplier quotes. Carbon must use verified product-specific EPDs with declared units and boundary; EC3 links are provided, no paid access assumed.
- LLM review: optional server-side OpenAI-compatible configured model, only summarizes non-confidential aggregate evidence. No key is stored in the repository. No paid inference enabled by default.
