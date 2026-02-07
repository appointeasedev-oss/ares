# AXON

AXON is an experimental, self-improving language model that is trained from scratch and hosted entirely on GitHub. It focuses on a fast feedback loop: train, evaluate, adjust, and scale.

## What this repo provides
- A small transformer model built from scratch in PyTorch.
- Training + evaluation scripts.
- An auto-improvement loop that adjusts hyperparameters and model scale.
- A lightweight dashboard for progress snapshots.
- GitHub Actions workflows for CI, training, evaluation, improvement, and Pages deploy.

> **Note:** AXON is an experiment. Self-modifying systems are inherently risky; this repository keeps improvements scoped to config + model scale updates.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m axon.train --config configs/axon.yaml
python -m axon.evaluate --config configs/axon.yaml
python -m axon.improver --config configs/axon.yaml
python -m axon.api --config configs/axon.yaml
```

## Dashboard
The static dashboard lives in `docs/index.html`. The evaluation step writes `reports/metrics.json` and the dashboard reads it for status.

## Repository layout
```
configs/          # YAML configuration
src/axon/         # Core model, training, evaluation, improvement logic
reports/          # Generated metrics and summaries
docs/             # Static dashboard (GitHub Pages)
.github/workflows # Automation
```

## License
MIT
