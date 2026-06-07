# ML Catalyst Screening

HER candidate generation workflow using Catalysis-Hub/SUNCAT data and a VAE.

This folder focuses on your part of the team project:

1. Use Catalysis-Hub/SUNCAT strict single-`H*` adsorption data as the training set.
2. Train a composition VAE on element-fraction vectors derived from catalyst formulas.
3. Generate new candidate formulas, then attach valid `surface/facet/site` values sampled from the database.
4. Flag candidates that already exist in the training database.

## Setup

```bash
cd /home/sowon-desktop/ML_Catalyst_Screening
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`matminer` is optional if you want to extend the descriptor set further. The current workflow uses `pymatgen` as the property source for elemental descriptors, alongside `numpy`, `pandas`, `requests`, `scikit-learn`, and `joblib`.

The current generator does not operate on raw formula strings. It converts each composition into an element-fraction vector, learns a latent distribution with an encoder/decoder VAE, and decodes sampled latent points back into stoichiometric formulas.

## Run Your Part

Fetch HER data from Catalysis-Hub:

```bash
python scripts/run_pipeline.py fetch --limit 1200
```

Train VAE and generate novel candidates:

```bash
python scripts/run_pipeline.py train-vae --epochs 100
python scripts/run_pipeline.py generate --n 200
```

Or run all three steps:

```bash
python scripts/vae_only.py --limit 1200 --epochs 100 --n 200
```

Outputs are written to:

- `data/raw/cathub_her.csv`
- `data/processed/generated_candidates.csv`
- `models/candidate_vae.joblib`

Generate analysis figures:

```bash
python scripts/make_figures.py
```

Evaluate the generator:

```bash
python scripts/evaluate_generator.py
```

Figures and captions are saved in:

- `reports/figures/`
- `reports/figure_notes.md`
- `reports/generator_metrics.csv`
- `reports/generator_validation_summary.md`

Downstream HER regression and DFT validation are not included in the current codepath. This repository now focuses on data fetch, PCA-based feature analysis, composition-VAE training, candidate generation, and generator evaluation.
