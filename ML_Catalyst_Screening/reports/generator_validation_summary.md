# Generative Model Validation

## Metrics

- Validity: 1.000
- Uniqueness: 1.000
- Novelty: 1.000
- Relative diversity: 0.973
- Element JS divergence: 0.122
- Mean nearest-train distance: 2.287

## Interpretation

Validity checks whether generated formulas are chemically parsable and use real element symbols. Uniqueness checks whether the generator repeatedly produces the same candidate. Novelty checks whether generated candidates are absent from the Catalysis-Hub/SUNCAT training set. Diversity is measured by pairwise distances in composition descriptor space, and relative diversity compares generated diversity against the training-set diversity. Element JS divergence measures how closely the generated element distribution follows the training distribution; lower values indicate closer distributional similarity.

These metrics evaluate generator quality, not final HER activity. The generated candidates still require surrogate prediction and DFT validation before being claimed as promising HER catalysts.
