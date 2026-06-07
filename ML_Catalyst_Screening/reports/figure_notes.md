# Figure Notes

Generated from Catalysis-Hub/SUNCAT HER data and the VAE-style candidate generator.

## Dataset Summary

- Training samples: 1150 Catalysis-Hub HER rows
- Generated candidates: 200
- Formula-valid generated candidates: 200 / 200
- Novel generated candidates: 200 / 200
- DFT label range: -7.51 to 4.07 eV
- Mean DFT label: -1.64 eV

## Figures

### `fig0_summary_panel`

Four-panel summary figure for the main report. Panel A shows the DFT `Delta G_H*` label distribution and marks the HER optimum at 0 eV. Panel B compares element coverage between the training set and generated candidates. Panel C projects composition descriptors into a two-dimensional PCA space to show whether generated candidates lie near or beyond the training chemical space. Panel D summarizes novelty filtering.

Suggested caption:

> Summary of the Catalysis-Hub HER dataset and VAE-generated catalyst candidates. The training set contains 1150 DFT adsorption-energy samples. Generated candidates preserve dominant elemental motifs while also occupying new regions of composition descriptor space. All 200 generated candidates pass the novelty filter against the training database.

### `fig1_delta_g_distribution`

Single-panel label distribution. Use this to motivate why HER screening targets candidates near `Delta G_H* = 0 eV`.

### `fig2_element_coverage`

Compares normalized element frequency in the original dataset and generated candidates. This is useful for showing that the generator learned common chemical motifs from the SUNCAT/Catalysis-Hub training set.

### `fig3_chemical_space_pca`

PCA projection of composition descriptors. Use this figure to argue that generated candidates are not exact copies of training samples and can explore nearby/expanded composition space.

### `fig4_novelty_and_facets`

Shows novelty-filter results and facet distribution. This is useful for connecting your part of the project to the next team member's screening step.

## Important Interpretation

These figures support the generator part of the workflow, not final catalyst discovery. The generated candidates should be treated as candidates for downstream surrogate prediction and DFT validation. The novelty filter confirms that generated formula/surface/facet/site combinations are absent from the current training database, but it does not prove thermodynamic stability or synthetic feasibility.
