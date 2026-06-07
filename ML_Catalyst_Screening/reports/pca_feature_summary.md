# PCA Feature Analysis

## Dataset
- Source: `data/raw/cathub_her.csv` (Catalysis-Hub snapshot in this repository)
- Rows analyzed: 422
- Engineered features: 42

## Explained Variance
- PC1: 0.3976 (cumulative 0.3976)
- PC2: 0.1087 (cumulative 0.5063)
- PC3: 0.0901 (cumulative 0.5964)
- PC4: 0.0758 (cumulative 0.6722)
- PC5: 0.0560 (cumulative 0.7282)

## Dominant Features
- PC1 top contributors:
  - `period_min`: 0.2437
  - `period_mean`: 0.2425
  - `radius_pm_min`: 0.2385
  - `facet_num`: 0.2361
  - `radius_pm_mean`: 0.2353
- PC2 top contributors:
  - `eneg_std`: 0.3587
  - `hydrogen_fraction`: 0.3348
  - `facet_other`: 0.3232
  - `eneg_max`: 0.2814
  - `is_oxide`: 0.2506

## Features Most Correlated With H* Adsorption
- `group_min`: corr(delta_G_H*, feature) = 0.4223
- `group_mean`: corr(delta_G_H*, feature) = 0.3885
- `eneg_std`: corr(delta_G_H*, feature) = -0.2556
- `atomic_number_max`: corr(delta_G_H*, feature) = 0.2469
- `oxygen_fraction`: corr(delta_G_H*, feature) = -0.2429
- `facet_110`: corr(delta_G_H*, feature) = -0.2251
- `radius_pm_mean`: corr(delta_G_H*, feature) = 0.2159
- `radius_pm_max`: corr(delta_G_H*, feature) = 0.2139

## Near-Ideal H* Candidates In Current Dataset
- `Cr6Tc6` | facet `101` | delta_G_H* = -0.0057 eV
- `Cr3Zr9` | facet `111` | delta_G_H* = 0.0149 eV
- `Cu9In3` | facet `111` | delta_G_H* = -0.0177 eV
- `Mo6Re6` | facet `101` | delta_G_H* = -0.0224 eV
- `Pd6Zn6` | facet `101` | delta_G_H* = 0.0239 eV
- `Bi3Pd9` | facet `111` | delta_G_H* = -0.0258 eV
- `Y3Zn9` | facet `111` | delta_G_H* = -0.0430 eV
- `Mn6W6` | facet `101` | delta_G_H* = 0.0500 eV
- `Fe7MoC2H8NO2S10` | facet `E0` | delta_G_H* = -0.0532 eV
- `Fe6Ta6` | facet `101` | delta_G_H* = 0.0581 eV
