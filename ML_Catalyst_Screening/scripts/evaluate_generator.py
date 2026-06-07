#!/usr/bin/env python
from __future__ import annotations

import csv
import itertools
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from src.cathub_client import filter_strict_hstar_rows
from src.config import GENERATED_PATH, RAW_HER_PATH, REPORT_DIR, ensure_dirs
from src.features import canonical_candidate, fallback_composition_features, parse_formula
from src.vae import ELEMENTS


def is_valid_formula(formula: str) -> bool:
    parsed = parse_formula(str(formula))
    if not parsed:
        return False
    if any(element not in ELEMENTS for element in parsed):
        return False
    return all(0 < amount <= 100 for amount in parsed.values()) and sum(parsed.values()) <= 300


def element_distribution(formulas: pd.Series, elements: list[str]) -> np.ndarray:
    counts: Counter[str] = Counter()
    for formula in formulas.dropna().astype(str):
        counts.update(parse_formula(formula).keys())
    values = np.array([counts[element] for element in elements], dtype=float)
    if values.sum() == 0:
        return np.ones(len(elements), dtype=float) / len(elements)
    return values / values.sum()


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-12
    p = np.asarray(p, dtype=float) + eps
    q = np.asarray(q, dtype=float) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))
    return float(0.5 * (kl_pm + kl_qm))


def descriptor_matrix(formulas: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([fallback_composition_features(str(f)) for f in formulas]).fillna(0.0)


def mean_pairwise_distance(x: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    d = pairwise_distances(x, metric="euclidean")
    tri = d[np.triu_indices_from(d, k=1)]
    return float(tri.mean())


def evaluate(raw: pd.DataFrame, gen: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    generated_keys = gen.apply(canonical_candidate, axis=1)
    known_keys = set(raw.apply(canonical_candidate, axis=1))

    valid_mask = gen["chemicalComposition"].map(is_valid_formula)
    unique_count = generated_keys.nunique()
    novel_mask = ~generated_keys.isin(known_keys)

    train_desc = descriptor_matrix(raw["chemicalComposition"])
    gen_desc = descriptor_matrix(gen["chemicalComposition"])
    cols = train_desc.columns.tolist()
    scaler = StandardScaler().fit(pd.concat([train_desc[cols], gen_desc[cols]], ignore_index=True))
    train_x = scaler.transform(train_desc[cols])
    gen_x = scaler.transform(gen_desc[cols])

    nearest_train = pairwise_distances(gen_x, train_x).min(axis=1)
    internal_diversity = mean_pairwise_distance(gen_x)
    train_diversity = mean_pairwise_distance(train_x)

    elements = sorted(
        set(itertools.chain.from_iterable(parse_formula(str(f)).keys() for f in raw["chemicalComposition"].dropna()))
        | set(itertools.chain.from_iterable(parse_formula(str(f)).keys() for f in gen["chemicalComposition"].dropna()))
    )
    train_element_dist = element_distribution(raw["chemicalComposition"], elements)
    gen_element_dist = element_distribution(gen["chemicalComposition"], elements)
    jsd = js_divergence(train_element_dist, gen_element_dist)

    metrics = pd.DataFrame(
        [
            {"metric": "validity", "value": valid_mask.mean(), "description": "valid generated formulas / generated candidates"},
            {"metric": "uniqueness", "value": unique_count / len(gen), "description": "unique generated candidates / generated candidates"},
            {"metric": "novelty", "value": novel_mask.mean(), "description": "candidates absent from training DB / generated candidates"},
            {"metric": "internal_diversity", "value": internal_diversity, "description": "mean pairwise distance in composition descriptor space"},
            {"metric": "train_diversity", "value": train_diversity, "description": "training-set mean pairwise descriptor distance"},
            {"metric": "relative_diversity", "value": internal_diversity / train_diversity if train_diversity else 0.0, "description": "generated diversity / training diversity"},
            {"metric": "element_js_divergence", "value": jsd, "description": "Jensen-Shannon divergence between training and generated element distributions"},
            {"metric": "mean_nearest_train_distance", "value": float(nearest_train.mean()), "description": "average generated-to-nearest-training descriptor distance"},
            {"metric": "median_nearest_train_distance", "value": float(np.median(nearest_train)), "description": "median generated-to-nearest-training descriptor distance"},
        ]
    )

    per_candidate = gen.copy()
    per_candidate["valid_formula"] = valid_mask
    per_candidate["unique_candidate"] = ~generated_keys.duplicated()
    per_candidate["novel_candidate"] = novel_mask
    per_candidate["nearest_train_distance"] = nearest_train
    return metrics, per_candidate


def write_summary(metrics: pd.DataFrame) -> None:
    values = dict(zip(metrics["metric"], metrics["value"], strict=True))
    text = f"""# Generative Model Validation

## Metrics

- Validity: {values['validity']:.3f}
- Uniqueness: {values['uniqueness']:.3f}
- Novelty: {values['novelty']:.3f}
- Relative diversity: {values['relative_diversity']:.3f}
- Element JS divergence: {values['element_js_divergence']:.3f}
- Mean nearest-train distance: {values['mean_nearest_train_distance']:.3f}

## Interpretation

Validity checks whether generated formulas are chemically parsable and use real element symbols. Uniqueness checks whether the generator repeatedly produces the same candidate. Novelty checks whether generated candidates are absent from the Catalysis-Hub/SUNCAT training set. Diversity is measured by pairwise distances in composition descriptor space, and relative diversity compares generated diversity against the training-set diversity. Element JS divergence measures how closely the generated element distribution follows the training distribution; lower values indicate closer distributional similarity.

These metrics evaluate generator quality, not final HER activity. The generated candidates still require surrogate prediction and DFT validation before being claimed as promising HER catalysts.
"""
    (REPORT_DIR / "generator_validation_summary.md").write_text(text)


def main() -> None:
    ensure_dirs()
    raw = filter_strict_hstar_rows(pd.read_csv(RAW_HER_PATH))
    gen = pd.read_csv(GENERATED_PATH)
    metrics, per_candidate = evaluate(raw, gen)
    metrics.to_csv(REPORT_DIR / "generator_metrics.csv", index=False)
    per_candidate.to_csv(
        REPORT_DIR / "generated_candidate_validation.csv",
        index=False,
        quoting=csv.QUOTE_NONNUMERIC,
    )
    write_summary(metrics)
    print(metrics.to_string(index=False))
    print(f"saved metrics to {REPORT_DIR / 'generator_metrics.csv'}")


if __name__ == "__main__":
    main()
