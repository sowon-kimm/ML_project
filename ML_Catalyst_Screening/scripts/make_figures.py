#!/usr/bin/env python
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.cathub_client import filter_strict_hstar_rows
from src.features import fallback_composition_features, parse_formula
from src.config import RAW_HER_PATH, GENERATED_PATH, REPORT_DIR, ensure_dirs


FIG_DIR = REPORT_DIR / "figures"
_MILLER_RE = re.compile(r"^\d{3}$|^\d{2}-\d{2}$|^\d{4}$")


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )


def element_counts(formulas: pd.Series) -> Counter[str]:
    counts: Counter[str] = Counter()
    for formula in formulas.dropna().astype(str):
        counts.update(parse_formula(formula).keys())
    return counts


def descriptor_matrix(formulas: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([fallback_composition_features(str(f)) for f in formulas]).fillna(0.0)


def canonical_facet(value: str) -> str:
    facet = str(value).strip()
    return facet if _MILLER_RE.match(facet) else "nonstandard"


def save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_delta_g(raw: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    values = raw["delta_g_h"].dropna().astype(float)
    ax.hist(values, bins=40, color="#4776B4", edgecolor="white", linewidth=0.4)
    ax.axvline(0, color="#C43D3D", linewidth=1.4, label=r"ideal $\Delta G_{H*}=0$")
    ax.set_xlabel(r"DFT $\Delta G_{H*}$ / eV")
    ax.set_ylabel("Count")
    ax.set_title("Catalysis-Hub H* adsorption labels")
    ax.legend(frameon=False)
    ax.text(
        0.03,
        0.95,
        f"n = {len(values)}",
        transform=ax.transAxes,
        va="top",
        ha="left",
    )
    save(fig, "fig1_delta_g_distribution")


def plot_element_coverage(raw: pd.DataFrame, gen: pd.DataFrame) -> None:
    train_counts = element_counts(raw["chemicalComposition"])
    gen_counts = element_counts(gen["chemicalComposition"])
    elements = [el for el, _ in train_counts.most_common(14)]
    x = np.arange(len(elements))
    train_vals = np.array([train_counts[e] for e in elements], dtype=float)
    gen_vals = np.array([gen_counts[e] for e in elements], dtype=float)
    train_vals = train_vals / max(train_vals.sum(), 1)
    gen_vals = gen_vals / max(gen_vals.sum(), 1)

    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    width = 0.38
    ax.bar(x - width / 2, train_vals, width=width, color="#4E79A7", label="Training")
    ax.bar(x + width / 2, gen_vals, width=width, color="#F28E2B", label="Generated")
    ax.set_xticks(x)
    ax.set_xticklabels(elements)
    ax.set_ylabel("Normalized frequency")
    ax.set_title("Element coverage")
    ax.legend(frameon=False)
    save(fig, "fig2_element_coverage")


def plot_chemical_space(raw: pd.DataFrame, gen: pd.DataFrame) -> None:
    train_x = descriptor_matrix(raw["chemicalComposition"])
    gen_x = descriptor_matrix(gen["chemicalComposition"])
    cols = train_x.columns.tolist()
    x_all = pd.concat([train_x[cols], gen_x[cols]], ignore_index=True)
    x_scaled = StandardScaler().fit_transform(x_all)
    coords = PCA(n_components=2, random_state=42).fit_transform(x_scaled)
    train_coords = coords[: len(train_x)]
    gen_coords = coords[len(train_x) :]

    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.scatter(train_coords[:, 0], train_coords[:, 1], s=10, alpha=0.28, color="#4E79A7", label="Training")
    ax.scatter(gen_coords[:, 0], gen_coords[:, 1], s=18, alpha=0.85, color="#F28E2B", label="Generated")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Composition descriptor space")
    ax.legend(frameon=False)
    save(fig, "fig3_chemical_space_pca")


def plot_novelty_and_facets(raw: pd.DataFrame, gen: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))

    novelty = gen["is_novel"].astype(bool).value_counts().reindex([True, False], fill_value=0)
    axes[0].bar(["Novel", "Known"], novelty.values, color=["#59A14F", "#B0B0B0"])
    axes[0].set_ylabel("Generated candidates")
    axes[0].set_title("Novelty filter")
    for i, value in enumerate(novelty.values):
        axes[0].text(i, value + max(novelty.values) * 0.02, str(int(value)), ha="center", va="bottom")

    train_facets = raw["facet"].fillna("").astype(str).map(canonical_facet).value_counts()
    gen_facets = gen["facet"].fillna("").astype(str).map(canonical_facet).value_counts()
    facets = train_facets.index.tolist()
    facets = [facet for facet in facets if facet != "nonstandard"][:7]
    if train_facets.get("nonstandard", 0) or gen_facets.get("nonstandard", 0):
        facets.append("nonstandard")
    x = np.arange(len(facets))
    train_vals = np.array([train_facets.get(f, 0) for f in facets], dtype=float)
    gen_vals = np.array([gen_facets.get(f, 0) for f in facets], dtype=float)
    train_vals = train_vals / max(train_vals.sum(), 1)
    gen_vals = gen_vals / max(gen_vals.sum(), 1)
    width = 0.38
    axes[1].bar(x - width / 2, train_vals, width=width, color="#4E79A7", label="Training")
    axes[1].bar(x + width / 2, gen_vals, width=width, color="#F28E2B", label="Generated")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(facets, rotation=35, ha="right")
    axes[1].set_ylabel("Normalized frequency")
    axes[1].set_title("Facet distribution")
    axes[1].legend(frameon=False)

    fig.tight_layout()
    save(fig, "fig4_novelty_and_facets")


def plot_summary(raw: pd.DataFrame, gen: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))

    values = raw["delta_g_h"].dropna().astype(float)
    axes[0, 0].hist(values, bins=40, color="#4776B4", edgecolor="white", linewidth=0.3)
    axes[0, 0].axvline(0, color="#C43D3D", linewidth=1.2)
    axes[0, 0].set_xlabel(r"DFT $\Delta G_{H*}$ / eV")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title("A. H* adsorption labels")

    train_counts = element_counts(raw["chemicalComposition"])
    gen_counts = element_counts(gen["chemicalComposition"])
    elements = [el for el, _ in train_counts.most_common(10)]
    x = np.arange(len(elements))
    train_vals = np.array([train_counts[e] for e in elements], dtype=float)
    gen_vals = np.array([gen_counts[e] for e in elements], dtype=float)
    train_vals /= max(train_vals.sum(), 1)
    gen_vals /= max(gen_vals.sum(), 1)
    axes[0, 1].bar(x - 0.19, train_vals, width=0.38, color="#4E79A7", label="Training")
    axes[0, 1].bar(x + 0.19, gen_vals, width=0.38, color="#F28E2B", label="Generated")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(elements)
    axes[0, 1].set_ylabel("Normalized frequency")
    axes[0, 1].set_title("B. Element coverage")
    axes[0, 1].legend(frameon=False)

    train_x = descriptor_matrix(raw["chemicalComposition"])
    gen_x = descriptor_matrix(gen["chemicalComposition"])
    x_all = pd.concat([train_x, gen_x], ignore_index=True)
    coords = PCA(n_components=2, random_state=42).fit_transform(StandardScaler().fit_transform(x_all))
    train_coords = coords[: len(train_x)]
    gen_coords = coords[len(train_x) :]
    axes[1, 0].scatter(train_coords[:, 0], train_coords[:, 1], s=8, alpha=0.25, color="#4E79A7", label="Training")
    axes[1, 0].scatter(gen_coords[:, 0], gen_coords[:, 1], s=16, alpha=0.85, color="#F28E2B", label="Generated")
    axes[1, 0].set_xlabel("PC1")
    axes[1, 0].set_ylabel("PC2")
    axes[1, 0].set_title("C. Composition space")
    axes[1, 0].legend(frameon=False)

    novelty = gen["is_novel"].astype(bool).value_counts().reindex([True, False], fill_value=0)
    axes[1, 1].bar(["Novel", "Known"], novelty.values, color=["#59A14F", "#B0B0B0"])
    axes[1, 1].set_ylabel("Generated candidates")
    axes[1, 1].set_title("D. Novelty filter")
    for i, value in enumerate(novelty.values):
        axes[1, 1].text(i, value + max(novelty.values) * 0.02, str(int(value)), ha="center", va="bottom")

    fig.tight_layout()
    save(fig, "fig0_summary_panel")


def main() -> None:
    ensure_dirs()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw = filter_strict_hstar_rows(pd.read_csv(RAW_HER_PATH))
    gen = pd.read_csv(GENERATED_PATH)
    set_style()
    plot_summary(raw, gen)
    plot_delta_g(raw)
    plot_element_coverage(raw, gen)
    plot_chemical_space(raw, gen)
    plot_novelty_and_facets(raw, gen)
    print(f"saved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
