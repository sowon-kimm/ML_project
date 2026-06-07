#!/usr/bin/env python
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mplcfg_"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.plotting import scatter_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.cathub_client import filter_strict_hstar_rows
from src.config import FEATURE_PATH, RAW_HER_PATH, REPORT_DIR, ensure_dirs
from src.features import build_feature_table


FIG_DIR = REPORT_DIR / "figures"
PCA_SCORE_PATH = REPORT_DIR / "pca_feature_scores.csv"
PCA_LOADING_PATH = REPORT_DIR / "pca_feature_loadings.csv"
PCA_VARIANCE_PATH = REPORT_DIR / "pca_explained_variance.csv"
PCA_SUMMARY_PATH = REPORT_DIR / "pca_feature_summary.md"


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 180,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def top_loadings(loadings: pd.DataFrame, component: str, n: int = 5) -> pd.DataFrame:
    ranked = loadings.assign(abs_value=loadings[component].abs()).sort_values("abs_value", ascending=False)
    return ranked[["feature", component]].head(n).reset_index(drop=True)


def make_scree_plot(variance_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.3, 3.1))
    ax.plot(
        variance_df["component"],
        variance_df["explained_variance_ratio"],
        marker="o",
        color="#2F5DAA",
        linewidth=1.6,
    )
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance ratio")
    ax.set_title("PCA scree plot")
    ax.set_ylim(bottom=0)
    save(fig, "fig5_pca_scree")


def make_pc_scatter(scores: pd.DataFrame, variance_df: pd.DataFrame) -> None:
    pc1_var = variance_df.loc[0, "explained_variance_ratio"] * 100
    pc2_var = variance_df.loc[1, "explained_variance_ratio"] * 100
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    sc = ax.scatter(
        scores["PC1"],
        scores["PC2"],
        c=scores["delta_g_h"],
        cmap="coolwarm",
        s=16,
        alpha=0.8,
        linewidths=0,
    )
    ax.set_xlabel(f"PC1 ({pc1_var:.1f}%)")
    ax.set_ylabel(f"PC2 ({pc2_var:.1f}%)")
    ax.set_title("Catalysis-Hub feature space")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(r"$\Delta G_{H*}$ / eV")
    save(fig, "fig6_pca_feature_space")


def make_loading_heatmap(loadings: pd.DataFrame) -> None:
    top_features = (
        loadings.assign(max_abs=loadings[["PC1", "PC2", "PC3"]].abs().max(axis=1))
        .sort_values("max_abs", ascending=False)
        .head(12)
        .reset_index(drop=True)
    )
    matrix = top_features[["PC1", "PC2", "PC3"]].to_numpy()

    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    im = ax.imshow(matrix, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["PC1", "PC2", "PC3"])
    ax.set_yticks(np.arange(len(top_features)))
    ax.set_yticklabels(top_features["feature"])
    ax.set_title("Top PCA loadings")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Loading")
    save(fig, "fig7_pca_top_loadings")


def make_pc1_loading_bar(loadings: pd.DataFrame, top_n: int = 15) -> None:
    ranked = (
        loadings[["feature", "PC1"]]
        .assign(abs_loading=lambda df: df["PC1"].abs())
        .sort_values("abs_loading", ascending=False)
        .head(top_n)
        .sort_values("PC1")
    )

    norm = plt.Normalize(vmin=ranked["PC1"].min(), vmax=ranked["PC1"].max())
    colors = plt.cm.coolwarm(norm(ranked["PC1"].to_numpy()))
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.barh(ranked["feature"], ranked["PC1"], color=colors)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlabel("PC1 loading")
    ax.set_title(f"Top {top_n} contributors to PC1")
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.04)
    cbar.set_label("PC1 loading")
    save(fig, "fig10_pc1_loadings_bar")


def make_raw_feature_scatter(feature_df: pd.DataFrame) -> None:
    # These features had the strongest direct correlation with delta_G_H* in this dataset.
    chosen = ["n_elements", "eneg_std", "facet_num"]
    fig, axes = plt.subplots(1, len(chosen), figsize=(10.2, 3.0), sharey=True)
    for ax, feature in zip(axes, chosen, strict=True):
        ax.scatter(
            feature_df[feature],
            feature_df["delta_g_h"],
            c=feature_df["delta_g_h"],
            cmap="coolwarm",
            s=14,
            alpha=0.55,
            linewidths=0,
        )
        corr = feature_df["delta_g_h"].corr(feature_df[feature])
        ax.set_xlabel(feature)
        ax.set_title(f"r = {0.0 if pd.isna(corr) else corr:.2f}")
    axes[0].set_ylabel(r"$\Delta G_{H*}$ / eV")
    fig.suptitle("Original feature axes before PCA", y=1.02)
    fig.tight_layout()
    save(fig, "fig8_raw_feature_scatter")


def make_raw_feature_pairplot(feature_df: pd.DataFrame) -> None:
    chosen = ["n_elements", "eneg_std", "period_std", "facet_num"]
    pair_df = feature_df[chosen + ["delta_g_h"]].copy()
    sampled = pair_df.sample(n=min(350, len(pair_df)), random_state=42)
    colors = sampled["delta_g_h"].to_numpy()
    axes = scatter_matrix(
        sampled[chosen],
        figsize=(8.4, 8.4),
        diagonal="hist",
        alpha=0.45,
        s=10,
        c=colors,
        cmap="coolwarm",
        range_padding=0.08,
    )
    fig = axes[0, 0].figure
    fig.suptitle("Selected original-feature relationships", y=0.995)
    for row in axes:
        for ax in row:
            ax.grid(False)
    save(fig, "fig9_raw_feature_pairplot")


def build_summary(
    raw: pd.DataFrame,
    feature_df: pd.DataFrame,
    variance_df: pd.DataFrame,
    loadings: pd.DataFrame,
    corr_df: pd.DataFrame,
) -> str:
    top_pc1 = top_loadings(loadings, "PC1")
    top_pc2 = top_loadings(loadings, "PC2")
    top_corr = corr_df.sort_values("abs_corr", ascending=False).head(8).reset_index(drop=True)

    ideal = feature_df.assign(abs_delta_g=feature_df["delta_g_h"].abs()).sort_values("abs_delta_g").head(10)

    lines = [
        "# PCA Feature Analysis",
        "",
        "## Dataset",
        f"- Source: `data/raw/cathub_her.csv` (Catalysis-Hub snapshot in this repository)",
        f"- Rows analyzed: {len(raw)}",
        f"- Engineered features: {len([c for c in feature_df.columns if c not in raw.columns])}",
        "",
        "## Explained Variance",
    ]
    for row in variance_df.itertuples(index=False):
        lines.append(
            f"- {row.component}: {row.explained_variance_ratio:.4f} "
            f"(cumulative {row.cumulative_explained_variance_ratio:.4f})"
        )

    lines.extend(["", "## Dominant Features", "- PC1 top contributors:"])
    for row in top_pc1.itertuples(index=False):
        lines.append(f"  - `{row.feature}`: {row.PC1:.4f}")

    lines.append("- PC2 top contributors:")
    for row in top_pc2.itertuples(index=False):
        lines.append(f"  - `{row.feature}`: {row.PC2:.4f}")

    lines.extend(["", "## Features Most Correlated With H* Adsorption"])
    for row in top_corr.itertuples(index=False):
        lines.append(f"- `{row.feature}`: corr(delta_G_H*, feature) = {row.correlation:.4f}")

    lines.extend(["", "## Near-Ideal H* Candidates In Current Dataset"])
    for row in ideal.itertuples(index=False):
        lines.append(
            f"- `{row.chemicalComposition}` | facet `{row.facet}` | "
            f"delta_G_H* = {row.delta_g_h:.4f} eV"
        )
    lines.append("")
    return "\n".join(lines)
 

def main() -> None:
    ensure_dirs()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    set_style()

    raw = filter_strict_hstar_rows(pd.read_csv(RAW_HER_PATH))
    feature_df, feature_cols = build_feature_table(raw)
    feature_df.to_csv(FEATURE_PATH, index=False)

    x = feature_df[feature_cols].fillna(0.0)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    n_components = min(5, len(feature_cols), len(feature_df))
    pca = PCA(n_components=n_components, random_state=42)
    coords = pca.fit_transform(x_scaled)

    variance_df = pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(n_components)],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
        }
    )

    loading_cols = [f"PC{i + 1}" for i in range(n_components)]
    loadings = pd.DataFrame(pca.components_.T, index=feature_cols, columns=loading_cols).reset_index()
    loadings = loadings.rename(columns={"index": "feature"})

    score_df = feature_df[
        ["chemicalComposition", "surfaceComposition", "facet", "sites", "delta_g_h"]
    ].copy()
    for i, column in enumerate(loading_cols):
        score_df[column] = coords[:, i]

    corr_records: list[dict[str, float | str]] = []
    for feature in feature_cols:
        corr = score_df["delta_g_h"].corr(feature_df[feature])
        corr_records.append(
            {
                "feature": feature,
                "correlation": float(0.0 if pd.isna(corr) else corr),
            }
        )
    corr_df = pd.DataFrame(corr_records)
    corr_df["abs_corr"] = corr_df["correlation"].abs()

    variance_df.to_csv(PCA_VARIANCE_PATH, index=False)
    loadings.to_csv(PCA_LOADING_PATH, index=False)
    score_df.to_csv(PCA_SCORE_PATH, index=False)

    make_scree_plot(variance_df)
    make_raw_feature_scatter(feature_df)
    make_raw_feature_pairplot(feature_df)
    if n_components >= 2:
        make_pc_scatter(score_df, variance_df)
    if n_components >= 3:
        make_loading_heatmap(loadings)
    make_pc1_loading_bar(loadings)

    summary = build_summary(raw, feature_df, variance_df, loadings, corr_df)
    PCA_SUMMARY_PATH.write_text(summary, encoding="utf-8")
    print(f"saved summary to {PCA_SUMMARY_PATH}")
    print(f"saved PCA scores to {PCA_SCORE_PATH}")
    print(f"saved PCA loadings to {PCA_LOADING_PATH}")


if __name__ == "__main__":
    main()
