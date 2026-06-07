from __future__ import annotations

import re
from collections import Counter
from functools import reduce
from math import gcd
from functools import lru_cache
import ast

import numpy as np
import pandas as pd
from pymatgen.core import Element


ELEMENT_RE = re.compile(r"([A-Z][a-z]?)([0-9.]*)")
_MILLER_RE = re.compile(r"^\d{3}$|^\d{2}-\d{2}$|^\d{4}$")


def parse_formula(formula: str) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for element, amount in ELEMENT_RE.findall(str(formula)):
        counts[element] += float(amount) if amount else 1.0
    return dict(counts)


def normalize_formula(formula: str) -> str:
    parsed = parse_formula(formula)
    if not parsed:
        return ""
    rounded = {el: int(round(amount)) for el, amount in parsed.items()}
    if all(abs(parsed[el] - rounded[el]) < 1e-8 for el in parsed):
        common = reduce(gcd, [abs(v) for v in rounded.values() if v], 0) or 1
        parts = []
        for element in sorted(rounded):
            amount = rounded[element] // common
            parts.append(f"{element}{'' if amount == 1 else amount}")
        return "".join(parts)

    parts = []
    for element in sorted(parsed):
        amount = parsed[element]
        if abs(amount - round(amount)) < 1e-8:
            amount_text = "" if int(round(amount)) == 1 else str(int(round(amount)))
        else:
            amount_text = str(round(amount, 4)).rstrip("0").rstrip(".")
        parts.append(f"{element}{amount_text}")
    return "".join(parts)


def canonical_candidate(row: pd.Series | dict) -> str:
    get = row.get if isinstance(row, dict) else row.get
    formula = normalize_formula(str(get("chemicalComposition", "") or ""))
    surface = str(get("surfaceComposition", "") or "")
    facet = str(get("facet", "") or "")
    site = str(get("sites", "") or "")
    return "|".join([formula, surface, facet, site]).strip("|")


def _weighted_stats(values: list[float], weights: list[float], prefix: str) -> dict[str, float]:
    if not values:
        return {f"{prefix}_mean": 0.0, f"{prefix}_std": 0.0, f"{prefix}_min": 0.0, f"{prefix}_max": 0.0}
    arr = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    mean = float((arr * w).sum())
    var = float(((arr - mean) ** 2 * w).sum())
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_std": float(np.sqrt(var)),
        f"{prefix}_min": float(arr.min()),
        f"{prefix}_max": float(arr.max()),
    }


@lru_cache(maxsize=None)
def _element_properties(symbol: str) -> dict[str, float] | None:
    try:
        element = Element(symbol)
    except Exception:
        return None
    if element.X is None or element.atomic_radius is None:
        return None
    radius = float(element.atomic_radius)
    return {
        "atomic_number": float(element.Z),
        "group": float(element.group),
        "period": float(element.row),
        "radius_pm": radius * 100.0,
        "eneg": float(element.X),
        "is_d_block": float(element.block == "d"),
    }


def fallback_composition_features(formula: str) -> dict[str, float]:
    counts = parse_formula(formula)
    total = sum(counts.values()) or 1.0
    features: dict[str, float] = {
        "n_elements": float(len(counts)),
        "oxygen_fraction": counts.get("O", 0.0) / total,
        "hydrogen_fraction": counts.get("H", 0.0) / total,
    }
    props = ["atomic_number", "group", "period", "radius_pm", "eneg"]
    values = {prop: [] for prop in props}
    weights = []
    d_block_amount = 0.0
    for element, amount in counts.items():
        props_dict = _element_properties(element)
        if props_dict is None:
            continue
        weights.append(amount)
        d_block_amount += amount * props_dict["is_d_block"]
        for prop in props:
            values[prop].append(props_dict[prop])

    for prop in props:
        features.update(_weighted_stats(values[prop], weights, prop))

    features["d_element_fraction"] = d_block_amount / total
    return features


def _canonical_facet(value: str) -> str:
    facet = str(value).strip()
    return facet if _MILLER_RE.match(facet) else "other"


def _site_tokens(value: str) -> str:
    try:
        parsed = ast.literal_eval(str(value))
    except (SyntaxError, ValueError):
        return str(value).lower()
    if isinstance(parsed, dict):
        return " ".join(str(v).lower() for v in parsed.values())
    return str(value).lower()


def add_surface_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    facet_labels = out["facet"].fillna("").astype(str).map(_canonical_facet)
    site_text = out["sites"].fillna("").astype(str).map(_site_tokens)

    out["facet_num"] = facet_labels.str.extract(r"(\d+)").fillna("0").astype(float)
    out["site_len"] = out["sites"].fillna("").astype(str).str.len().astype(float)
    out["is_111"] = facet_labels.eq("111").astype(float)
    out["is_100"] = facet_labels.eq("100").astype(float)
    out["is_oxide"] = out["chemicalComposition"].fillna("").astype(str).str.contains("O").astype(float)
    for facet in ["001", "101", "110", "111", "100", "211"]:
        out[f"facet_{facet}"] = facet_labels.eq(facet).astype(float)
    out["facet_other"] = facet_labels.eq("other").astype(float)

    out["site_top"] = site_text.str.contains("top").astype(float)
    out["site_bridge"] = site_text.str.contains("bridge").astype(float)
    out["site_hollow"] = site_text.str.contains("hollow").astype(float)
    out["site_fcc"] = site_text.str.contains("fcc").astype(float)
    out["site_hcp"] = site_text.str.contains("hcp").astype(float)
    out["site_site_indexed"] = site_text.str.contains("site\\d+").astype(float)
    return out


def build_feature_table(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    base = add_surface_features(df)
    records = [fallback_composition_features(x) for x in base["chemicalComposition"]]
    comp = pd.DataFrame(records).fillna(0.0)
    meta_cols = [
        "id",
        "chemicalComposition",
        "surfaceComposition",
        "facet",
        "sites",
        "reactants",
        "products",
        "delta_g_h",
    ]
    existing_meta = [c for c in meta_cols if c in base.columns]
    surface_cols = [
        "facet_num",
        "site_len",
        "is_111",
        "is_100",
        "is_oxide",
        "facet_001",
        "facet_101",
        "facet_110",
        "facet_111",
        "facet_100",
        "facet_211",
        "facet_other",
        "site_top",
        "site_bridge",
        "site_hollow",
        "site_fcc",
        "site_hcp",
        "site_site_indexed",
    ]
    feature_df = pd.concat([base[existing_meta].reset_index(drop=True), comp, base[surface_cols].reset_index(drop=True)], axis=1)
    feature_cols = [c for c in feature_df.columns if c not in existing_meta]
    return feature_df, feature_cols
