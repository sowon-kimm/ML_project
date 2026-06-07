from __future__ import annotations

from dataclasses import dataclass
import re

import joblib
import numpy as np
import pandas as pd

from .features import fallback_composition_features, normalize_formula, parse_formula


@dataclass
class VAEArtifacts:
    """Composition VAE over element-fraction vectors.

    The model learns a latent distribution over normalized composition vectors
    and decodes sampled latent points back into stoichiometric formulas.
    """

    params: dict[str, np.ndarray]
    elements: list[str]
    latent_dim: int
    training_formulas: list[str]
    metadata_triplets: list[tuple[str, str, str]]
    n_element_values: list[int]
    total_atom_values: list[int]
    feature_bounds: dict[str, tuple[float, float]]


ELEMENTS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
}


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / exp_x.sum(axis=1, keepdims=True)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(np.float32)


def _reduce_counts(parsed: dict[str, float]) -> dict[str, int]:
    rounded = {el: max(1, int(round(amount))) for el, amount in parsed.items()}
    values = [value for value in rounded.values() if value]
    if not values:
        return {}
    gcd_value = values[0]
    for value in values[1:]:
        gcd_value = int(np.gcd(gcd_value, value))
    gcd_value = max(gcd_value, 1)
    return {el: value // gcd_value for el, value in rounded.items()}


def _format_formula(counts: dict[str, int]) -> str:
    if not counts:
        return ""
    parts = []
    for element in sorted(counts):
        amount = int(counts[element])
        parts.append(f"{element}{'' if amount == 1 else amount}")
    return "".join(parts)


def _formula_to_fraction(formula: str, elements: list[str]) -> np.ndarray:
    parsed = parse_formula(formula)
    total = float(sum(parsed.values()))
    vector = np.zeros(len(elements), dtype=np.float32)
    if total <= 0:
        return vector
    index = {element: i for i, element in enumerate(elements)}
    for element, amount in parsed.items():
        if element in index:
            vector[index[element]] = float(amount) / total
    return vector


def _training_formulas(df: pd.DataFrame) -> list[str]:
    formulas: list[str] = []
    seen: set[str] = set()
    for formula in df["chemicalComposition"].dropna().astype(str):
        normalized = normalize_formula(formula)
        if not normalized or normalized in seen:
            continue
        parsed = parse_formula(normalized)
        if not parsed or any(element not in ELEMENTS for element in parsed):
            continue
        seen.add(normalized)
        formulas.append(normalized)
    return formulas


def _element_list(formulas: list[str]) -> list[str]:
    elements = sorted({element for formula in formulas for element in parse_formula(formula)})
    if not elements:
        raise ValueError("No valid elements found for VAE training.")
    return elements


def _sample_distributions(formulas: list[str]) -> tuple[list[int], list[int]]:
    n_element_values: list[int] = []
    total_atom_values: list[int] = []
    for formula in formulas:
        counts = _reduce_counts(parse_formula(formula))
        if not counts:
            continue
        n_element_values.append(len(counts))
        total_atom_values.append(int(sum(counts.values())))
    if not n_element_values:
        n_element_values = [2]
    if not total_atom_values:
        total_atom_values = [4]
    return n_element_values, total_atom_values


def _feature_bounds(formulas: list[str]) -> dict[str, tuple[float, float]]:
    stats = pd.DataFrame([fallback_composition_features(formula) for formula in formulas]).fillna(0.0)
    bounds: dict[str, tuple[float, float]] = {}
    for feature in ["n_elements", "eneg_std", "period_std"]:
        values = stats[feature].astype(float)
        lower = float(values.quantile(0.01))
        upper = float(values.quantile(0.99))
        bounds[feature] = (lower, upper)
    return bounds


_MILLER_RE = re.compile(r"^\d{3}$|^\d{2}-\d{2}$|^\d{4}$")


def _clean_facet(value: str) -> str:
    facet = str(value).strip()
    return facet if _MILLER_RE.match(facet) else ""


def _metadata_triplets(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    triplets: list[tuple[str, str, str]] = []
    for row in df[["surfaceComposition", "facet", "sites"]].fillna("").astype(str).itertuples(index=False):
        surface, facet, site = row
        facet = _clean_facet(facet)
        if facet:
            triplets.append((surface, facet, site))
    if not triplets:
        triplets = [("", "", "")]
    return triplets


def _init_params(input_dim: int, latent_dim: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    hidden1 = 128
    hidden2 = 64

    def weight(shape: tuple[int, int]) -> np.ndarray:
        scale = np.sqrt(2.0 / max(shape[0], 1))
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def bias(size: int) -> np.ndarray:
        return np.zeros(size, dtype=np.float32)

    return {
        "w1": weight((input_dim, hidden1)),
        "b1": bias(hidden1),
        "w2": weight((hidden1, hidden2)),
        "b2": bias(hidden2),
        "w_mu": weight((hidden2, latent_dim)),
        "b_mu": bias(latent_dim),
        "w_logvar": weight((hidden2, latent_dim)),
        "b_logvar": bias(latent_dim),
        "w3": weight((latent_dim, hidden2)),
        "b3": bias(hidden2),
        "w4": weight((hidden2, hidden1)),
        "b4": bias(hidden1),
        "w_out": weight((hidden1, input_dim)),
        "b_out": bias(input_dim),
    }


def _adam_state(params: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    return {
        name: {
            "m": np.zeros_like(value),
            "v": np.zeros_like(value),
        }
        for name, value in params.items()
    }


def _apply_adam(
    params: dict[str, np.ndarray],
    grads: dict[str, np.ndarray],
    state: dict[str, dict[str, np.ndarray]],
    step: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> None:
    for name, grad in grads.items():
        grad = np.clip(grad, -5.0, 5.0)
        state[name]["m"] = beta1 * state[name]["m"] + (1 - beta1) * grad
        state[name]["v"] = beta2 * state[name]["v"] + (1 - beta2) * (grad * grad)
        m_hat = state[name]["m"] / (1 - beta1**step)
        v_hat = state[name]["v"] / (1 - beta2**step)
        params[name] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def _batch_grads(
    x: np.ndarray,
    params: dict[str, np.ndarray],
    rng: np.random.Generator,
    beta: float,
) -> tuple[dict[str, np.ndarray], float, float]:
    h1_lin = x @ params["w1"] + params["b1"]
    h1 = _relu(h1_lin)
    h2_lin = h1 @ params["w2"] + params["b2"]
    h2 = _relu(h2_lin)

    mu = h2 @ params["w_mu"] + params["b_mu"]
    logvar_raw = h2 @ params["w_logvar"] + params["b_logvar"]
    logvar = np.clip(logvar_raw, -8.0, 8.0)
    std = np.exp(0.5 * logvar)
    eps = rng.standard_normal(mu.shape).astype(np.float32)
    z = mu + std * eps

    d1_lin = z @ params["w3"] + params["b3"]
    d1 = _relu(d1_lin)
    d2_lin = d1 @ params["w4"] + params["b4"]
    d2 = _relu(d2_lin)
    logits = d2 @ params["w_out"] + params["b_out"]
    probs = _softmax(logits)

    recon_loss = float(-np.sum(x * np.log(probs + 1e-8)) / len(x))
    kl_loss = float(-0.5 * np.mean(np.sum(1.0 + logvar - mu * mu - np.exp(logvar), axis=1)))

    dlogits = (probs - x) / len(x)
    grads: dict[str, np.ndarray] = {}
    grads["w_out"] = d2.T @ dlogits
    grads["b_out"] = dlogits.sum(axis=0)

    dd2 = dlogits @ params["w_out"].T
    dd2 *= _relu_grad(d2_lin)
    grads["w4"] = d1.T @ dd2
    grads["b4"] = dd2.sum(axis=0)

    dd1 = dd2 @ params["w4"].T
    dd1 *= _relu_grad(d1_lin)
    grads["w3"] = z.T @ dd1
    grads["b3"] = dd1.sum(axis=0)

    dz = dd1 @ params["w3"].T
    dmu = dz + beta * mu / len(x)
    dlogvar = dz * eps * (0.5 * std) + 0.5 * beta * (np.exp(logvar) - 1.0) / len(x)

    grads["w_mu"] = h2.T @ dmu
    grads["b_mu"] = dmu.sum(axis=0)
    grads["w_logvar"] = h2.T @ dlogvar
    grads["b_logvar"] = dlogvar.sum(axis=0)

    dh2 = dmu @ params["w_mu"].T + dlogvar @ params["w_logvar"].T
    dh2 *= _relu_grad(h2_lin)
    grads["w2"] = h1.T @ dh2
    grads["b2"] = dh2.sum(axis=0)

    dh1 = dh2 @ params["w2"].T
    dh1 *= _relu_grad(h1_lin)
    grads["w1"] = x.T @ dh1
    grads["b1"] = dh1.sum(axis=0)
    return grads, recon_loss, kl_loss


def train_vae(df: pd.DataFrame, epochs: int = 100, latent_dim: int = 16) -> VAEArtifacts:
    formulas = _training_formulas(df)
    if not formulas:
        raise ValueError("Cannot train composition VAE with an empty dataframe.")

    elements = _element_list(formulas)
    x = np.stack([_formula_to_fraction(formula, elements) for formula in formulas]).astype(np.float32)
    params = _init_params(input_dim=x.shape[1], latent_dim=latent_dim, rng=np.random.default_rng(42))
    state = _adam_state(params)
    rng = np.random.default_rng(123)
    beta = 0.05
    batch_size = min(64, len(x))
    step = 0

    for _ in range(max(1, epochs)):
        order = rng.permutation(len(x))
        shuffled = x[order]
        for start in range(0, len(shuffled), batch_size):
            batch = shuffled[start : start + batch_size]
            step += 1
            grads, _, _ = _batch_grads(batch, params, rng, beta=beta)
            _apply_adam(params, grads, state, step=step, lr=1e-3)

    n_element_values, total_atom_values = _sample_distributions(formulas)
    feature_bounds = _feature_bounds(formulas)
    return VAEArtifacts(
        params=params,
        elements=elements,
        latent_dim=latent_dim,
        training_formulas=formulas,
        metadata_triplets=_metadata_triplets(df),
        n_element_values=n_element_values,
        total_atom_values=total_atom_values,
        feature_bounds=feature_bounds,
    )


def _decode_probabilities(artifacts: VAEArtifacts, z: np.ndarray) -> np.ndarray:
    d1 = _relu(z @ artifacts.params["w3"] + artifacts.params["b3"])
    d2 = _relu(d1 @ artifacts.params["w4"] + artifacts.params["b4"])
    logits = d2 @ artifacts.params["w_out"] + artifacts.params["b_out"]
    return _softmax(logits)


def _vector_to_formula(
    vector: np.ndarray,
    elements: list[str],
    target_n_elements: int,
    target_total_atoms: int,
) -> str:
    vector = np.asarray(vector, dtype=float)
    vector = np.clip(vector, 0.0, None)
    if vector.sum() <= 0:
        return ""
    vector = vector / vector.sum()

    threshold = 0.03
    keep = np.flatnonzero(vector >= threshold)
    if len(keep) < target_n_elements:
        keep = np.argsort(vector)[-target_n_elements:]
    keep = keep[np.argsort(vector[keep])[::-1][:target_n_elements]]
    selected = vector[keep]
    selected = selected / selected.sum()

    raw_counts = selected * target_total_atoms
    counts = np.floor(raw_counts).astype(int)
    counts[counts < 1] = 1
    deficit = int(target_total_atoms - counts.sum())
    if deficit > 0:
        order = np.argsort(raw_counts - counts)[::-1]
        for idx in order[:deficit]:
            counts[idx] += 1
    elif deficit < 0:
        order = np.argsort(raw_counts - counts)
        for idx in order:
            if deficit == 0:
                break
            if counts[idx] > 1:
                counts[idx] -= 1
                deficit += 1

    formula_counts = {elements[int(index)]: int(count) for index, count in zip(keep, counts, strict=True)}
    formula_counts = _reduce_counts(formula_counts)
    return _format_formula(formula_counts)


def _within_feature_bounds(formula: str, bounds: dict[str, tuple[float, float]]) -> bool:
    features = fallback_composition_features(formula)
    for feature, (lower, upper) in bounds.items():
        value = float(features.get(feature, 0.0))
        if value < lower or value > upper:
            return False
    return True


def _valid_formula(text: str) -> bool:
    parsed = parse_formula(text)
    if not parsed:
        return False
    if any(element not in ELEMENTS for element in parsed):
        return False
    counts = _reduce_counts(parsed)
    if len(counts) == 0 or len(counts) > 4:
        return False
    return all(0 < amount <= 24 for amount in counts.values()) and 1 < sum(counts.values()) <= 24


def generate_candidates(artifacts: VAEArtifacts, n: int = 200) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    seen = set(artifacts.training_formulas)
    seen_rows: set[tuple[str, str, str, str]] = set()
    rng = np.random.default_rng(42)
    attempts = 0
    max_attempts = max(5000, n * 80)

    while len(rows) < n and attempts < max_attempts:
        attempts += 1
        z = rng.standard_normal((1, artifacts.latent_dim)).astype(np.float32)
        probs = _decode_probabilities(artifacts, z)[0]
        target_n_elements = int(np.clip(rng.choice(artifacts.n_element_values), 2, 4))
        target_total_atoms = int(np.clip(rng.choice(artifacts.total_atom_values), 3, 24))
        formula = _vector_to_formula(probs, artifacts.elements, target_n_elements, target_total_atoms)
        formula = normalize_formula(formula)
        if not _valid_formula(formula):
            continue
        if formula in seen:
            continue
        if not _within_feature_bounds(formula, artifacts.feature_bounds):
            continue

        surface, facet, site = artifacts.metadata_triplets[int(rng.integers(0, len(artifacts.metadata_triplets)))]
        row = {
            "chemicalComposition": formula,
            "surfaceComposition": surface if surface else formula,
            "facet": facet,
            "sites": site,
        }
        key = tuple(row.values())
        if key in seen_rows:
            continue
        seen_rows.add(key)
        seen.add(formula)
        rows.append(row)

    return pd.DataFrame(rows)


def save_vae(artifacts: VAEArtifacts, path: str) -> None:
    joblib.dump(artifacts, path)


def load_vae(path: str, latent_dim: int = 16) -> VAEArtifacts:
    del latent_dim
    return joblib.load(path)
