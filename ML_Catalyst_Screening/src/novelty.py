from __future__ import annotations

import pandas as pd

from .features import canonical_candidate


def add_novelty_flags(candidates: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    known = {canonical_candidate(row) for _, row in training.iterrows()}
    out = candidates.copy()
    out["candidate_key"] = [canonical_candidate(row) for _, row in out.iterrows()]
    out["is_novel"] = ~out["candidate_key"].isin(known)
    return out
