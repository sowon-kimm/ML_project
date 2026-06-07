#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.cathub_client import fetch_her_adsorption, filter_strict_hstar_rows
from src.config import (
    FEATURE_PATH,
    GENERATED_PATH,
    MODEL_DIR,
    RAW_HER_PATH,
    ensure_dirs,
)
from src.features import build_feature_table
from src.novelty import add_novelty_flags
from src.vae import generate_candidates, load_vae, save_vae, train_vae


def cmd_fetch(args: argparse.Namespace) -> None:
    ensure_dirs()
    df = fetch_her_adsorption(limit=args.limit, page_size=args.page_size)
    df.to_csv(RAW_HER_PATH, index=False)
    print(f"saved {len(df)} rows to {RAW_HER_PATH}")


def _load_raw() -> pd.DataFrame:
    if not RAW_HER_PATH.exists():
        raise FileNotFoundError(f"{RAW_HER_PATH} not found. Run: python scripts/run_pipeline.py fetch")
    return filter_strict_hstar_rows(pd.read_csv(RAW_HER_PATH))


def _build_features() -> tuple[pd.DataFrame, list[str]]:
    df = _load_raw()
    feature_df, feature_cols = build_feature_table(df)
    feature_df.to_csv(FEATURE_PATH, index=False)
    return feature_df, feature_cols


def cmd_train_vae(args: argparse.Namespace) -> None:
    ensure_dirs()
    df = _load_raw()
    artifacts = train_vae(df, epochs=args.epochs, latent_dim=args.latent_dim)
    save_vae(artifacts, str(MODEL_DIR / "candidate_vae.joblib"))
    print(f"saved VAE to {MODEL_DIR / 'candidate_vae.joblib'}")


def cmd_generate(args: argparse.Namespace) -> None:
    ensure_dirs()
    df = _load_raw()
    artifacts = load_vae(str(MODEL_DIR / "candidate_vae.joblib"), latent_dim=args.latent_dim)
    candidates = generate_candidates(artifacts, n=args.n)
    candidates = add_novelty_flags(candidates, df)
    candidates.to_csv(GENERATED_PATH, index=False, quoting=csv.QUOTE_NONNUMERIC)
    print(f"saved {len(candidates)} generated candidates to {GENERATED_PATH}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Catalysis-Hub HER catalyst screening pipeline")
    sub = parser.add_subparsers(required=True)

    fetch = sub.add_parser("fetch")
    fetch.add_argument("--limit", type=int, default=1200)
    fetch.add_argument("--page-size", type=int, default=100)
    fetch.set_defaults(func=cmd_fetch)

    train_v = sub.add_parser("train-vae")
    train_v.add_argument("--epochs", type=int, default=100)
    train_v.add_argument("--latent-dim", type=int, default=16)
    train_v.set_defaults(func=cmd_train_vae)

    gen = sub.add_parser("generate")
    gen.add_argument("--n", type=int, default=200)
    gen.add_argument("--latent-dim", type=int, default=16)
    gen.set_defaults(func=cmd_generate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
