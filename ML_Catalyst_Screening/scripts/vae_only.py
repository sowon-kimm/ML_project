#!/usr/bin/env python
"""One-command script for the assigned VAE-only project part."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_pipeline.py"


def run_step(args: list[str]) -> None:
    subprocess.run([sys.executable, str(RUNNER), *args], check=True, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Catalysis-Hub HER data and train/generate with VAE")
    parser.add_argument("--limit", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args()

    run_step(["fetch", "--limit", str(args.limit)])
    run_step(["train-vae", "--epochs", str(args.epochs)])
    run_step(["generate", "--n", str(args.n)])


if __name__ == "__main__":
    main()
