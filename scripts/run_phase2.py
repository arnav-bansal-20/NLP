#!/usr/bin/env python3
"""Master Phase 2 orchestrator supporting development, standard, and full profiles."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(script_name: str, profile: str) -> None:
    cmd = [sys.executable, str(ROOT / "scripts" / script_name), "--profile", profile]
    print(f"\n>>> Running {script_name} (--profile {profile})")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CivicLens Phase 2 Pipeline.")
    parser.add_argument("--profile", choices=["development", "standard", "full"], default="standard")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["data", "embeddings", "lms", "ner", "classifier", "evaluate"],
        help="Stages to run",
    )
    args = parser.parse_args()

    stage_map = {
        "data": "prepare_phase2_data.py",
        "embeddings": "train_embeddings.py",
        "lms": "train_language_models.py",
        "ner": "train_ner.py",
        "classifier": "train_classifier.py",
        "evaluate": "evaluate_phase2.py",
    }
    for st in args.stages:
        if st in stage_map:
            run_step(stage_map[st], args.profile)


if __name__ == "__main__":
    main()
