"""Shared Phase 2 utilities: Apple Silicon MPS/CPU device selection, seeding, and checkpointing."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def load_phase2_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = config_path or (PROJECT_ROOT / "configs" / "phase2.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_p2_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def get_device(preference: str = "auto") -> torch.device:
    """Detect Apple Silicon MPS if available, with safe CPU fallback."""
    if preference == "cpu":
        return torch.device("cpu")
    if preference in ("auto", "mps"):
        if torch.backends.mps.is_built() and torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(state: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)
