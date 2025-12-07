from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import numpy as np


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"


def ensure_directories(dirs: Iterable[Path] | None = None) -> None:
    """
    Make sure all required directories exist.
    If dirs is None, it ensures the standard project dirs.
    """
    if dirs is None:
        dirs = (DATA_DIR, REPORTS_DIR, MODELS_DIR)

    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def set_random_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility (numpy + random).
    """
    random.seed(seed)
    np.random.seed(seed)