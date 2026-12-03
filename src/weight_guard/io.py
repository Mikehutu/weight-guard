"""Safe tensor checkpoint I/O using safetensors (zero pickle execution)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file


def load_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """Load a ``.safetensors`` file into a dict of float64 NumPy arrays."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {file_path}")
    raw = load_file(str(file_path))
    return {name: np.asarray(arr, dtype=np.float64) for name, arr in raw.items()}


def save_safetensors(
    weights: Mapping[str, np.ndarray],
    path: str | Path,
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Save NumPy arrays to a ``.safetensors`` file (creating parent directories)."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    contiguous = {
        name: np.ascontiguousarray(arr, dtype=np.float32) for name, arr in weights.items()
    }
    save_file(contiguous, str(file_path), metadata=metadata)
    return file_path
