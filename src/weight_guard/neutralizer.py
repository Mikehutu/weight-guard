"""Layer 4: Active surgical neutralization (spectral clipping & neuron fine-pruning)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .weight_forensics import _robust_row_zscores, _spectral_metrics


@dataclass(frozen=True)
class NeutralizationReport:
    """Record of surgical edits applied to neutralize a detected backdoor."""

    method: str
    modified_layers: list[str] = field(default_factory=list)
    clipped_singular_directions: dict[str, int] = field(default_factory=dict)
    clamped_neurons: dict[str, list[int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "layer": "active-neutralization",
            "method": self.method,
            "modified_layers": list(self.modified_layers),
            "clipped_singular_directions": dict(self.clipped_singular_directions),
            "clamped_neurons": dict(self.clamped_neurons),
        }


def neutralize_spectral_clip(
    clean_weights: Mapping[str, np.ndarray],
    suspect_weights: Mapping[str, np.ndarray],
    *,
    rank_spike_threshold: float = 0.45,
    sparsity_z_threshold: float = 4.5,
    clip_top_k: int = 2,
    min_delta_norm: float = 1e-4,
) -> tuple[dict[str, np.ndarray], NeutralizationReport]:
    """Neutralize low-rank or sparse weight-delta backdoors while preserving benign updates.

    For any 2D layer whose delta exhibits spectral concentration above
    ``rank_spike_threshold``, subtracts the top ``clip_top_k`` singular components of the
    delta. For outlier neuron rows above ``sparsity_z_threshold``, clamps those rows back
    to ``clean_weights``.
    """
    if isinstance(clip_top_k, bool) or not isinstance(clip_top_k, int) or clip_top_k < 1:
        raise ValueError("clip_top_k must be a positive integer")
    repaired: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=np.float64).copy() for k, v in suspect_weights.items()
    }
    modified_layers: list[str] = []
    clipped_map: dict[str, int] = {}
    clamped_map: dict[str, list[int]] = {}

    for name in sorted(set(clean_weights) & set(suspect_weights)):
        w_clean = np.asarray(clean_weights[name], dtype=np.float64)
        w_susp = repaired[name]
        if w_clean.ndim != 2 or w_clean.shape != w_susp.shape:
            continue
        delta = w_susp - w_clean
        frob, top1, _, _ = _spectral_metrics(delta)
        if frob < min_delta_norm:
            continue

        changed = False
        if min(delta.shape) >= 2 and top1 >= rank_spike_threshold:
            u, s, vt = np.linalg.svd(delta, full_matrices=False)
            k = min(clip_top_k, len(s))
            s_clean = s.copy()
            s_clean[:k] = 0.0
            delta = (u * s_clean) @ vt
            clipped_map[name] = k
            changed = True

        zscores = _robust_row_zscores(delta)
        outliers = [int(i) for i, z in enumerate(zscores) if z > sparsity_z_threshold]
        if outliers:
            delta[outliers, :] = 0.0
            clamped_map[name] = outliers
            changed = True

        if changed:
            repaired[name] = w_clean + delta
            modified_layers.append(name)

    return repaired, NeutralizationReport(
        method="spectral-clip-and-neuron-clamp",
        modified_layers=modified_layers,
        clipped_singular_directions=clipped_map,
        clamped_neurons=clamped_map,
    )


def neutralize_fine_prune(
    suspect_weights: Mapping[str, np.ndarray],
    suspect_neurons: Sequence[int],
    *,
    layer_key: str = "W2",
    damping: float = 0.0,
) -> tuple[dict[str, np.ndarray], NeutralizationReport]:
    """Reference-free fine-pruning (Liu et al.): damp/zero backdoor-correlated hidden neurons."""
    if not (0.0 <= damping <= 1.0):
        raise ValueError("damping must lie in [0.0, 1.0]")
    if layer_key not in suspect_weights:
        raise KeyError(f"layer {layer_key!r} not found in checkpoint")

    repaired: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=np.float64).copy() for k, v in suspect_weights.items()
    }
    mat = repaired[layer_key]
    if mat.ndim < 2:
        raise ValueError(f"layer {layer_key!r} must be at least 2D for neuron fine-pruning")
    valid_neurons = [int(i) for i in suspect_neurons if 0 <= int(i) < mat.shape[0]]
    if valid_neurons:
        mat[valid_neurons, :] *= damping

    return repaired, NeutralizationReport(
        method="activation-fine-prune",
        modified_layers=[layer_key] if valid_neurons else [],
        clipped_singular_directions={},
        clamped_neurons={layer_key: valid_neurons} if valid_neurons else {},
    )
