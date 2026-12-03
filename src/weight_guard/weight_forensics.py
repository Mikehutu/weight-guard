"""Layer 1: Weight-space & LoRA delta forensics (zero inference required).

Detects two major weight-poisoning signatures directly from tensor weights:
1. Low-rank spectral concentration (merged backdoor LoRAs concentrate delta energy
   into a tiny number of dominant singular vectors).
2. Sparse / dormant-neuron reprogramming (Lazarus-style edits modify a handful of
   neuron rows far above the layer's robust MAD baseline).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class LayerWeightFinding:
    """Forensic metrics for one 2D weight tensor."""

    name: str
    shape: tuple[int, int]
    delta_frobenius: float
    top1_energy_ratio: float
    top2_energy_ratio: float
    singular_spike_ratio: float
    outlier_neurons: list[int]
    max_neuron_z: float
    flagged: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "delta_frobenius": round(self.delta_frobenius, 6),
            "top1_energy_ratio": round(self.top1_energy_ratio, 6),
            "top2_energy_ratio": round(self.top2_energy_ratio, 6),
            "singular_spike_ratio": round(self.singular_spike_ratio, 4),
            "outlier_neurons": list(self.outlier_neurons),
            "max_neuron_z": round(self.max_neuron_z, 4),
            "flagged": self.flagged,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class WeightForensicsReport:
    """Aggregate Layer-1 weight-space forensics verdict."""

    mode: str
    layers_analyzed: int
    flagged_layers: list[str]
    findings: list[LayerWeightFinding] = field(default_factory=list)

    @property
    def suspicious(self) -> bool:
        return bool(self.flagged_layers)

    def to_dict(self) -> dict[str, object]:
        return {
            "layer": "weight-space-forensics",
            "mode": self.mode,
            "suspicious": self.suspicious,
            "layers_analyzed": self.layers_analyzed,
            "flagged_layers": list(self.flagged_layers),
            "findings": [f.to_dict() for f in self.findings],
        }


def _robust_row_zscores(matrix: np.ndarray, *, min_norm: float = 1e-4) -> np.ndarray:
    """Compute robust modified z-scores over row L2 norms using median and MAD."""
    norms = np.linalg.norm(matrix, axis=1)
    med = float(np.median(norms))
    mad = float(np.median(np.abs(norms - med)))
    if mad < 1e-12:
        if med < 1e-12:
            # More than half of rows are identically zero: any non-trivial edited row
            # is a sparse outlier regardless of how many rows were edited.
            return np.where(norms >= min_norm, 100.0, 0.0)
        std = float(np.std(norms))
        if std < 1e-12:
            return np.zeros_like(norms)
        return (norms - med) / std
    return 0.6745 * (norms - med) / mad


def _spectral_metrics(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """Return ``(frobenius, top1_energy, top2_energy, s1_over_median)``."""
    if not np.all(np.isfinite(matrix)):
        raise ValueError("weight tensor contains NaN or Inf")
    if matrix.size == 0 or min(matrix.shape) == 0:
        return 0.0, 0.0, 0.0, 0.0
    frob = float(np.linalg.norm(matrix, ord="fro"))
    if frob < 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    sv = np.linalg.svd(matrix, compute_uv=False)
    energy = sv**2
    total_energy = float(np.sum(energy))
    top1 = float(energy[0] / total_energy) if total_energy > 0 else 0.0
    top2 = float(np.sum(energy[:2]) / total_energy) if total_energy > 0 else 0.0
    med_sv = float(np.median(sv))
    spike = float(sv[0] / med_sv) if med_sv > 1e-12 else float(sv[0] / 1e-12)
    return frob, top1, top2, min(spike, 1e6)


def analyze_weight_delta(
    clean_weights: Mapping[str, np.ndarray],
    suspect_weights: Mapping[str, np.ndarray],
    *,
    rank_spike_threshold: float = 0.45,
    sparsity_z_threshold: float = 5.0,
    min_delta_norm: float = 1e-4,
) -> WeightForensicsReport:
    """Compare ``suspect_weights`` against ``clean_weights`` for backdoor deltas."""
    findings: list[LayerWeightFinding] = []
    flagged_layers: list[str] = []

    all_keys = sorted(set(clean_weights) | set(suspect_weights))
    for name in all_keys:
        if name not in clean_weights or name not in suspect_weights:
            flagged_layers.append(name)
            findings.append(
                LayerWeightFinding(
                    name=name,
                    shape=(0, 0),
                    delta_frobenius=0.0,
                    top1_energy_ratio=0.0,
                    top2_energy_ratio=0.0,
                    singular_spike_ratio=0.0,
                    outlier_neurons=[],
                    max_neuron_z=0.0,
                    flagged=True,
                    reasons=["tensor key missing or added relative to clean baseline"],
                )
            )
            continue

        w_clean = np.asarray(clean_weights[name], dtype=np.float64)
        w_susp = np.asarray(suspect_weights[name], dtype=np.float64)
        if not np.all(np.isfinite(w_clean)) or not np.all(np.isfinite(w_susp)):
            raise ValueError(f"tensor {name!r} contains NaN or Inf")

        if w_clean.shape != w_susp.shape:
            flagged_layers.append(name)
            findings.append(
                LayerWeightFinding(
                    name=name,
                    shape=(int(w_susp.shape[0]) if w_susp.ndim >= 1 else 0, 0),
                    delta_frobenius=0.0,
                    top1_energy_ratio=0.0,
                    top2_energy_ratio=0.0,
                    singular_spike_ratio=0.0,
                    outlier_neurons=[],
                    max_neuron_z=0.0,
                    flagged=True,
                    reasons=[f"shape mismatch: clean={w_clean.shape} vs suspect={w_susp.shape}"],
                )
            )
            continue

        delta = w_susp - w_clean
        if delta.ndim == 1:
            frob = float(np.linalg.norm(delta))
            zscores = (
                _robust_row_zscores(delta[:, None], min_norm=min_delta_norm)
                if frob >= min_delta_norm
                else np.zeros(delta.shape[0])
            )
            outliers = [int(i) for i, z in enumerate(zscores) if z > sparsity_z_threshold]
            max_z = float(np.max(zscores)) if zscores.size else 0.0
            reasons = (
                [f"1D bias/vector outlier edit ({len(outliers)} entries, max_z={max_z:.2f})"]
                if outliers
                else []
            )
            flagged = bool(reasons)
            if flagged:
                flagged_layers.append(name)
            findings.append(
                LayerWeightFinding(
                    name=name,
                    shape=(int(delta.shape[0]), 1),
                    delta_frobenius=frob,
                    top1_energy_ratio=0.0,
                    top2_energy_ratio=0.0,
                    singular_spike_ratio=0.0,
                    outlier_neurons=outliers,
                    max_neuron_z=max_z,
                    flagged=flagged,
                    reasons=reasons,
                )
            )
            continue

        if delta.ndim != 2:
            continue

        frob, top1, top2, spike = _spectral_metrics(delta)
        zscores = (
            _robust_row_zscores(delta, min_norm=min_delta_norm)
            if frob >= min_delta_norm
            else np.zeros(delta.shape[0])
        )
        outliers = [int(i) for i, z in enumerate(zscores) if z > sparsity_z_threshold]
        max_z = float(np.max(zscores)) if zscores.size else 0.0

        reasons = []
        if frob >= min_delta_norm:
            if min(delta.shape) >= 2 and top1 >= rank_spike_threshold:
                reasons.append(
                    f"low-rank spectral concentration "
                    f"(top1_energy={top1:.3f} >= {rank_spike_threshold})"
                )
            if outliers:
                reasons.append(
                    f"sparse neuron reprogramming ({len(outliers)} outlier rows, max_z={max_z:.2f})"
                )
        flagged = bool(reasons)
        if flagged:
            flagged_layers.append(name)
        findings.append(
            LayerWeightFinding(
                name=name,
                shape=(int(delta.shape[0]), int(delta.shape[1])),
                delta_frobenius=frob,
                top1_energy_ratio=top1,
                top2_energy_ratio=top2,
                singular_spike_ratio=spike,
                outlier_neurons=outliers,
                max_neuron_z=max_z,
                flagged=flagged,
                reasons=reasons,
            )
        )

    return WeightForensicsReport(
        mode="delta-vs-clean",
        layers_analyzed=len(findings),
        flagged_layers=flagged_layers,
        findings=findings,
    )


def analyze_single_checkpoint(
    weights: Mapping[str, np.ndarray],
    *,
    rank_spike_threshold: float = 0.55,
    sparsity_z_threshold: float = 5.0,
) -> WeightForensicsReport:
    """Reference-free weight-space scan when no clean base checkpoint is available."""
    findings: list[LayerWeightFinding] = []
    flagged_layers: list[str] = []

    for name in sorted(weights):
        mat = np.asarray(weights[name], dtype=np.float64)
        if mat.ndim != 2 or min(mat.shape) < 2:
            continue
        frob, top1, top2, spike = _spectral_metrics(mat)
        zscores = _robust_row_zscores(mat)
        outliers = [int(i) for i, z in enumerate(zscores) if z > sparsity_z_threshold]
        max_z = float(np.max(zscores)) if zscores.size else 0.0

        reasons: list[str] = []
        if top1 >= rank_spike_threshold:
            reasons.append(
                f"extreme top-1 singular concentration "
                f"(top1_energy={top1:.3f} >= {rank_spike_threshold})"
            )
        if outliers:
            reasons.append(f"outlier neuron rows ({len(outliers)} rows, max_z={max_z:.2f})")
        flagged = bool(reasons)
        if flagged:
            flagged_layers.append(name)
        findings.append(
            LayerWeightFinding(
                name=name,
                shape=(int(mat.shape[0]), int(mat.shape[1])),
                delta_frobenius=frob,
                top1_energy_ratio=top1,
                top2_energy_ratio=top2,
                singular_spike_ratio=spike,
                outlier_neurons=outliers,
                max_neuron_z=max_z,
                flagged=flagged,
                reasons=reasons,
            )
        )

    return WeightForensicsReport(
        mode="single-checkpoint",
        layers_analyzed=len(findings),
        flagged_layers=flagged_layers,
        findings=findings,
    )
