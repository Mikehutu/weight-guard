"""Layer 2: Activation-space forensics (Tran et al. Spectral Signatures + bimodal clustering).

Backdoored inputs that force a model into a target class leave a distinct rank-1
signature in the covariance of penultimate-layer activations. Projecting centered
activations onto the top right singular vector separates triggered samples from clean
samples of the same predicted class.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ClassActivationReport:
    """Spectral-signature and bimodal-clustering diagnostics for one class."""

    class_id: int
    sample_count: int
    separation_score: float
    outlier_indices: list[int]
    top_correlated_neurons: list[int]
    flagged: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "class_id": self.class_id,
            "sample_count": self.sample_count,
            "separation_score": round(self.separation_score, 4),
            "outlier_count": len(self.outlier_indices),
            "outlier_indices": list(self.outlier_indices[:25]),
            "top_correlated_neurons": list(self.top_correlated_neurons),
            "flagged": self.flagged,
        }


@dataclass(frozen=True)
class ActivationForensicsReport:
    """Aggregate Layer-2 activation-space forensics verdict."""

    flagged_classes: list[int]
    class_reports: list[ClassActivationReport] = field(default_factory=list)

    @property
    def suspicious(self) -> bool:
        return bool(self.flagged_classes)

    def to_dict(self) -> dict[str, object]:
        return {
            "layer": "activation-space-forensics",
            "suspicious": self.suspicious,
            "flagged_classes": list(self.flagged_classes),
            "class_reports": [r.to_dict() for r in self.class_reports],
        }


def spectral_signature_scores(activations: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Tran et al. spectral signature scores for a batch of activations.

    Returns ``(scores, projections, top_singular_vector)`` where ``scores[i]`` is
    ``((h_i - mean) · v_1)^2``.
    """
    arr = np.asarray(activations, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("activations must be a 2D array with at least 2 samples and 1 feature")
    if not np.all(np.isfinite(arr)):
        raise ValueError("activations contain NaN or Inf")
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    v1 = vt[0]
    projections = centered @ v1
    scores = projections**2
    return scores, projections, v1


def _bimodal_separation(values: np.ndarray) -> tuple[float, np.ndarray]:
    """1D 2-means clustering along the top spectral axis returning Fisher separation."""
    if values.size < 4:
        return 0.0, np.zeros(values.size, dtype=bool)
    c0 = float(np.percentile(values, 20))
    c1 = float(np.percentile(values, 80))
    if abs(c1 - c0) < 1e-12:
        return 0.0, np.zeros(values.size, dtype=bool)

    mask = np.zeros(values.size, dtype=bool)
    for _ in range(20):
        new_mask = np.abs(values - c1) < np.abs(values - c0)
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
        if not np.any(mask) or np.all(mask):
            return 0.0, np.zeros(values.size, dtype=bool)
        c0 = float(np.mean(values[~mask]))
        c1 = float(np.mean(values[mask]))

    g0 = values[~mask]
    g1 = values[mask]
    if g0.size < 2 or g1.size < 2:
        return 0.0, np.zeros(values.size, dtype=bool)
    pooled_std = float(np.sqrt(0.5 * (np.var(g0) + np.var(g1))))
    mean_gap = abs(float(np.mean(g1)) - float(np.mean(g0)))
    if pooled_std < 1e-12:
        separation = 1e6 if mean_gap > 1e-12 else 0.0
    else:
        separation = mean_gap / pooled_std
    # Identify the smaller cluster as the suspected triggered sub-population.
    minority_mask = mask if g1.size <= g0.size else ~mask
    return separation, minority_mask


def detect_activation_backdoor(
    activations: np.ndarray,
    predicted_labels: np.ndarray,
    *,
    separation_threshold: float = 3.5,
    top_k_neurons: int = 4,
) -> ActivationForensicsReport:
    """Run per-class spectral-signature and bimodal separation analysis."""
    arr = np.asarray(activations, dtype=np.float64)
    labels = np.asarray(predicted_labels, dtype=np.int64)
    if arr.ndim != 2 or labels.ndim != 1 or arr.shape[0] != labels.shape[0]:
        raise ValueError("activations (N, D) and predicted_labels (N,) must align")
    if arr.shape[1] < 1 or not np.all(np.isfinite(arr)):
        raise ValueError("activations must be finite with at least 1 feature")

    flagged_classes: list[int] = []
    reports: list[ClassActivationReport] = []

    for cls_id in sorted(int(c) for c in np.unique(labels)):
        idx = np.where(labels == cls_id)[0]
        if idx.size < 6:
            reports.append(
                ClassActivationReport(
                    class_id=cls_id,
                    sample_count=int(idx.size),
                    separation_score=0.0,
                    outlier_indices=[],
                    top_correlated_neurons=[],
                    flagged=False,
                )
            )
            continue

        _, projections, v1 = spectral_signature_scores(arr[idx])
        sep, minority_mask = _bimodal_separation(projections)
        flagged = sep >= separation_threshold
        outliers = [int(idx[i]) for i in np.where(minority_mask)[0]] if flagged else []
        top_neurons = [int(i) for i in np.argsort(np.abs(v1))[::-1][:top_k_neurons]]
        if flagged:
            flagged_classes.append(cls_id)
        reports.append(
            ClassActivationReport(
                class_id=cls_id,
                sample_count=int(idx.size),
                separation_score=sep,
                outlier_indices=outliers,
                top_correlated_neurons=top_neurons,
                flagged=flagged,
            )
        )

    return ActivationForensicsReport(flagged_classes=flagged_classes, class_reports=reports)
