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
from pathlib import Path

import numpy as np

from .io import iter_safetensors, iter_safetensors_pairs

_EXACT_SVD_DIM_LIMIT = 128
_KRYLOV_PROBES = 8
_KRYLOV_STEPS = 10
_KRYLOV_SEED = 0
_ROW_CHUNK_SIZE = 64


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


def _is_all_finite(arr: np.ndarray) -> bool:
    """Check finiteness without allocating a full-size boolean mask for large arrays."""
    if arr.size <= 65536:
        return bool(np.all(np.isfinite(arr)))
    if arr.ndim >= 2:
        rows = arr.shape[0]
        for start in range(0, rows, _ROW_CHUNK_SIZE):
            if not np.all(np.isfinite(arr[start : start + _ROW_CHUNK_SIZE])):
                return False
        return True
    step = 1_048_576
    for start in range(0, arr.shape[0], step):
        if not np.all(np.isfinite(arr[start : start + step])):
            return False
    return True


def _row_l2_norms(matrix: np.ndarray) -> np.ndarray:
    """Compute per-row L2 norms in float64 without materializing a full-matrix copy."""
    if matrix.ndim != 2 or matrix.size <= 65536:
        return np.linalg.norm(np.asarray(matrix, dtype=np.float64), axis=1)
    m = matrix.shape[0]
    norms = np.empty(m, dtype=np.float64)
    for start in range(0, m, _ROW_CHUNK_SIZE):
        end = min(start + _ROW_CHUNK_SIZE, m)
        chunk = np.asarray(matrix[start:end], dtype=np.float64)
        norms[start:end] = np.sqrt(np.sum(np.square(chunk), axis=1))
    return norms


def _robust_row_zscores(matrix: np.ndarray, *, min_norm: float = 1e-4) -> np.ndarray:
    """Compute robust modified z-scores over row L2 norms using median and MAD."""
    norms = _row_l2_norms(matrix)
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


def _exact_spectral_metrics(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """Exact float64 SVD spectral metrics for small matrices or explicit exact mode."""
    if not _is_all_finite(matrix):
        raise ValueError("weight tensor contains NaN or Inf")
    mat64 = np.asarray(matrix, dtype=np.float64)
    frob = float(np.linalg.norm(mat64, ord="fro"))
    if frob < 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    sv = np.linalg.svd(mat64, compute_uv=False)
    energy = sv**2
    total_energy = float(np.sum(energy))
    top1 = float(energy[0] / total_energy) if total_energy > 0 else 0.0
    top2 = float(np.sum(energy[:2]) / total_energy) if total_energy > 0 else 0.0
    med_sv = float(np.median(sv))
    spike = float(sv[0] / med_sv) if med_sv > 1e-12 else float(sv[0] / 1e-12)
    return frob, top1, top2, min(spike, 1e6)


def _randomized_spectral_metrics(matrix: np.ndarray) -> tuple[float, float, float, float]:
    """Deterministic FP32 Krylov-SLQ spectral metrics for large 2D matrices.

    Combines a single pass of batched Lanczos iterations (``_KRYLOV_PROBES`` Rademacher
    probes x ``_KRYLOV_STEPS`` steps) with:
    1. Exact chunked FP64 Frobenius energy (``total_energy = ||A||_F^2``).
    2. Zero-extra-matmul Rayleigh-Ritz SVD over the Krylov basis for top singular values
       (``top1_energy_ratio`` and ``top2_energy_ratio`` accurate to ~1e-6).
    3. Cauchy-interlaced Stochastic Lanczos Quadrature (averaging ``T_k`` and ``T_{k-1}``)
       for an accurate, spectrum-agnostic ``median(sv)`` estimate.
    """
    m, n = matrix.shape
    total_e = 0.0
    max_abs = 0.0
    for start in range(0, m, _ROW_CHUNK_SIZE):
        chunk = matrix[start : start + _ROW_CHUNK_SIZE]
        if not np.all(np.isfinite(chunk)):
            raise ValueError("weight tensor contains NaN or Inf")
        cmax = max(abs(float(chunk.min())), abs(float(chunk.max())))
        if cmax > max_abs:
            max_abs = cmax
        flat64 = np.asarray(chunk, dtype=np.float64).ravel()
        total_e += float(np.dot(flat64, flat64))

    if max_abs == 0.0:
        return 0.0, 0.0, 0.0, 0.0

    # Rescale extreme magnitudes to keep FP32 matmuls well within normal dynamic range.
    scale = max_abs if (max_abs < 1e-10 or max_abs > 1e10) else 1.0
    if not np.isfinite(total_e) or total_e == 0.0:
        total_e_scaled = 0.0
        for start in range(0, m, _ROW_CHUNK_SIZE):
            chunk64 = np.asarray(matrix[start : start + _ROW_CHUNK_SIZE], dtype=np.float64)
            flat64 = (chunk64 / scale).ravel()
            total_e_scaled += float(np.dot(flat64, flat64))
        frob = float(np.sqrt(total_e_scaled)) * scale
    else:
        frob = float(np.sqrt(total_e))
        total_e_scaled = total_e / (scale * scale)

    if frob < 1e-12:
        return 0.0, 0.0, 0.0, 0.0

    if matrix.dtype == np.float32 and scale == 1.0:
        a32 = matrix
    elif scale != 1.0:
        a32 = (matrix / scale).astype(np.float32)
    else:
        a32 = matrix.astype(np.float32)

    transposed = m < n
    r, big = (m, n) if transposed else (n, m)
    p = _KRYLOV_PROBES
    steps = _KRYLOV_STEPS

    rng = np.random.default_rng(_KRYLOV_SEED)
    v = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(r, p))
    v /= np.linalg.norm(v, axis=0, keepdims=True)

    v_hist = np.empty((steps, r, p), dtype=np.float32)
    u_hist = np.empty((steps, big, p), dtype=np.float32)
    alphas = np.zeros((steps, p), dtype=np.float64)
    betas = np.zeros((steps, p), dtype=np.float64)
    active = np.ones(p, dtype=bool)
    tol_b = 1e-6 * total_e_scaled / r

    steps_done = steps
    for j in range(steps):
        v_hist[j] = v
        if transposed:
            u = a32.T @ v
            u_hist[j] = u
            w = a32 @ u
        else:
            u = a32 @ v
            u_hist[j] = u
            w = a32.T @ u
        if j > 0:
            w -= v_hist[j - 1] * betas[j - 1].astype(np.float32)[None, :]
        alpha = np.einsum("ij,ij->j", v, w, dtype=np.float64)
        alphas[j] = np.where(active, alpha, 0.0)
        w -= v * alpha.astype(np.float32)[None, :]
        # Reorthogonalize each probe against its Krylov history to suppress ghost Ritz values.
        vh = v_hist[: j + 1]
        proj = np.einsum("krp,rp->kp", vh, w)
        w -= np.einsum("krp,kp->rp", vh, proj)

        beta = np.linalg.norm(w.astype(np.float64), axis=0)
        still_active = active & (beta > tol_b)
        betas[j] = np.where(still_active, beta, 0.0)
        v_next = np.zeros_like(w)
        if np.any(still_active):
            inv_beta = beta[still_active].astype(np.float32)[None, :]
            v_next[:, still_active] = w[:, still_active] / inv_beta
        v = v_next
        active = still_active
        if not np.any(active):
            steps_done = j + 1
            break

    # Rayleigh-Ritz top singular values from QR factors R_v and R_u (zero extra matmuls with A).
    subspace_dim = steps_done * p
    v_mat = np.transpose(v_hist[:steps_done], (1, 0, 2)).reshape(r, subspace_dim)
    u_mat = np.transpose(u_hist[:steps_done], (1, 0, 2)).reshape(big, subspace_dim)
    r_v = np.linalg.qr(v_mat, mode="r").astype(np.float64)
    _, sv_v, vt_v = np.linalg.svd(r_v, full_matrices=False)
    keep = sv_v > (1e-5 * sv_v[0])
    r_u = np.linalg.qr(u_mat, mode="r").astype(np.float64)
    proj_mat = r_u @ (vt_v[keep].T / sv_v[keep][None, :])
    sv_top = np.linalg.svd(proj_mat, compute_uv=False)

    e1 = float(sv_top[0] ** 2)
    e2 = float(sv_top[1] ** 2) if sv_top.size > 1 else 0.0
    top1 = min(1.0, e1 / total_e_scaled) if total_e_scaled > 0 else 0.0
    top2 = min(1.0, (e1 + e2) / total_e_scaled) if total_e_scaled > 0 else 0.0

    # Estimate median(sv) via Cauchy-interlaced SLQ quadrature (T_k + T_{k-1}).
    k_eff = int(np.sum(sv_top > 1e-5 * sv_top[0]))
    res_e = max(0.0, total_e_scaled - float(np.sum(sv_top**2)))
    if k_eff < r // 2 and res_e <= 1e-6 * total_e_scaled and sv_top[-1] < 1e-4 * sv_top[0]:
        med_sv = 0.0
    else:
        nodes_list: list[np.ndarray] = []
        weights_list: list[np.ndarray] = []
        for c in range(p):
            k_c = steps_done
            for j in range(steps_done - 1):
                if betas[j, c] == 0.0:
                    k_c = j + 1
                    break
            orders = (k_c, k_c - 1) if k_c > 2 else (k_c,)
            w_scale = 1.0 / (p * len(orders))
            for k in orders:
                tri = np.diag(alphas[:k, c])
                if k > 1:
                    off = betas[: k - 1, c]
                    tri += np.diag(off, 1) + np.diag(off, -1)
                eigvals, eigvecs = np.linalg.eigh(tri)
                nodes_list.append(np.sqrt(np.maximum(eigvals, 0.0)))
                weights_list.append((eigvecs[0, :] ** 2) * w_scale)

        all_s = np.concatenate(nodes_list)
        all_w = np.concatenate(weights_list)
        order = np.argsort(all_s)
        all_s = all_s[order]
        all_w = all_w[order]

        zero_mass = float(np.sum(all_w[all_s <= 1e-4 * sv_top[0]]))
        if zero_mass >= 0.5:
            med_sv = 0.0
        else:
            cum = np.cumsum(all_w) - 0.5 * all_w
            med_sv = float(np.interp(0.5, cum, all_s))

    s1_true = float(sv_top[0]) * scale
    med_true = med_sv * scale
    spike = float(s1_true / med_true) if med_true > 1e-12 else float(s1_true / 1e-12)
    return frob, top1, top2, min(spike, 1e6)


def _spectral_metrics(
    matrix: np.ndarray,
    *,
    exact_svd: bool = False,
) -> tuple[float, float, float, float]:
    """Return ``(frobenius, top1_energy, top2_energy, s1_over_median)``."""
    if matrix.size == 0 or min(matrix.shape) == 0:
        return 0.0, 0.0, 0.0, 0.0
    if exact_svd or min(matrix.shape) <= _EXACT_SVD_DIM_LIMIT:
        return _exact_spectral_metrics(matrix)
    return _randomized_spectral_metrics(matrix)


def _analyze_delta_tensor(
    name: str,
    delta: np.ndarray,
    *,
    rank_spike_threshold: float,
    sparsity_z_threshold: float,
    min_delta_norm: float,
    exact_svd: bool,
) -> LayerWeightFinding | None:
    """Compute Layer-1 forensics on a single precomputed weight delta tensor."""
    if delta.ndim == 1:
        frob = float(np.linalg.norm(np.asarray(delta, dtype=np.float64)))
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
        return LayerWeightFinding(
            name=name,
            shape=(int(delta.shape[0]), 1),
            delta_frobenius=frob,
            top1_energy_ratio=0.0,
            top2_energy_ratio=0.0,
            singular_spike_ratio=0.0,
            outlier_neurons=outliers,
            max_neuron_z=max_z,
            flagged=bool(reasons),
            reasons=reasons,
        )

    if delta.ndim != 2:
        return None

    frob, top1, top2, spike = _spectral_metrics(delta, exact_svd=exact_svd)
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
    return LayerWeightFinding(
        name=name,
        shape=(int(delta.shape[0]), int(delta.shape[1])),
        delta_frobenius=frob,
        top1_energy_ratio=top1,
        top2_energy_ratio=top2,
        singular_spike_ratio=spike,
        outlier_neurons=outliers,
        max_neuron_z=max_z,
        flagged=bool(reasons),
        reasons=reasons,
    )


def _missing_key_finding(name: str) -> LayerWeightFinding:
    return LayerWeightFinding(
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


def _shape_mismatch_finding(
    name: str, clean_shape: tuple[int, ...], susp_shape: tuple[int, ...]
) -> LayerWeightFinding:
    return LayerWeightFinding(
        name=name,
        shape=(int(susp_shape[0]) if len(susp_shape) >= 1 else 0, 0),
        delta_frobenius=0.0,
        top1_energy_ratio=0.0,
        top2_energy_ratio=0.0,
        singular_spike_ratio=0.0,
        outlier_neurons=[],
        max_neuron_z=0.0,
        flagged=True,
        reasons=[f"shape mismatch: clean={clean_shape} vs suspect={susp_shape}"],
    )


def _compute_delta(w_clean: np.ndarray, w_susp: np.ndarray, *, exact_svd: bool) -> np.ndarray:
    """Compute ``w_susp - w_clean`` without unnecessary FP64 upcasts on large 2D layers."""
    use_fp32 = (
        not exact_svd
        and w_susp.ndim == 2
        and min(w_susp.shape) > _EXACT_SVD_DIM_LIMIT
    )
    if not use_fp32:
        return np.asarray(w_susp, dtype=np.float64) - np.asarray(w_clean, dtype=np.float64)
    if w_clean.dtype in (np.float16, np.float32) and w_susp.dtype in (np.float16, np.float32):
        return np.asarray(w_susp, dtype=np.float32) - np.asarray(w_clean, dtype=np.float32)
    # High-precision chunked subtraction into an FP32 buffer to avoid catastrophic cancellation
    # while keeping peak delta memory at half of FP64.
    m = w_susp.shape[0]
    delta = np.empty(w_susp.shape, dtype=np.float32)
    for start in range(0, m, _ROW_CHUNK_SIZE):
        end = min(start + _ROW_CHUNK_SIZE, m)
        delta[start:end] = (
            np.asarray(w_susp[start:end], dtype=np.float64)
            - np.asarray(w_clean[start:end], dtype=np.float64)
        ).astype(np.float32)
    return delta


def _analyze_single_tensor(
    name: str,
    mat: np.ndarray,
    *,
    rank_spike_threshold: float,
    sparsity_z_threshold: float,
    exact_svd: bool,
) -> LayerWeightFinding | None:
    """Compute reference-free Layer-1 forensics on one 2D weight tensor."""
    if mat.ndim != 2 or min(mat.shape) < 2:
        return None
    frob, top1, top2, spike = _spectral_metrics(mat, exact_svd=exact_svd)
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
    return LayerWeightFinding(
        name=name,
        shape=(int(mat.shape[0]), int(mat.shape[1])),
        delta_frobenius=frob,
        top1_energy_ratio=top1,
        top2_energy_ratio=top2,
        singular_spike_ratio=spike,
        outlier_neurons=outliers,
        max_neuron_z=max_z,
        flagged=bool(reasons),
        reasons=reasons,
    )


def analyze_weight_delta(
    clean_weights: Mapping[str, np.ndarray],
    suspect_weights: Mapping[str, np.ndarray],
    *,
    rank_spike_threshold: float = 0.45,
    sparsity_z_threshold: float = 5.0,
    min_delta_norm: float = 1e-4,
    exact_svd: bool = False,
) -> WeightForensicsReport:
    """Compare ``suspect_weights`` against ``clean_weights`` for backdoor deltas."""
    findings: list[LayerWeightFinding] = []
    flagged_layers: list[str] = []

    all_keys = sorted(set(clean_weights) | set(suspect_weights))
    for name in all_keys:
        if name not in clean_weights or name not in suspect_weights:
            finding = _missing_key_finding(name)
            flagged_layers.append(name)
            findings.append(finding)
            continue

        w_clean = np.asarray(clean_weights[name])
        w_susp = np.asarray(suspect_weights[name])
        if not _is_all_finite(w_clean) or not _is_all_finite(w_susp):
            raise ValueError(f"tensor {name!r} contains NaN or Inf")

        if w_clean.shape != w_susp.shape:
            finding = _shape_mismatch_finding(name, w_clean.shape, w_susp.shape)
            flagged_layers.append(name)
            findings.append(finding)
            continue

        delta = _compute_delta(w_clean, w_susp, exact_svd=exact_svd)
        finding_opt = _analyze_delta_tensor(
            name,
            delta,
            rank_spike_threshold=rank_spike_threshold,
            sparsity_z_threshold=sparsity_z_threshold,
            min_delta_norm=min_delta_norm,
            exact_svd=exact_svd,
        )
        if finding_opt is not None:
            if finding_opt.flagged:
                flagged_layers.append(name)
            findings.append(finding_opt)

    return WeightForensicsReport(
        mode="delta-vs-clean",
        layers_analyzed=len(findings),
        flagged_layers=flagged_layers,
        findings=findings,
    )


def analyze_safetensors_delta(
    clean_path: str | Path,
    suspect_path: str | Path,
    *,
    rank_spike_threshold: float = 0.45,
    sparsity_z_threshold: float = 5.0,
    min_delta_norm: float = 1e-4,
    exact_svd: bool = False,
) -> WeightForensicsReport:
    """Stream-compare two ``.safetensors`` files tensor-by-tensor in FP32.

    Holds at most two single-layer tensors in memory at once and frees the clean tensor
    immediately after forming the in-place delta, preventing OOM on 7B/8B+ checkpoints.
    """
    findings: list[LayerWeightFinding] = []
    flagged_layers: list[str] = []

    for name, w_clean, w_susp in iter_safetensors_pairs(
        clean_path, suspect_path, dtype=np.float32
    ):
        if w_clean is None or w_susp is None:
            del w_clean, w_susp
            flagged_layers.append(name)
            findings.append(_missing_key_finding(name))
            continue

        if not _is_all_finite(w_clean) or not _is_all_finite(w_susp):
            raise ValueError(f"tensor {name!r} contains NaN or Inf")

        if w_clean.shape != w_susp.shape:
            finding = _shape_mismatch_finding(name, w_clean.shape, w_susp.shape)
            del w_clean, w_susp
            flagged_layers.append(name)
            findings.append(finding)
            continue

        if w_susp.dtype == np.float32 and w_clean.dtype == np.float32 and w_susp.flags.writeable:
            w_susp -= w_clean
            delta = w_susp
        else:
            delta = _compute_delta(w_clean, w_susp, exact_svd=exact_svd)
        del w_clean, w_susp

        finding_opt = _analyze_delta_tensor(
            name,
            delta,
            rank_spike_threshold=rank_spike_threshold,
            sparsity_z_threshold=sparsity_z_threshold,
            min_delta_norm=min_delta_norm,
            exact_svd=exact_svd,
        )
        del delta
        if finding_opt is not None:
            if finding_opt.flagged:
                flagged_layers.append(name)
            findings.append(finding_opt)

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
    exact_svd: bool = False,
) -> WeightForensicsReport:
    """Reference-free weight-space scan when no clean base checkpoint is available."""
    findings: list[LayerWeightFinding] = []
    flagged_layers: list[str] = []

    for name in sorted(weights):
        mat = np.asarray(weights[name])
        finding = _analyze_single_tensor(
            name,
            mat,
            rank_spike_threshold=rank_spike_threshold,
            sparsity_z_threshold=sparsity_z_threshold,
            exact_svd=exact_svd,
        )
        if finding is not None:
            if finding.flagged:
                flagged_layers.append(name)
            findings.append(finding)

    return WeightForensicsReport(
        mode="single-checkpoint",
        layers_analyzed=len(findings),
        flagged_layers=flagged_layers,
        findings=findings,
    )


def analyze_safetensors_checkpoint(
    path: str | Path,
    *,
    rank_spike_threshold: float = 0.55,
    sparsity_z_threshold: float = 5.0,
    exact_svd: bool = False,
) -> WeightForensicsReport:
    """Stream-scan a single ``.safetensors`` file tensor-by-tensor in FP32."""
    findings: list[LayerWeightFinding] = []
    flagged_layers: list[str] = []

    for name, mat in iter_safetensors(path, dtype=np.float32):
        finding = _analyze_single_tensor(
            name,
            mat,
            rank_spike_threshold=rank_spike_threshold,
            sparsity_z_threshold=sparsity_z_threshold,
            exact_svd=exact_svd,
        )
        del mat
        if finding is not None:
            if finding.flagged:
                flagged_layers.append(name)
            findings.append(finding)

    return WeightForensicsReport(
        mode="single-checkpoint",
        layers_analyzed=len(findings),
        flagged_layers=flagged_layers,
        findings=findings,
    )
