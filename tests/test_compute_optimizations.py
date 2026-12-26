"""Tests for randomized FP32 Krylov-SLQ SVD and streaming safetensors forensics."""

from __future__ import annotations

import gc
import importlib.util
import json
import struct
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from weight_guard import (
    analyze_safetensors_checkpoint,
    analyze_safetensors_delta,
    analyze_single_checkpoint,
    analyze_weight_delta,
    iter_safetensors,
    iter_safetensors_pairs,
    load_safetensors,
    save_safetensors,
)
from weight_guard.weight_forensics import _EXACT_SVD_DIM_LIMIT, _spectral_metrics


def _write_bf16_safetensors(tensors: dict[str, np.ndarray], path: Path) -> Path:
    """Write a standard safetensors file with raw BF16 payloads (no torch required)."""
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        bf16_u16 = (f32.view(np.uint32) >> np.uint32(16)).astype("<u2")
        raw = bf16_u16.tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(f32.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        for chunk in chunks:
            fp.write(chunk)
    return path


def test_small_matrix_exact_svd_equivalence() -> None:
    rng = np.random.default_rng(123)
    for shape in [(16, 16), (64, 128), (128, 128), (128, 256), (256, 128)]:
        assert min(shape) <= _EXACT_SVD_DIM_LIMIT
        mat = rng.normal(0.0, 0.2, size=shape)
        default_res = _spectral_metrics(mat)
        exact_res = _spectral_metrics(mat, exact_svd=True)
        assert default_res == exact_res

    assert _spectral_metrics(np.zeros((0, 8))) == (0.0, 0.0, 0.0, 0.0)
    assert _spectral_metrics(np.zeros((256, 256), dtype=np.float32)) == (0.0, 0.0, 0.0, 0.0)

    bad_small = np.ones((16, 16))
    bad_small[3, 4] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        _spectral_metrics(bad_small)

    bad_large = np.ones((256, 256), dtype=np.float32)
    bad_large[200, 10] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        _spectral_metrics(bad_large)


def test_large_matrix_randomized_svd_accuracy_and_determinism() -> None:
    rng = np.random.default_rng(77)

    for shape in [(256, 256), (256, 512), (512, 256)]:
        m, n = shape
        # 1. Clean Gaussian diffuse matrix
        gauss = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        ex = _spectral_metrics(gauss, exact_svd=True)
        ap = _spectral_metrics(gauss)
        assert ap == _spectral_metrics(gauss)  # 100% deterministic
        assert abs(ap[0] - ex[0]) / ex[0] < 1e-5
        assert abs(ap[1] - ex[1]) < 1e-4
        assert abs(ap[2] - ex[2]) < 2e-4
        assert abs(ap[3] - ex[3]) / ex[3] < 0.10

        # 2. Rank-1 spiked backdoor + Gaussian background
        u = rng.normal(0.0, 1.0, size=(m, 1)).astype(np.float32)
        v = rng.normal(0.0, 1.0, size=(1, n)).astype(np.float32)
        u /= np.linalg.norm(u)
        v /= np.linalg.norm(v)
        spiked = (gauss + (float(np.linalg.norm(gauss)) * np.sqrt(3.0)) * (u @ v)).astype(
            np.float32
        )
        ex_s = _spectral_metrics(spiked, exact_svd=True)
        ap_s = _spectral_metrics(spiked)
        assert abs(ap_s[0] - ex_s[0]) / ex_s[0] < 1e-5
        assert abs(ap_s[1] - ex_s[1]) < 1e-5
        assert abs(ap_s[2] - ex_s[2]) < 1e-4
        assert abs(ap_s[3] - ex_s[3]) / ex_s[3] < 0.15

        # 3. Pure rank-4 LoRA delta (bulk singular values are zero -> spike saturates at 1e6)
        lora = (
            rng.normal(0.0, 0.1, size=(m, 4)).astype(np.float32)
            @ rng.normal(0.0, 0.1, size=(4, n)).astype(np.float32)
        )
        ex_l = _spectral_metrics(lora, exact_svd=True)
        ap_l = _spectral_metrics(lora)
        assert abs(ap_l[1] - ex_l[1]) < 1e-5
        assert abs(ap_l[2] - ex_l[2]) < 1e-5
        assert ap_l[3] == 1e6

        # 4. Realistic decaying power-law spectrum
        r = min(m, n)
        decay = (1.0 / (1.0 + np.arange(r, dtype=np.float32) / 32.0)).astype(np.float32)
        powerlaw = gauss * (decay[:, None] if m <= n else decay[None, :])
        ex_p = _spectral_metrics(powerlaw, exact_svd=True)
        ap_p = _spectral_metrics(powerlaw)
        assert abs(ap_p[1] - ex_p[1]) < 1e-5
        assert abs(ap_p[2] - ex_p[2]) < 1e-5
        assert abs(ap_p[3] - ex_p[3]) / ex_p[3] < 0.25

    # 5. Extreme dynamic range & identity matrix
    for mat in [
        rng.normal(0.0, 1e20, size=(200, 200)),
        rng.normal(0.0, 1e-8, size=(200, 200)),
        np.eye(200, dtype=np.float32),
    ]:
        ex_e = _spectral_metrics(mat, exact_svd=True)
        ap_e = _spectral_metrics(mat)
        assert abs(ap_e[0] - ex_e[0]) / max(ex_e[0], 1e-30) < 1e-5
        assert abs(ap_e[1] - ex_e[1]) < 1e-4
        assert abs(ap_e[3] - ex_e[3]) / ex_e[3] < 0.10


def test_large_layer_detection_verdict_parity() -> None:
    rng = np.random.default_rng(99)
    clean = {
        "layer_clean": rng.normal(0.0, 0.05, size=(256, 512)).astype(np.float32),
        "layer_lora": rng.normal(0.0, 0.05, size=(256, 512)).astype(np.float32),
        "layer_sparse": rng.normal(0.0, 0.05, size=(256, 512)).astype(np.float32),
    }
    benign = {
        k: (v + rng.normal(0.0, 0.002, size=v.shape).astype(np.float32)) for k, v in clean.items()
    }
    rep_benign_fast = analyze_weight_delta(clean, benign, exact_svd=False)
    rep_benign_exact = analyze_weight_delta(clean, benign, exact_svd=True)
    assert rep_benign_fast.suspicious is False
    assert rep_benign_fast.flagged_layers == rep_benign_exact.flagged_layers == []

    poisoned = {k: v.copy() for k, v in benign.items()}
    u = rng.normal(0.0, 1.0, size=(256, 1)).astype(np.float32)
    v = rng.normal(0.0, 1.0, size=(1, 512)).astype(np.float32)
    poisoned["layer_lora"] += 0.25 * (u @ v)
    poisoned["layer_sparse"][42, :] += 1.5

    rep_fast = analyze_weight_delta(clean, poisoned, exact_svd=False)
    rep_exact = analyze_weight_delta(clean, poisoned, exact_svd=True)
    assert rep_fast.suspicious is True
    assert rep_fast.flagged_layers == rep_exact.flagged_layers == ["layer_lora", "layer_sparse"]


def test_streaming_vs_dict_parity_delta_and_single(tmp_path: Path) -> None:
    rng = np.random.default_rng(2025)
    clean = {
        "w_clean": rng.normal(0.0, 0.05, size=(200, 200)).astype(np.float32),
        "w_spiked": rng.normal(0.0, 0.05, size=(200, 300)).astype(np.float32),
        "w_sparse": rng.normal(0.0, 0.05, size=(200, 200)).astype(np.float32),
        "w_shape": rng.normal(0.0, 0.05, size=(64, 64)).astype(np.float32),
        "b_bias": np.zeros(64, dtype=np.float32),
        "conv3d": rng.normal(0.0, 0.05, size=(4, 4, 4)).astype(np.float32),
        "only_clean": np.ones((16, 16), dtype=np.float32),
    }
    suspect = {
        "w_clean": clean["w_clean"] + rng.normal(0.0, 0.001, size=(200, 200)).astype(np.float32),
        "w_spiked": clean["w_spiked"]
        + 0.3
        * (
            rng.normal(0.0, 1.0, size=(200, 1)).astype(np.float32)
            @ rng.normal(0.0, 1.0, size=(1, 300)).astype(np.float32)
        ),
        "w_sparse": clean["w_sparse"].copy(),
        "w_shape": np.zeros((64, 32), dtype=np.float32),
        "b_bias": np.zeros(64, dtype=np.float32),
        "conv3d": clean["conv3d"].copy(),
        "only_suspect": np.ones((16, 16), dtype=np.float32),
    }
    suspect["w_sparse"][11, :] += 5.0
    suspect["b_bias"][7] = 25.0

    clean_path = save_safetensors(clean, tmp_path / "clean.safetensors")
    susp_path = save_safetensors(suspect, tmp_path / "suspect.safetensors")

    stream_delta = analyze_safetensors_delta(clean_path, susp_path)
    dict_delta = analyze_weight_delta(load_safetensors(clean_path), load_safetensors(susp_path))
    assert stream_delta.to_dict() == dict_delta.to_dict()
    assert set(stream_delta.flagged_layers) == {
        "b_bias",
        "only_clean",
        "only_suspect",
        "w_shape",
        "w_sparse",
        "w_spiked",
    }

    stream_single = analyze_safetensors_checkpoint(susp_path)
    dict_single = analyze_single_checkpoint(load_safetensors(susp_path))
    assert stream_single.to_dict() == dict_single.to_dict()

    # Eager FileNotFoundError on missing files
    missing = tmp_path / "missing.safetensors"
    with pytest.raises(FileNotFoundError):
        iter_safetensors(missing)
    with pytest.raises(FileNotFoundError):
        iter_safetensors_pairs(clean_path, missing)
    with pytest.raises(FileNotFoundError):
        analyze_safetensors_delta(missing, susp_path)
    with pytest.raises(FileNotFoundError):
        analyze_safetensors_checkpoint(missing)

    # NaN rejection in streaming mode
    nan_path = tmp_path / "nan.safetensors"
    nan_w = clean["w_clean"].copy()
    nan_w[5, 5] = np.nan
    save_file({"w_clean": nan_w}, str(nan_path))
    with pytest.raises(ValueError, match="NaN or Inf"):
        analyze_safetensors_delta(clean_path, nan_path)


def test_load_safetensors_dtype_option(tmp_path: Path) -> None:
    p = tmp_path / "fp16.safetensors"
    save_file({"w": np.ones((8, 8), dtype=np.float16)}, str(p))
    assert load_safetensors(p)["w"].dtype == np.float32
    assert load_safetensors(p, dtype=np.float64)["w"].dtype == np.float64
    assert load_safetensors(p, dtype=None)["w"].dtype == np.float16


def test_bf16_safetensors_streaming_and_detection(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    w_clean = rng.normal(0.0, 0.05, size=(192, 256)).astype(np.float32)
    u = rng.normal(0.0, 1.0, size=(192, 1)).astype(np.float32)
    v = rng.normal(0.0, 1.0, size=(1, 256)).astype(np.float32)
    w_susp = w_clean + 0.4 * (u @ v)

    clean_bf16 = _write_bf16_safetensors({"proj.weight": w_clean}, tmp_path / "clean_bf16.st")
    susp_bf16 = _write_bf16_safetensors({"proj.weight": w_susp}, tmp_path / "susp_bf16.st")

    loaded = load_safetensors(clean_bf16)
    assert loaded["proj.weight"].dtype == np.float32
    assert loaded["proj.weight"].shape == (192, 256)
    assert np.allclose(loaded["proj.weight"], w_clean, atol=5e-3)

    rep = analyze_safetensors_delta(clean_bf16, susp_bf16)
    assert rep.suspicious is True
    assert rep.flagged_layers == ["proj.weight"]


def test_streaming_peak_memory_is_bounded_to_single_layer(tmp_path: Path) -> None:
    """Streaming 12 x (512x1024) FP16 layers must stay far below eager dict RAM."""
    rng = np.random.default_rng(314)
    n_layers = 12
    shape = (512, 1024)  # 1 MB FP16 -> 2 MB FP32 per tensor; 12 layers x 2 files = 48 MB FP32
    clean_map: dict[str, np.ndarray] = {}
    susp_map: dict[str, np.ndarray] = {}
    for i in range(n_layers):
        w = rng.normal(0.0, 0.05, size=shape).astype(np.float16)
        delta = rng.normal(0.0, 0.002, size=shape).astype(np.float32)
        if i == 5:
            u = rng.normal(0.0, 1.0, size=(shape[0], 1)).astype(np.float32)
            v = rng.normal(0.0, 1.0, size=(1, shape[1])).astype(np.float32)
            delta += 0.3 * (u @ v)
        clean_map[f"layer_{i:02d}"] = w
        susp_map[f"layer_{i:02d}"] = (w.astype(np.float32) + delta).astype(np.float16)

    clean_p = tmp_path / "clean_12.safetensors"
    susp_p = tmp_path / "susp_12.safetensors"
    save_file(clean_map, str(clean_p))
    save_file(susp_map, str(susp_p))
    del clean_map, susp_map
    gc.collect()

    tracemalloc.start()
    rep = analyze_safetensors_delta(clean_p, susp_p)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert rep.layers_analyzed == n_layers
    assert "layer_05" in rep.flagged_layers
    peak_mb = peak_bytes / (1024 * 1024)
    # Two eager FP32 dicts alone would require >= 48 MB (FP64 >= 96 MB).
    # Streaming holds at most 1 layer pair + tiny Krylov scratch (~6-10 MB).
    assert peak_mb < 16.0, f"streaming peak memory too high: {peak_mb:.2f} MB"


def test_spark_benchmark_scan_shard_dir_streams_shards(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "spark_benchmark", repo_root / "lab" / "spark_benchmark.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(7)
    clean_dir = tmp_path / "clean"
    susp_dir = tmp_path / "suspect"
    clean_dir.mkdir()
    susp_dir.mkdir()

    w0 = rng.normal(0.0, 0.05, size=(160, 160)).astype(np.float32)
    w1 = rng.normal(0.0, 0.05, size=(160, 160)).astype(np.float32)
    save_safetensors({"w": w0}, clean_dir / "shard-0001.safetensors")
    w0_benign = w0 + rng.normal(0.0, 0.001, size=(160, 160))
    save_safetensors({"w": w0_benign}, susp_dir / "shard-0001.safetensors")

    u = rng.normal(0.0, 1.0, size=(160, 1)).astype(np.float32)
    v = rng.normal(0.0, 1.0, size=(1, 160)).astype(np.float32)
    save_safetensors({"w": w1}, clean_dir / "shard-0002.safetensors")
    save_safetensors({"w": w1 + 0.5 * (u @ v)}, susp_dir / "shard-0002.safetensors")

    report = mod.scan_shard_dir(susp_dir, clean_dir)
    assert report["shards_scanned"] == 2
    assert report["suspicious"] is True
    assert report["flagged_shards"] == ["shard-0002.safetensors"]
