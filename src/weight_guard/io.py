"""Safe tensor checkpoint I/O using safetensors (zero pickle execution).

Supports both eager dictionary loading (``load_safetensors``) and constant-memory
tensor-by-tensor streaming (``iter_safetensors`` / ``iter_safetensors_pairs``) backed by
``safetensors.safe_open``, including pure-NumPy BF16 decoding for LLM checkpoints.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.typing import DTypeLike
from safetensors import safe_open
from safetensors.numpy import save_file


def _require_file(path: str | Path) -> Path:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {file_path}")
    return file_path


def _parse_safetensors_header(file_path: Path) -> tuple[int, dict[str, dict[str, object]]]:
    """Return ``(data_base_offset, header_dict)`` from a ``.safetensors`` file."""
    with file_path.open("rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) < 8:
            raise ValueError(f"truncated safetensors header: {file_path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        header_bytes = fp.read(header_len)
        if len(header_bytes) < header_len:
            raise ValueError(f"truncated safetensors metadata: {file_path}")
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header: {file_path}")
    return 8 + header_len, header


class _SafetensorsReader:
    """Lazy tensor-by-tensor reader over a single ``.safetensors`` file."""

    def __init__(self, file_path: Path) -> None:
        self._path = file_path
        self._handle: object | None = None
        self._bf16_base: int | None = None
        self._bf16_header: dict[str, dict[str, object]] | None = None
        self._bf16_fp: BinaryIO | None = None

    def __enter__(self) -> _SafetensorsReader:
        self._handle = safe_open(str(self._path), framework="numpy")
        self._handle.__enter__()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._bf16_fp is not None:
            self._bf16_fp.close()
            self._bf16_fp = None
        if self._handle is not None:
            self._handle.__exit__(exc_type, exc, tb)
            self._handle = None

    def keys(self) -> list[str]:
        assert self._handle is not None
        return list(self._handle.keys())  # type: ignore[attr-defined]

    def read_tensor(self, name: str, *, dtype: DTypeLike | None = np.float32) -> np.ndarray:
        assert self._handle is not None
        tensor_slice = self._handle.get_slice(name)  # type: ignore[attr-defined]
        if tensor_slice.get_dtype() == "BF16":
            arr = self._read_bf16_as_float32(name)
        else:
            arr = self._handle.get_tensor(name)  # type: ignore[attr-defined]
        if dtype is not None:
            target = np.dtype(dtype)
            if arr.dtype != target:
                arr = arr.astype(target)
        return arr

    def _read_bf16_as_float32(self, name: str) -> np.ndarray:
        if self._bf16_header is None or self._bf16_base is None:
            self._bf16_base, self._bf16_header = _parse_safetensors_header(self._path)
            self._bf16_fp = self._path.open("rb")
        assert self._bf16_fp is not None
        entry = self._bf16_header[name]
        offsets = entry["data_offsets"]
        shape = entry["shape"]
        assert isinstance(offsets, list) and isinstance(shape, list)
        start, end = int(offsets[0]), int(offsets[1])
        self._bf16_fp.seek(self._bf16_base + start)
        raw = self._bf16_fp.read(end - start)
        if len(raw) != end - start:
            raise ValueError(f"truncated BF16 tensor {name!r} in {self._path}")
        u16 = np.frombuffer(raw, dtype="<u2")
        f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return f32.reshape(tuple(int(d) for d in shape))


def iter_safetensors(
    path: str | Path,
    *,
    dtype: DTypeLike | None = np.float32,
) -> Iterator[tuple[str, np.ndarray]]:
    """Stream ``(name, array)`` pairs from a ``.safetensors`` file one tensor at a time."""
    file_path = _require_file(path)

    def _gen() -> Iterator[tuple[str, np.ndarray]]:
        with _SafetensorsReader(file_path) as reader:
            for name in sorted(reader.keys()):
                yield name, reader.read_tensor(name, dtype=dtype)

    return _gen()


def iter_safetensors_pairs(
    clean_path: str | Path,
    suspect_path: str | Path,
    *,
    dtype: DTypeLike | None = np.float32,
) -> Iterator[tuple[str, np.ndarray | None, np.ndarray | None]]:
    """Stream aligned ``(name, clean_arr, suspect_arr)`` pairs one layer at a time."""
    clean_file = _require_file(clean_path)
    suspect_file = _require_file(suspect_path)

    def _gen() -> Iterator[tuple[str, np.ndarray | None, np.ndarray | None]]:
        with _SafetensorsReader(clean_file) as clean_r, _SafetensorsReader(suspect_file) as susp_r:
            clean_keys = set(clean_r.keys())
            susp_keys = set(susp_r.keys())
            for name in sorted(clean_keys | susp_keys):
                yield (
                    name,
                    clean_r.read_tensor(name, dtype=dtype) if name in clean_keys else None,
                    susp_r.read_tensor(name, dtype=dtype) if name in susp_keys else None,
                )

    return _gen()


def load_safetensors(
    path: str | Path,
    *,
    dtype: DTypeLike | None = np.float32,
) -> dict[str, np.ndarray]:
    """Load a ``.safetensors`` file into a dict of NumPy arrays (default ``float32``)."""
    return dict(iter_safetensors(path, dtype=dtype))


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
