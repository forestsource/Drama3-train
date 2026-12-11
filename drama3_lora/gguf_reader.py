"""Zero-dependency GGUF v2/v3 reader and Q8_0/F16/F32 dequantizer for Drama 3 GGUF files.

Reads metadata and selected tensors (e.g. `ad.*` 231 tensors) directly from a 22GB+
GGUF file via offset seeks without loading the 35B backbone into RAM.

Quantization layout strictly follows ggml (`ggml-common.h`):
  - GGML_TYPE_F32 (0): 4 bytes / element
  - GGML_TYPE_F16 (1): 2 bytes / element
  - GGML_TYPE_Q8_0 (8): block size QK8_0=32, 34 bytes/block = float16 d (2B) + int8[32] qs (32B)
    dequantized value: float32(d) * float32(qs[i])

Tensor dimensions follow GGUF/ggml convention:
  - GGUF stores `ne = [ne0, ne1, ...]` with `ne0` fastest-varying.
  - Row-major NumPy/PyTorch shape is `tuple(reversed(ne))` = `(..., ne1, ne0)`.
  - For a 2D Linear weight stored in GGUF as `ne = [in_features, out_features]`,
    the NumPy/PyTorch shape is `(out_features, in_features)` — directly compatible
    with `nn.Linear(in_features, out_features).weight` without transpose.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterable

import numpy as np
import torch

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor element types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q8_1 = 9
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15

GGML_TYPE_NAMES: dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q4_1: "Q4_1",
    GGML_TYPE_Q5_0: "Q5_0",
    GGML_TYPE_Q5_1: "Q5_1",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q8_1: "Q8_1",
    GGML_TYPE_Q2_K: "Q2_K",
    GGML_TYPE_Q3_K: "Q3_K",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_Q5_K: "Q5_K",
    GGML_TYPE_Q6_K: "Q6_K",
    GGML_TYPE_Q8_K: "Q8_K",
}

# (block_elements, block_bytes)
GGML_TYPE_LAYOUT: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q5_1: (32, 24),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q8_1: (32, 36),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_Q8_K: (256, 292),
}

_SCALAR_FORMATS: dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

_SCALAR_NUMPY_DTYPES: dict[int, str] = {
    GGUF_TYPE_UINT8: "<u1",
    GGUF_TYPE_INT8: "<i1",
    GGUF_TYPE_UINT16: "<u2",
    GGUF_TYPE_INT16: "<i2",
    GGUF_TYPE_UINT32: "<u4",
    GGUF_TYPE_INT32: "<i4",
    GGUF_TYPE_FLOAT32: "<f4",
    GGUF_TYPE_BOOL: "?",
    GGUF_TYPE_UINT64: "<u8",
    GGUF_TYPE_INT64: "<i8",
    GGUF_TYPE_FLOAT64: "<f8",
}


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    ne: tuple[int, ...]  # ggml order [ne0, ne1, ...]
    ggml_type: int
    offset: int  # relative to tensor data section start

    @property
    def shape(self) -> tuple[int, ...]:
        """Row-major NumPy/PyTorch shape (..., ne1, ne0)."""
        return tuple(reversed(self.ne))

    @property
    def numel(self) -> int:
        n = 1
        for d in self.ne:
            n *= d
        return n

    @property
    def type_name(self) -> str:
        return GGML_TYPE_NAMES.get(self.ggml_type, f"TYPE_{self.ggml_type}")

    @property
    def nbytes(self) -> int:
        if self.ggml_type not in GGML_TYPE_LAYOUT:
            raise ValueError(f"Unsupported ggml_type={self.ggml_type} for tensor {self.name}")
        qk, block_bytes = GGML_TYPE_LAYOUT[self.ggml_type]
        if self.numel % qk != 0:
            raise ValueError(
                f"Tensor {self.name} numel={self.numel} not divisible by block size {qk}"
            )
        return (self.numel // qk) * block_bytes


def dequantize_q4_k(raw: bytes | memoryview | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML_TYPE_Q4_K raw bytes into contiguous float32 array of `shape`.

    Matches ggml-quants.c::dequantize_row_q4_K (QK_K=256, 144 bytes/block):
      bytes[0:2]   = f16 d
      bytes[2:4]   = f16 dmin
      bytes[4:16]  = uint8 scales[12] (8x 6-bit sc + 8x 6-bit m)
      bytes[16:144]= uint8 qs[128]    (4 groups of 32 bytes; low nibble then high nibble)
    """
    numel = 1
    for d in shape:
        numel *= d
    if numel % 256 != 0:
        raise ValueError(f"Q4_K numel={numel} must be a multiple of 256")
    n_blocks = numel // 256
    expected_bytes = n_blocks * 144
    buf = np.frombuffer(raw, dtype=np.uint8)
    if buf.size != expected_bytes:
        raise ValueError(f"Q4_K buffer size {buf.size} != expected {expected_bytes}")
    blocks = buf.reshape(n_blocks, 144)
    d = blocks[:, 0:2].copy().view("<f2").astype(np.float32)  # [N, 1]
    dmin = blocks[:, 2:4].copy().view("<f2").astype(np.float32)  # [N, 1]
    sc_bytes = blocks[:, 4:16]  # [N, 12]
    sc = np.empty((n_blocks, 8), dtype=np.uint8)
    m = np.empty((n_blocks, 8), dtype=np.uint8)
    sc[:, 0:4] = sc_bytes[:, 0:4] & 63
    m[:, 0:4] = sc_bytes[:, 4:8] & 63
    sc[:, 4:8] = (sc_bytes[:, 8:12] & 0x0F) | ((sc_bytes[:, 0:4] >> 6) << 4)
    m[:, 4:8] = (sc_bytes[:, 8:12] >> 4) | ((sc_bytes[:, 4:8] >> 6) << 4)

    d_eff = d * sc.astype(np.float32)  # [N, 8]
    m_eff = dmin * m.astype(np.float32)  # [N, 8]

    qs = blocks[:, 16:144].reshape(n_blocks, 4, 32)
    q_lo = qs & 0x0F
    q_hi = qs >> 4
    q_8x32 = np.stack((q_lo, q_hi), axis=2).reshape(n_blocks, 8, 32).astype(np.float32)
    out = (q_8x32 * d_eff[:, :, None] - m_eff[:, :, None]).reshape(shape)
    return np.ascontiguousarray(out, dtype=np.float32)


def dequantize_q4_k_torch(
    packed_u8: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Vectorized PyTorch (CPU/CUDA) Q4_K dequantizer matching ggml dequantize_row_q4_K.

    packed_u8: uint8 tensor of shape [..., n_blocks, 144]
    returns: tensor of shape [..., n_blocks * 256] in `out_dtype`.
    """
    if packed_u8.dtype != torch.uint8 or packed_u8.shape[-1] != 144:
        raise ValueError(
            f"dequantize_q4_k_torch expects uint8 tensor with last dim 144; got {packed_u8.dtype} {tuple(packed_u8.shape)}"
        )
    prefix = packed_u8.shape[:-2]
    n_blocks = packed_u8.shape[-2]
    flat = packed_u8.reshape(-1, 144).contiguous()
    nb = flat.shape[0]

    # Interpret first 4 bytes per block as two little-endian float16 values [d, dmin].
    dm = flat[:, :4].contiguous().view(torch.float16).to(torch.float32)  # [nb, 2]
    d = dm[:, 0:1]  # [nb, 1]
    dmin = dm[:, 1:2]  # [nb, 1]

    sc_bytes = flat[:, 4:16].to(torch.int32)  # [nb, 12]
    sc_lo = sc_bytes[:, 0:4] & 63
    m_lo = sc_bytes[:, 4:8] & 63
    sc_hi = (sc_bytes[:, 8:12] & 0x0F) | ((sc_bytes[:, 0:4] >> 6) << 4)
    m_hi = (sc_bytes[:, 8:12] >> 4) | ((sc_bytes[:, 4:8] >> 6) << 4)
    sc = torch.cat((sc_lo, sc_hi), dim=1).to(torch.float32)  # [nb, 8]
    m = torch.cat((m_lo, m_hi), dim=1).to(torch.float32)  # [nb, 8]

    d_eff = (d * sc).unsqueeze(-1)  # [nb, 8, 1]
    m_eff = (dmin * m).unsqueeze(-1)  # [nb, 8, 1]

    qs = flat[:, 16:144].reshape(nb, 4, 32)
    q_lo = (qs & 0x0F).to(torch.float32)
    q_hi = (qs >> 4).to(torch.float32)
    q_8x32 = torch.stack((q_lo, q_hi), dim=2).reshape(nb, 8, 32)
    vals = (q_8x32 * d_eff - m_eff).reshape(*prefix, n_blocks * 256)
    return vals.to(out_dtype)


def dequantize_q8_0(raw: bytes | memoryview | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize GGML_TYPE_Q8_0 raw bytes into contiguous float32 array of `shape`."""
    numel = 1
    for d in shape:
        numel *= d
    if numel % 32 != 0:
        raise ValueError(f"Q8_0 numel={numel} must be a multiple of 32")
    n_blocks = numel // 32
    expected_bytes = n_blocks * 34
    buf = np.frombuffer(raw, dtype=np.uint8)
    if buf.size != expected_bytes:
        raise ValueError(f"Q8_0 buffer size {buf.size} != expected {expected_bytes}")
    blocks = buf.reshape(n_blocks, 34)
    scales = blocks[:, :2].copy().view("<f2").astype(np.float32)  # [n_blocks, 1]
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)  # [n_blocks, 32]
    out = (qs * scales).reshape(shape)
    return np.ascontiguousarray(out, dtype=np.float32)


def quantize_q8_0(values: np.ndarray) -> bytes:
    """Quantize a float32 array into GGML_TYPE_Q8_0 bytes matching ggml_quantize_q8_0."""
    arr = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if arr.size % 32 != 0:
        raise ValueError(f"Q8_0 quantization requires numel divisible by 32; got {arr.size}")
    blocks = arr.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    d_f32 = amax / np.float32(127.0)
    d_f16 = d_f32.astype("<f2")
    d_eff = d_f16.astype(np.float32)
    inv_d = np.where(d_eff != 0.0, np.float32(1.0) / d_eff, np.float32(0.0))
    # ggml uses round-to-nearest-away-from-zero clipped to [-127, 127]
    scaled = blocks * inv_d
    qs = np.clip(np.trunc(scaled + np.where(scaled >= 0, 0.5, -0.5)), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def compute_file_sha256(path: str | Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file, reusing sibling SHA256SUMS.txt only if verified."""
    p = Path(path)
    digest = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_sha256sums_entry(gguf_path: str | Path) -> str | None:
    """Read expected SHA-256 from sibling SHA256SUMS.txt if present (non-authoritative helper)."""
    p = Path(gguf_path)
    sums = p.parent / "SHA256SUMS.txt"
    if not sums.is_file():
        return None
    for line in sums.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1].lstrip("*") == p.name and len(parts[0]) == 64:
            return parts[0].lower()
    return None


def compute_gguf_header_fingerprint(path: str | Path) -> str:
    """Fast cryptographic fingerprint over GGUF header + metadata + tensor directory + file size.

    This is used alongside full SHA-256 so repeated quick checks don't re-hash 22GB unless
    requested, while still detecting any metadata/tensor layout/size change.
    """
    p = Path(path)
    reader = GGUFReader(p)
    digest = hashlib.sha256()
    digest.update(struct.pack("<Q", p.stat().st_size))
    with p.open("rb") as f:
        digest.update(f.read(reader.data_offset))
    return digest.hexdigest()


GGUF_IDENTITY_POLICY_STRICT_FULL = "full_sha256_strict"


def compute_gguf_identity_sha256(
    path: str | Path,
    *,
    cache_dir: str | Path | None = None,
    force_rehash: bool = False,
) -> dict[str, Any]:
    """Return strict full-file SHA-256 identity metadata for a GGUF file.

    Policy (`full_sha256_strict`):
      - Computes the full SHA-256 over every byte of the GGUF file at least once and persists
        `(file_size, mtime_ns, header_sha256, full_sha256, policy)` into a metadata sidecar.
      - Reuses the persisted `full_sha256` only when `file_size`, `mtime_ns`, and `header_sha256`
        all match and `force_rehash` is False.
      - If a sibling `SHA256SUMS.txt` entry exists for the file, verifies that the computed
        `full_sha256` matches it and raises ValueError on mismatch.
    """
    p = Path(path).resolve()
    st = p.stat()
    file_size = int(st.st_size)
    mtime_ns = int(st.st_mtime_ns)
    header_sha256 = compute_gguf_header_fingerprint(p)

    if cache_dir is not None:
        id_dir = Path(cache_dir) / "gguf_identity"
        id_dir.mkdir(parents=True, exist_ok=True)
        meta_path = id_dir / f"{p.name}.{header_sha256[:16]}.identity.json"
    else:
        meta_path = p.parent / f".{p.name}.identity.json"

    if not force_rehash and meta_path.is_file():
        try:
            saved = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                saved.get("policy") == GGUF_IDENTITY_POLICY_STRICT_FULL
                and int(saved.get("file_size", -1)) == file_size
                and int(saved.get("mtime_ns", -1)) == mtime_ns
                and saved.get("header_sha256") == header_sha256
                and isinstance(saved.get("full_sha256"), str)
                and len(saved["full_sha256"]) == 64
            ):
                return {**saved, "cached": True, "identity_meta_path": str(meta_path)}
        except Exception:
            pass

    full_sha256 = compute_file_sha256(p)
    expected_from_sums = read_sha256sums_entry(p)
    if expected_from_sums is not None and full_sha256 != expected_from_sums:
        raise ValueError(
            f"GGUF full SHA-256 mismatch against SHA256SUMS.txt for {p}: "
            f"actual={full_sha256} != expected={expected_from_sums}"
        )

    record: dict[str, Any] = {
        "policy": GGUF_IDENTITY_POLICY_STRICT_FULL,
        "path": str(p),
        "filename": p.name,
        "file_size": file_size,
        "mtime_ns": mtime_ns,
        "header_sha256": header_sha256,
        "full_sha256": full_sha256,
        "sha256sums_verified": expected_from_sums is not None,
    }
    try:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = meta_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_p, meta_path)
    except OSError:
        pass
    return {**record, "cached": False, "identity_meta_path": str(meta_path)}


class GGUFReader:
    """Lightweight random-access reader for GGUF v2/v3 files."""

    def __init__(self, path: str | Path, *, load_large_arrays: bool = False) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"GGUF file not found: {self.path}")
        self.file_size = self.path.stat().st_size
        self.version: int = 0
        self.tensor_count: int = 0
        self.kv_count: int = 0
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self.tensor_order: list[str] = []
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self.data_offset: int = 0
        self._parse(load_large_arrays=load_large_arrays)

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def _read_exact(self, f: BinaryIO, n: int) -> bytes:
        data = f.read(n)
        if len(data) != n:
            raise ValueError(f"Unexpected EOF reading {self.path}")
        return data

    def _read_string(self, f: BinaryIO) -> str:
        (n,) = struct.unpack("<Q", self._read_exact(f, 8))
        raw = self._read_exact(f, n)
        return raw.decode("utf-8", errors="replace")

    def _read_value(self, f: BinaryIO, vtype: int, *, load_large_arrays: bool) -> Any:
        if vtype == GGUF_TYPE_STRING:
            return self._read_string(f)
        if vtype in _SCALAR_FORMATS:
            fmt = _SCALAR_FORMATS[vtype]
            return struct.unpack(fmt, self._read_exact(f, struct.calcsize(fmt)))[0]
        if vtype == GGUF_TYPE_ARRAY:
            elem_type, count = struct.unpack("<IQ", self._read_exact(f, 12))
            if elem_type == GGUF_TYPE_STRING:
                if not load_large_arrays and count > 8192:
                    # Still read strings if requested, otherwise skip quickly.
                    for _ in range(count):
                        (slen,) = struct.unpack("<Q", self._read_exact(f, 8))
                        f.seek(slen, os.SEEK_CUR)
                    return f"<skipped string[{count}]>"
                return [self._read_string(f) for _ in range(count)]
            if elem_type in _SCALAR_NUMPY_DTYPES:
                dt = np.dtype(_SCALAR_NUMPY_DTYPES[elem_type])
                nbytes = count * dt.itemsize
                if not load_large_arrays and count > 16384:
                    f.seek(nbytes, os.SEEK_CUR)
                    return f"<skipped array[{count}]>"
                raw = self._read_exact(f, nbytes)
                return np.frombuffer(raw, dtype=dt).tolist()
            if elem_type == GGUF_TYPE_ARRAY:
                return [
                    self._read_value(f, GGUF_TYPE_ARRAY, load_large_arrays=load_large_arrays)
                    for _ in range(count)
                ]
            raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")

    def _parse(self, *, load_large_arrays: bool) -> None:
        with self.path.open("rb") as f:
            magic, version, tensor_count, kv_count = struct.unpack("<IIQQ", self._read_exact(f, 24))
            if magic != GGUF_MAGIC:
                raise ValueError(f"{self.path} is not a GGUF file (magic=0x{magic:08x})")
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {version} in {self.path}")
            self.version = int(version)
            self.tensor_count = int(tensor_count)
            self.kv_count = int(kv_count)

            for _ in range(self.kv_count):
                key = self._read_string(f)
                (vtype,) = struct.unpack("<I", self._read_exact(f, 4))
                # Always keep output.token_ids and small arrays; only skip huge tokenizer arrays when load_large_arrays=False.
                keep = load_large_arrays or not key.startswith("drama3.tokenizer.")
                val = self._read_value(f, vtype, load_large_arrays=keep)
                self.metadata[key] = val

            if "general.alignment" in self.metadata:
                self.alignment = int(self.metadata["general.alignment"])

            for _ in range(self.tensor_count):
                name = self._read_string(f)
                (n_dims,) = struct.unpack("<I", self._read_exact(f, 4))
                ne = struct.unpack(f"<{n_dims}Q", self._read_exact(f, 8 * n_dims))
                ggml_type, offset = struct.unpack("<IQ", self._read_exact(f, 12))
                info = GGUFTensorInfo(
                    name=name,
                    ne=tuple(int(d) for d in ne),
                    ggml_type=int(ggml_type),
                    offset=int(offset),
                )
                self.tensors[name] = info
                self.tensor_order.append(name)

            pos = f.tell()
            rem = pos % self.alignment
            self.data_offset = pos if rem == 0 else pos + (self.alignment - rem)

    def get_meta(self, key: str, default: Any = None) -> Any:
        return self.metadata.get(key, default)

    def require_meta(self, key: str) -> Any:
        if key not in self.metadata:
            raise KeyError(f"GGUF {self.path} missing required metadata key: {key!r}")
        return self.metadata[key]

    def read_tensor_raw(self, name: str, fp: BinaryIO | None = None) -> bytes:
        info = self.tensors[name]
        abs_offset = self.data_offset + info.offset
        nbytes = info.nbytes
        if fp is not None:
            fp.seek(abs_offset)
            data = fp.read(nbytes)
        else:
            with self.path.open("rb") as f:
                f.seek(abs_offset)
                data = f.read(nbytes)
        if len(data) != nbytes:
            raise ValueError(f"Short read for tensor {name}: got {len(data)} != {nbytes}")
        return data

    def read_tensor_f32(self, name: str, fp: BinaryIO | None = None) -> np.ndarray:
        """Read and dequantize a single F32/F16/Q8_0 tensor into contiguous float32 ndarray."""
        info = self.tensors[name]
        raw = self.read_tensor_raw(name, fp=fp)
        if info.ggml_type == GGML_TYPE_F32:
            arr = np.frombuffer(raw, dtype="<f4").reshape(info.shape)
            return np.ascontiguousarray(arr, dtype=np.float32)
        if info.ggml_type == GGML_TYPE_F16:
            arr = np.frombuffer(raw, dtype="<f2").reshape(info.shape).astype(np.float32)
            return np.ascontiguousarray(arr, dtype=np.float32)
        if info.ggml_type == GGML_TYPE_Q8_0:
            return dequantize_q8_0(raw, info.shape)
        if info.ggml_type == GGML_TYPE_Q4_K:
            return dequantize_q4_k(raw, info.shape)
        raise ValueError(
            f"Tensor {name} has unsupported type {info.type_name} for dequantization "
            "(supported: F32, F16, Q8_0, Q4_K)"
        )

    def read_tensor_q4_k_packed(
        self,
        name: str,
        *,
        device: str | torch.device = "cpu",
        fp: BinaryIO | None = None,
    ) -> torch.Tensor:
        """Read a Q4_K tensor as packed uint8 of shape (*shape[:-1], shape[-1] // 256, 144)."""
        info = self.tensors[name]
        if info.ggml_type != GGML_TYPE_Q4_K:
            raise ValueError(f"Expected Q4_K tensor for {name}, got {info.type_name}")
        if info.shape[-1] % 256 != 0:
            raise ValueError(f"Q4_K tensor {name} last dim {info.shape[-1]} not divisible by 256")
        raw = self.read_tensor_raw(name, fp=fp)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(*info.shape[:-1], info.shape[-1] // 256, 144)
        return torch.from_numpy(np.array(arr, copy=True)).to(device=torch.device(device))

    def read_tensors_torch(
        self,
        names: Iterable[str],
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Read a subset of tensors in a single file handle open."""
        out: dict[str, torch.Tensor] = {}
        dev = torch.device(device)
        with self.path.open("rb") as f:
            for name in names:
                arr = self.read_tensor_f32(name, fp=f)
                out[name] = torch.from_numpy(np.array(arr, copy=True)).to(device=dev, dtype=dtype)
        return out

    def summarize_drama3(self) -> dict[str, Any]:
        """Return verified metadata and tensor counts for a Drama 3 GGUF file."""
        arch = self.get_meta("general.architecture")
        if arch != "drama3":
            raise ValueError(f"Expected general.architecture='drama3', got {arch!r}")
        type_counts: dict[str, int] = {}
        ad_type_counts: dict[str, int] = {}
        ad_params = 0
        for info in self.tensors.values():
            tname = info.type_name
            type_counts[tname] = type_counts.get(tname, 0) + 1
            if info.name.startswith("ad."):
                ad_type_counts[tname] = ad_type_counts.get(tname, 0) + 1
                ad_params += info.numel
        output_ids = self.get_meta("drama3.output.token_ids")
        return {
            "path": str(self.path.resolve()),
            "file_bytes": self.file_size,
            "architecture": arch,
            "layout": self.get_meta("speech.layout"),
            "name": self.get_meta("general.name"),
            "source_repo_url": self.get_meta("general.source.repo_url"),
            "source_url": self.get_meta("general.source.url"),
            "codec_sha256": self.get_meta("drama3.codec.sha256"),
            "tensor_count": self.tensor_count,
            "type_counts": type_counts,
            "ad_tensor_count": sum(ad_type_counts.values()),
            "ad_type_counts": ad_type_counts,
            "ad_params": ad_params,
            "output_head_vocab_size": len(output_ids) if isinstance(output_ids, list) else None,
            "full_text_vocab_size": self.get_meta("drama3.text.vocab_size"),
            "audio_decoder_dim": self.get_meta("drama3.audio_decoder.dim"),
            "audio_decoder_shared_layers": self.get_meta("drama3.audio_decoder.shared_enrichment_layers"),
            "audio_decoder_num_codebooks": self.get_meta("drama3.audio_decoder.num_codebooks"),
            "audio_decoder_vocab_size": self.get_meta("drama3.audio_decoder.vocab_size"),
            "vq_backbone_codebooks": self.get_meta("drama3.audio_decoder.vq_backbone_codebooks"),
            "eos_token_id": self.get_meta("drama3.eos_token_id"),
            "semantic_start_token_id": self.get_meta("drama3.semantic_start_token_id"),
            "semantic_end_token_id": self.get_meta("drama3.semantic_end_token_id"),
            "pad_token_id": self.get_meta("drama3.pad_token_id"),
        }


@dataclass(frozen=True)
class Drama3GGUFSummary:
    path: str
    file_bytes: int
    architecture: str
    layout: Any
    name: Any
    source_repo_url: Any
    source_url: Any
    codec_sha256: str
    tensor_count: int
    type_counts: dict[str, int]
    ad_tensor_count: int
    ad_type_counts: dict[str, int]
    ad_params: int
    output_head_vocab_size: int | None
    full_text_vocab_size: int | None
    num_codebooks: int
    audio_decoder_dim: int
    audio_decoder_shared_layers: int
    audio_decoder_num_codebooks: int
    audio_decoder_vocab_size: int
    vq_backbone_codebooks: int
    eos_token_id: int
    semantic_start_token_id: int
    semantic_end_token_id: int
    pad_token_id: int | None

    @property
    def shared_enrichment_layers(self) -> int:
        return self.audio_decoder_shared_layers

    @property
    def output_vocab_size(self) -> int | None:
        return self.output_head_vocab_size


compute_file_header_fingerprint = compute_gguf_header_fingerprint


def read_drama3_gguf_summary(path: str | Path) -> Drama3GGUFSummary:
    """Read verified Drama 3 GGUF summary dataclass without loading tensor payloads."""
    raw = GGUFReader(path).summarize_drama3()
    return Drama3GGUFSummary(
        path=str(raw["path"]),
        file_bytes=int(raw["file_bytes"]),
        architecture=str(raw["architecture"]),
        layout=raw["layout"],
        name=raw["name"],
        source_repo_url=raw["source_repo_url"],
        source_url=raw["source_url"],
        codec_sha256=str(raw["codec_sha256"]),
        tensor_count=int(raw["tensor_count"]),
        type_counts=dict(raw["type_counts"]),
        ad_tensor_count=int(raw["ad_tensor_count"]),
        ad_type_counts=dict(raw["ad_type_counts"]),
        ad_params=int(raw["ad_params"]),
        output_head_vocab_size=raw["output_head_vocab_size"],
        full_text_vocab_size=raw["full_text_vocab_size"],
        num_codebooks=int(raw["audio_decoder_num_codebooks"]),
        audio_decoder_dim=int(raw["audio_decoder_dim"]),
        audio_decoder_shared_layers=int(raw["audio_decoder_shared_layers"]),
        audio_decoder_num_codebooks=int(raw["audio_decoder_num_codebooks"]),
        audio_decoder_vocab_size=int(raw["audio_decoder_vocab_size"]),
        vq_backbone_codebooks=int(raw["vq_backbone_codebooks"]),
        eos_token_id=int(raw["eos_token_id"]),
        semantic_start_token_id=int(raw["semantic_start_token_id"]),
        semantic_end_token_id=int(raw["semantic_end_token_id"]),
        pad_token_id=int(raw["pad_token_id"]) if raw["pad_token_id"] is not None else None,
    )
