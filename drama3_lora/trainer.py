"""Standalone Drama-3 GGUF LoRA training pipeline (Windows + NVIDIA CUDA).

Trains LoRA adapters on the trailing Qwen3.5-MoE backbone layers (`blk.<split_layer>..39`)
and all 13 Codebook-MTP audio decoder layers (`ad.shared.0..3`, `ad.layer.0..8`) directly
from a quantized Drama-3 GGUF file without modifying the base model.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import yaml
from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from drama3_lora.audio_decoder import ADAPTER_META_FILENAME
from drama3_lora.backbone import (
    GGUFDrama3Model,
    inject_gguf_drama3_lora,
    iter_gguf_drama3_lora_modules,
    load_gguf_drama3_lora_adapter,
    save_gguf_drama3_lora_adapter,
)
from drama3_lora.gguf_reader import (
    GGUF_IDENTITY_POLICY_STRICT_FULL,
    compute_gguf_identity_sha256,
    read_drama3_gguf_summary,
)
from drama3_lora.logging_utils import setup_logging

logger = setup_logging("drama3_lora.trainer")

VALID_TARGET_GROUPS = (
    "backbone_attn",
    "backbone_shared_mlp",
    "tower_attn",
    "tower_mlp",
)


@dataclass
class ModelConfig:
    gguf_model_path: str
    bridge_exe_path: str | None = None
    bridge_device: str = "Vulkan0"
    bridge_experts_on_cpu: bool = False


@dataclass
class DataConfig:
    train_manifest: str
    val_manifest: str | None = None
    cache_dir: str = "./cache/drama3_lora"
    min_duration_s: float = 0.5
    max_duration_s: float = 20.0
    max_seq_len: int = 1024


@dataclass
class LoRAConfig:
    backbone_suffix_layers: int = 8
    target_groups: list[str] = field(
        default_factory=lambda: [
            "backbone_attn",
            "backbone_shared_mlp",
            "tower_attn",
            "tower_mlp",
        ]
    )
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05


@dataclass
class TrainConfig:
    output_dir: str = "./loras/drama3_lora"
    device: str = "cuda:0"
    precision: str = "bf16"
    max_steps: int = 1000
    grad_accum_steps: int = 1
    learning_rate: float = 4.0e-5
    weight_decay: float = 0.01
    warmup_steps: int = 50
    max_grad_norm: float = 1.0
    semantic_loss_weight: float = 1.0
    codebook_loss_weight: float = 1.0
    log_every_steps: int = 10
    save_every_steps: int = 200
    eval_every_steps: int = 200
    seed: int = 42
    resume_from: str | None = None


@dataclass
class TrainerConfig:
    model: ModelConfig
    data: DataConfig
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


@dataclass(frozen=True)
class ManifestRecord:
    record_id: str
    audio: Path
    text: str
    speaker: str
    duration_s: float


@dataclass(frozen=True)
class PreparedExample:
    record_id: str
    text: str
    speaker: str
    cache_path: Path
    num_rows: int
    prompt_rows: int
    audio_frames: int
    codec_sha256: str
    split_layer: int


@dataclass(frozen=True)
class TrainingSummary:
    output_dir: str
    final_adapter_dir: str
    best_adapter_dir: str | None
    gguf_model_path: str
    codec_sha256: str
    split_layer: int
    steps_completed: int
    train_examples: int
    val_examples: int
    trainable_params: int
    frozen_params: int
    lora_modules: int
    initial_loss: float
    final_loss: float
    initial_semantic_loss: float | None
    final_semantic_loss: float | None
    initial_codebook_loss: float | None
    final_codebook_loss: float | None
    first_step_grad_norm: float
    max_adapter_b_abs: float
    reload_verified: bool
    val_loss: float | None
    elapsed_s: float


def _resolve_relative(path_str: str | None, base_dir: Path) -> str | None:
    if path_str is None:
        return None
    p = Path(path_str)
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def validate_config(cfg: TrainerConfig) -> None:
    """Validate a TrainerConfig regardless of whether it came from YAML or CLI flags."""
    if not cfg.model.gguf_model_path:
        raise ValueError("model.gguf_model_path is required")
    if not cfg.data.train_manifest:
        raise ValueError("data.train_manifest is required")
    for g in cfg.lora.target_groups:
        if g not in VALID_TARGET_GROUPS:
            raise ValueError(
                f"Unknown lora.target_groups entry {g!r}; expected one of {VALID_TARGET_GROUPS}"
            )
    if cfg.lora.rank <= 0:
        raise ValueError("lora.rank must be positive")
    if cfg.lora.alpha <= 0.0:
        raise ValueError("lora.alpha must be positive")
    if cfg.lora.backbone_suffix_layers < 0:
        raise ValueError("lora.backbone_suffix_layers must be >= 0")
    if cfg.train.precision not in ("bf16", "fp32"):
        raise ValueError("train.precision must be 'bf16' or 'fp32'")
    if cfg.train.max_steps <= 0:
        raise ValueError("train.max_steps must be positive")
    if cfg.train.grad_accum_steps <= 0:
        raise ValueError("train.grad_accum_steps must be positive")
    if cfg.train.learning_rate <= 0.0:
        raise ValueError("train.learning_rate must be positive")


def check_split_leakage(
    train_records: list[ManifestRecord],
    val_records: list[ManifestRecord],
) -> None:
    """Raise ValueError if train and validation manifests share any audio file."""
    if not val_records:
        return
    train_paths = {str(r.audio.resolve()).lower() for r in train_records}
    overlap = [str(r.audio) for r in val_records if str(r.audio.resolve()).lower() in train_paths]
    if overlap:
        raise ValueError(
            f"Train/validation data leakage detected ({len(overlap)} shared audio files), "
            f"e.g.: {overlap[0]}"
        )


def load_config(path: str | Path, *, resolve_paths: bool = True) -> TrainerConfig:
    """Load a YAML or JSON training configuration file."""
    cfg_path = Path(path).resolve()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file must contain a mapping: {cfg_path}")

    model_d = dict(raw.get("model") or {})
    data_d = dict(raw.get("data") or {})
    lora_d = dict(raw.get("lora") or {})
    train_d = dict(raw.get("train") or {})

    if "gguf_model_path" not in model_d or not model_d["gguf_model_path"]:
        raise ValueError("model.gguf_model_path is required")
    if "train_manifest" not in data_d or not data_d["train_manifest"]:
        raise ValueError("data.train_manifest is required")

    cfg = TrainerConfig(
        model=ModelConfig(**model_d),
        data=DataConfig(**data_d),
        lora=LoRAConfig(**lora_d),
        train=TrainConfig(**train_d),
    )
    validate_config(cfg)

    if resolve_paths:
        base_dir = cfg_path.parent
        cfg.model.gguf_model_path = _resolve_relative(cfg.model.gguf_model_path, base_dir) or ""
        cfg.model.bridge_exe_path = _resolve_relative(cfg.model.bridge_exe_path, base_dir)
        cfg.data.train_manifest = _resolve_relative(cfg.data.train_manifest, base_dir) or ""
        cfg.data.val_manifest = _resolve_relative(cfg.data.val_manifest, base_dir)
        cfg.data.cache_dir = _resolve_relative(cfg.data.cache_dir, base_dir) or "./cache"
        cfg.train.output_dir = _resolve_relative(cfg.train.output_dir, base_dir) or "./loras"
        cfg.train.resume_from = _resolve_relative(cfg.train.resume_from, base_dir)

    return cfg


def resolve_split_layer(cfg: TrainerConfig, total_layers: int = 40) -> int:
    """Resolve the backbone prefix/suffix split layer K in [0, total_layers]."""
    has_backbone = any(
        g in ("backbone_attn", "backbone_shared_mlp") for g in cfg.lora.target_groups
    )
    if not has_backbone or cfg.lora.backbone_suffix_layers <= 0:
        return total_layers
    suffix = max(1, min(total_layers, int(cfg.lora.backbone_suffix_layers)))
    return total_layers - suffix


def check_windows_nvidia_environment(*, require_cuda: bool = True) -> dict[str, Any]:
    """Inspect and validate the Windows + NVIDIA CUDA runtime environment."""
    is_windows = os.name == "nt"
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else None
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if cuda_available
        else 0.0
    )
    report = {
        "os_name": os.name,
        "platform": sys.platform,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": cuda_available,
        "gpu_name": device_name,
        "vram_gb": vram_gb,
        "supported_platform": bool(is_windows and cuda_available),
    }
    if require_cuda:
        if not is_windows:
            raise RuntimeError(
                "This training tool supports Windows x64 + NVIDIA CUDA GPUs only."
            )
        if not cuda_available:
            raise RuntimeError(
                "NVIDIA CUDA GPU not detected by PyTorch. Install CUDA-enabled PyTorch via `uv sync` "
                "on a Windows machine with an NVIDIA GPU."
            )
    return report


def resolve_bridge_exe(explicit: str | None = None) -> Path:
    """Resolve the ``drama3-train-bridge.exe`` executable path."""
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"drama3-train-bridge.exe not found at configured path: {p}")
    candidates: list[Path] = []
    env_override = os.environ.get("DRAMA3_BRIDGE_EXE")
    if env_override:
        candidates.append(Path(env_override))
    which_hit = shutil.which("drama3-train-bridge.exe") or shutil.which("drama3-train-bridge")
    if which_hit:
        candidates.append(Path(which_hit))
    candidates.extend(
        [
            Path("./bin/drama3-train-bridge.exe"),
            Path("./drama3-train-bridge.exe"),
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate drama3-train-bridge.exe. Pass model.bridge_exe_path in your config, "
        "pass --bridge-exe on the CLI, or set DRAMA3_BRIDGE_EXE."
    )


def _discover_cuda_bin_dirs() -> list[str]:
    """Locate Windows CUDA toolkit runtime DLL directories from environment variables."""
    candidates: list[Path] = []
    for var in ("CUDA_PATH", "CUDA_PATH_V13_0", "CUDA_PATH_V12_8", "CUDA_HOME"):
        val = os.environ.get(var)
        if val:
            base = Path(val)
            candidates.append(base / "bin" / "x64")
            candidates.append(base / "bin")
    program_files = os.environ.get("ProgramFiles")
    if program_files:
        toolkit_root = Path(program_files) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        if toolkit_root.is_dir():
            for ver_dir in sorted(toolkit_root.iterdir(), reverse=True):
                candidates.append(ver_dir / "bin" / "x64")
                candidates.append(ver_dir / "bin")
    seen: set[str] = set()
    out: list[str] = []
    for cand in candidates:
        if cand.is_dir():
            s = str(cand)
            key = s.lower()
            if key not in seen:
                seen.add(key)
                out.append(s)
    return out


def _bridge_env(device: str | None = None) -> dict[str, str]:
    """Build subprocess environment variables for ``drama3-train-bridge.exe``."""
    env = os.environ.copy()
    cuda_bins = _discover_cuda_bin_dirs()
    if cuda_bins:
        cur_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(cuda_bins) + (os.pathsep + cur_path if cur_path else "")
    if not device or device.lower() != "cpu":
        # Stability flags for NVIDIA Blackwell GPUs when running the Vulkan backend.
        for flag in ("F16", "COOPMAT", "COOPMAT2"):
            env.setdefault(f"GGML_VK_DISABLE_{flag}", "1")
    return env


def _sha256_file_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def _format_speaker_text(record: ManifestRecord) -> str:
    text = record.text.strip()
    if text.startswith("<|speaker:"):
        return text
    spk = record.speaker.strip() if record.speaker else "0"
    if spk.isdigit():
        return f"<|speaker:{spk}|> {text}"
    return f"<|speaker:0|> {text}"


def load_manifest(
    manifest_path: str | Path,
    *,
    min_duration_s: float = 0.5,
    max_duration_s: float = 30.0,
) -> list[ManifestRecord]:
    """Load and validate a JSONL training or validation manifest."""
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    records: list[ManifestRecord] = []
    seen_ids: set[str] = set()
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{lineno}: expected a JSON object")
        audio_raw = row.get("audio") or row.get("audio_path")
        text_raw = row.get("text")
        if not audio_raw or not isinstance(audio_raw, str):
            raise ValueError(f"{path}:{lineno}: missing 'audio' field")
        if not text_raw or not isinstance(text_raw, str) or not text_raw.strip():
            raise ValueError(f"{path}:{lineno}: missing non-empty 'text' field")

        audio_p = Path(audio_raw)
        if not audio_p.is_absolute():
            audio_p = (path.parent / audio_p).resolve()
        if not audio_p.is_file():
            raise FileNotFoundError(f"{path}:{lineno}: audio file not found: {audio_p}")

        info = sf.info(str(audio_p))
        dur = float(info.duration)
        if dur < min_duration_s or dur > max_duration_s:
            continue

        rec_id = str(row.get("id") or f"utt_{lineno:05d}")
        if rec_id in seen_ids:
            rec_id = f"{rec_id}_{lineno}"
        seen_ids.add(rec_id)
        speaker = str(row.get("speaker", "0"))
        records.append(
            ManifestRecord(
                record_id=rec_id,
                audio=audio_p,
                text=text_raw.strip(),
                speaker=speaker,
                duration_s=dur,
            )
        )

    if not records:
        raise ValueError(
            f"No valid utterances remained in {path} after duration filtering "
            f"[{min_duration_s}s, {max_duration_s}s]."
        )
    return records


def _run_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout_s: int = 3600,
    stream_stderr: bool = False,
) -> subprocess.CompletedProcess[str]:
    if not stream_stderr:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_s,
            check=False,
        )
    else:
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        stderr_lines: list[str] = []
        assert p.stderr is not None and p.stdout is not None

        def _drain_stderr() -> None:
            assert p.stderr is not None
            for line in p.stderr:
                stderr_lines.append(line)
                sys.stderr.write(line)
                sys.stderr.flush()

        # Drain stderr in a background thread while reading stdout to prevent pipe deadlock
        # when prepare-batch outputs large JSON payloads for hundreds of utterances.
        err_thread = threading.Thread(target=_drain_stderr, daemon=True)
        err_thread.start()
        stdout_text = p.stdout.read()
        ret = p.wait(timeout=timeout_s)
        err_thread.join(timeout=10.0)
        proc = subprocess.CompletedProcess(
            args=cmd,
            returncode=ret,
            stdout=stdout_text,
            stderr="".join(stderr_lines),
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Bridge command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def prepare_dataset_cache(
    *,
    gguf_model_path: Path,
    records: list[ManifestRecord],
    cache_dir: Path,
    bridge_exe: Path,
    device: str = "Vulkan0",
    max_seq_len: int = 512,
    split_layer: int = 32,
    experts_on_cpu: bool = False,
) -> list[PreparedExample]:
    """Prepare and cache per-utterance codec frames and detached prefix hidden states.

    Uses ``drama3-train-bridge.exe prepare-batch`` so the 22 GB GGUF model is loaded once
    for all uncached utterances instead of once per utterance.
    """
    summary = read_drama3_gguf_summary(gguf_model_path)
    out_dir = cache_dir / "gguf_examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_tag = hashlib.sha256(
        f"{gguf_model_path.name}:{gguf_model_path.stat().st_size}:{summary.codec_sha256}".encode(
            "utf-8"
        )
    ).hexdigest()[:12]

    cache_entries: list[tuple[ManifestRecord, Path, str]] = []
    pending: list[tuple[ManifestRecord, Path, str]] = []
    for rec in records:
        formatted_text = _format_speaker_text(rec)
        key = hashlib.sha256(
            f"{gguf_tag}:split{split_layer}:{_sha256_file_short(rec.audio)}:{formatted_text}:{max_seq_len}".encode(
                "utf-8"
            )
        ).hexdigest()[:20]
        cache_path = out_dir / f"{rec.record_id}_{key}.safetensors"
        cache_entries.append((rec, cache_path, formatted_text))
        if not cache_path.exists():
            pending.append((rec, cache_path, formatted_text))

    if pending:
        print(
            f"[prepare] Caching {len(pending)}/{len(records)} utterances via "
            f"drama3-train-bridge prepare-batch (device={device}, split_layer={split_layer})...",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix="drama3_prep_") as tmp:
            tmp_dir = Path(tmp)
            spec_items = []
            tmp_paths: dict[str, tuple[Path, Path]] = {}
            for idx, (rec, _cache_path, formatted_text) in enumerate(pending):
                codes_npy = tmp_dir / f"item_{idx:05d}_codes.npy"
                frames_npy = tmp_dir / f"item_{idx:05d}_frames.npy"
                hidden_npy = tmp_dir / f"item_{idx:05d}_hidden.npy"
                tmp_paths[rec.record_id] = (frames_npy, hidden_npy)
                spec_items.append(
                    {
                        "id": rec.record_id,
                        "wav_path": str(rec.audio),
                        "text": formatted_text,
                        "codes_out": str(codes_npy),
                        "frames_out": str(frames_npy),
                        "hidden_out": str(hidden_npy),
                        "max_seq_len": int(max_seq_len),
                        "need_encode": True,
                        "need_hidden": True,
                    }
                )
            spec_path = tmp_dir / "batch_spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "split_layer": int(split_layer),
                        "items": spec_items,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            cmd = [
                str(bridge_exe),
                "prepare-batch",
                str(gguf_model_path),
                str(spec_path),
                device,
            ]
            if experts_on_cpu and device.lower() != "cpu":
                cmd.append("--experts-on-cpu")
            proc = _run_subprocess(
                cmd,
                env=_bridge_env(device),
                timeout_s=3600,
                stream_stderr=True,
            )
            bridge_out = json.loads(proc.stdout.strip().splitlines()[-1])
            by_id = {it["id"]: it for it in bridge_out["items"]}

            for rec, cache_path, formatted_text in pending:
                it = by_id[rec.record_id]
                frames_npy, hidden_npy = tmp_paths[rec.record_id]
                frames = np.load(frames_npy).astype(np.int32)
                h_prefix = np.load(hidden_npy).astype(np.float32)
                n_rows = int(frames.shape[0])
                n_prompt = int(it["prompt_rows"])
                n_audio = int(it["audio_frames"])
                if h_prefix.shape[0] != n_rows:
                    raise RuntimeError(
                        f"Hidden/frame length mismatch for {rec.record_id}: "
                        f"h_prefix={h_prefix.shape}, frames={frames.shape}"
                    )
                safetensors_save_file(
                    {
                        "frames": torch.from_numpy(frames),
                        "h_prefix": torch.from_numpy(h_prefix.astype(np.float32)),
                    },
                    str(cache_path),
                    metadata={
                        "record_id": rec.record_id,
                        "text": formatted_text,
                        "speaker": rec.speaker,
                        "prompt_rows": str(n_prompt),
                        "audio_frames": str(n_audio),
                        "codec_sha256": summary.codec_sha256,
                        "split_layer": str(split_layer),
                    },
                )

    prepared: list[PreparedExample] = []
    truncated_eos_count = 0
    for rec, cache_path, formatted_text in cache_entries:
        with safe_open(str(cache_path), framework="pt") as sf_handle:
            sf_meta = sf_handle.metadata() or {}
            frames_t = sf_handle.get_tensor("frames")
        num_rows = int(frames_t.shape[0])
        is_sem = (frames_t[:, 0] >= summary.semantic_start_token_id) & (
            frames_t[:, 0] <= summary.semantic_end_token_id
        )
        n_audio = int(is_sem.sum().item())
        if "prompt_rows" in sf_meta:
            n_prompt = int(sf_meta["prompt_rows"])
        else:
            sem_idxs = torch.nonzero(is_sem, as_tuple=False)
            n_prompt = int(sem_idxs[0].item()) if sem_idxs.numel() > 0 else max(0, num_rows - n_audio - 1)
        if num_rows > 0 and int(frames_t[-1, 0].item()) != int(summary.eos_token_id):
            truncated_eos_count += 1
        prepared.append(
            PreparedExample(
                record_id=rec.record_id,
                text=formatted_text,
                speaker=rec.speaker,
                cache_path=cache_path,
                num_rows=num_rows,
                prompt_rows=max(0, n_prompt),
                audio_frames=n_audio,
                codec_sha256=summary.codec_sha256,
                split_layer=split_layer,
            )
        )
    if truncated_eos_count > 0:
        print(
            f"[warn] {truncated_eos_count}/{len(prepared)} cached utterances were truncated at "
            f"max_seq_len={max_seq_len} (trailing EOS removed). Consider increasing data.max_seq_len "
            "or lowering data.max_duration_s.",
            file=sys.stderr,
            flush=True,
        )
    return prepared


def _load_example_tensors(
    ex: PreparedExample,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = safetensors_load_file(str(ex.cache_path))
    frames = tensors["frames"].to(device=device, dtype=torch.long)
    h_key = "h_prefix" if "h_prefix" in tensors else "hidden"
    h_in = tensors[h_key][:-1].to(device=device, dtype=dtype)
    return h_in, frames


def _lr_multiplier(step: int, warmup_steps: int, max_steps: int) -> float:
    if max_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_lora(cfg: TrainerConfig, *, skip_platform_guard: bool = False) -> TrainingSummary:
    """Run end-to-end Drama-3 GGUF LoRA training and save verified adapter artifacts."""
    t_start = time.perf_counter()
    validate_config(cfg)
    if not skip_platform_guard:
        check_windows_nvidia_environment(require_cuda=True)

    gguf_path = Path(cfg.model.gguf_model_path).resolve()
    if not gguf_path.is_file():
        raise FileNotFoundError(f"Base GGUF model not found: {gguf_path}")
    bridge_exe = resolve_bridge_exe(cfg.model.bridge_exe_path)

    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.train.seed)

    train_records = load_manifest(
        cfg.data.train_manifest,
        min_duration_s=cfg.data.min_duration_s,
        max_duration_s=cfg.data.max_duration_s,
    )
    val_records: list[ManifestRecord] = []
    if cfg.data.val_manifest:
        val_records = load_manifest(
            cfg.data.val_manifest,
            min_duration_s=cfg.data.min_duration_s,
            max_duration_s=cfg.data.max_duration_s,
        )
        check_split_leakage(train_records, val_records)

    split_layer = resolve_split_layer(cfg)
    cache_dir = Path(cfg.data.cache_dir)
    train_examples = prepare_dataset_cache(
        gguf_model_path=gguf_path,
        records=train_records,
        cache_dir=cache_dir,
        bridge_exe=bridge_exe,
        device=cfg.model.bridge_device,
        max_seq_len=cfg.data.max_seq_len,
        split_layer=split_layer,
        experts_on_cpu=cfg.model.bridge_experts_on_cpu,
    )
    val_examples: list[PreparedExample] = []
    if val_records:
        val_examples = prepare_dataset_cache(
            gguf_model_path=gguf_path,
            records=val_records,
            cache_dir=cache_dir,
            bridge_exe=bridge_exe,
            device=cfg.model.bridge_device,
            max_seq_len=cfg.data.max_seq_len,
            split_layer=split_layer,
            experts_on_cpu=cfg.model.bridge_experts_on_cpu,
        )

    torch_device = torch.device(cfg.train.device)
    model_dtype = torch.bfloat16 if cfg.train.precision == "bf16" else torch.float32

    print(
        f"[train] Loading GGUFDrama3Model (split_layer={split_layer}, "
        f"device={torch_device}, dtype={model_dtype})...",
        flush=True,
    )
    model = GGUFDrama3Model.from_gguf(
        gguf_path,
        split_layer=split_layer,
        device=torch_device,
        dtype=model_dtype,
    )
    model.set_gradient_checkpointing(True)

    effective_target_groups = list(cfg.lora.target_groups)
    if not model.has_backbone:
        effective_target_groups = [
            g for g in effective_target_groups if g in ("tower_attn", "tower_mlp")
        ] or ["tower_attn", "tower_mlp"]

    if cfg.train.resume_from:
        resume_dir = Path(cfg.train.resume_from).resolve()
        print(f"[train] Resuming LoRA adapter from {resume_dir}...", flush=True)
        load_gguf_drama3_lora_adapter(
            model,
            resume_dir,
            base_gguf_path=gguf_path,
            strict=True,
        )
        # Re-enable training gradients on restored LoRA weights
        for name, param in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.requires_grad = True
        injected_targets = [name for name, _ in iter_gguf_drama3_lora_modules(model)]
    else:
        injected_targets = inject_gguf_drama3_lora(
            model,
            target_groups=effective_target_groups,
            rank=cfg.lora.rank,
            alpha=cfg.lora.alpha,
            dropout=cfg.lora.dropout,
        )

    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    trainable_params = sum(p.numel() for p in trainable_params_list)
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    if trainable_params == 0:
        raise RuntimeError("No trainable LoRA parameters were injected.")

    print(
        f"[train] LoRA modules={len(injected_targets)}, trainable_params={trainable_params:,}, "
        f"frozen_params={frozen_params:,}",
        flush=True,
    )

    output_dir = Path(cfg.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    optimizer = torch.optim.AdamW(
        trainable_params_list,
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
    )

    def evaluate_val() -> float | None:
        if not val_examples:
            return None
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for vex in val_examples:
                h_in, frames = _load_example_tensors(vex, device=torch_device, dtype=model_dtype)
                out = model.compute_loss(
                    h_in,
                    frames,
                    prompt_rows=vex.prompt_rows,
                    semantic_loss_weight=cfg.train.semantic_loss_weight,
                    codebook_loss_weight=cfg.train.codebook_loss_weight,
                )
                losses.append(float(out.total_loss.detach().cpu().item()))
        model.train()
        return float(np.mean(losses)) if losses else None

    rng = random.Random(cfg.train.seed)
    order = list(range(len(train_examples)))
    rng.shuffle(order)
    cursor = 0

    def next_example() -> PreparedExample:
        nonlocal cursor
        if cursor >= len(order):
            rng.shuffle(order)
            cursor = 0
        ex = train_examples[order[cursor]]
        cursor += 1
        return ex

    model.train()
    initial_loss = 0.0
    final_loss = 0.0
    initial_sem_loss: float | None = None
    final_sem_loss: float | None = None
    initial_cb_loss: float | None = None
    final_cb_loss: float | None = None
    first_step_grad_norm = 0.0
    best_val_loss: float | None = None
    best_adapter_dir: Path | None = None
    last_val_step = -1
    last_val_loss: float | None = None

    for step in range(1, cfg.train.max_steps + 1):
        lr_scale = _lr_multiplier(step - 1, cfg.train.warmup_steps, cfg.train.max_steps)
        cur_lr = cfg.train.learning_rate * lr_scale
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_sem = 0.0
        step_cb = 0.0
        has_sem = False

        for _ in range(cfg.train.grad_accum_steps):
            ex = next_example()
            h_in, frames = _load_example_tensors(ex, device=torch_device, dtype=model_dtype)
            out = model.compute_loss(
                h_in,
                frames,
                prompt_rows=ex.prompt_rows,
                semantic_loss_weight=cfg.train.semantic_loss_weight,
                codebook_loss_weight=cfg.train.codebook_loss_weight,
            )
            scaled_loss = out.total_loss / float(cfg.train.grad_accum_steps)
            scaled_loss.backward()
            step_loss += float(out.total_loss.detach().cpu().item()) / float(cfg.train.grad_accum_steps)
            if model.has_backbone and cfg.train.semantic_loss_weight > 0.0:
                has_sem = True
                step_sem += float(out.semantic_loss.detach().cpu().item()) / float(
                    cfg.train.grad_accum_steps
                )
            step_cb += float(out.codebook_loss.detach().cpu().item()) / float(
                cfg.train.grad_accum_steps
            )

        grad_norm_t = torch.nn.utils.clip_grad_norm_(
            trainable_params_list, cfg.train.max_grad_norm
        )
        grad_norm = float(grad_norm_t.detach().cpu().item())
        if not math.isfinite(step_loss) or not math.isfinite(grad_norm):
            msg = f"Non-finite training state at step {step}: loss={step_loss}, grad_norm={grad_norm}"
            logger.error(msg)
            raise RuntimeError(msg)
        optimizer.step()

        if step == 1:
            initial_loss = step_loss
            first_step_grad_norm = grad_norm
            initial_sem_loss = step_sem if has_sem else None
            initial_cb_loss = step_cb
        final_loss = step_loss
        final_sem_loss = step_sem if has_sem else None
        final_cb_loss = step_cb

        if step == 1 or step % cfg.train.log_every_steps == 0 or step == cfg.train.max_steps:
            rec_log: dict[str, Any] = {
                "step": step,
                "loss": round(step_loss, 6),
                "semantic_loss": round(step_sem, 6) if has_sem else None,
                "codebook_loss": round(step_cb, 6),
                "grad_norm": round(grad_norm, 6),
                "lr": cur_lr,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec_log) + "\n")
            sem_str = f" sem={step_sem:.4f}" if has_sem else ""
            print(
                f"[step {step:4d}/{cfg.train.max_steps}] loss={step_loss:.4f}{sem_str} "
                f"cb={step_cb:.4f} grad={grad_norm:.3f} lr={cur_lr:.2e}",
                flush=True,
            )

        if (
            val_examples
            and cfg.train.eval_every_steps > 0
            and (step % cfg.train.eval_every_steps == 0 or step == cfg.train.max_steps)
        ):
            v_loss = evaluate_val()
            if v_loss is not None:
                last_val_step = step
                last_val_loss = v_loss
                print(f"[val   {step:4d}/{cfg.train.max_steps}] val_loss={v_loss:.4f}", flush=True)
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"step": step, "val_loss": round(v_loss, 6)}) + "\n")
                if best_val_loss is None or v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_adapter_dir = output_dir / "best_adapter"
                    save_gguf_drama3_lora_adapter(
                        model,
                        best_adapter_dir,
                        base_gguf_path=gguf_path,
                        dropout=cfg.lora.dropout,
                        target_groups=effective_target_groups,
                        extra_metadata={"step": step, "val_loss": v_loss},
                    )

        if (
            cfg.train.save_every_steps > 0
            and step % cfg.train.save_every_steps == 0
            and step < cfg.train.max_steps
        ):
            ckpt_dir = output_dir / f"checkpoint-{step}"
            save_gguf_drama3_lora_adapter(
                model,
                ckpt_dir,
                base_gguf_path=gguf_path,
                dropout=cfg.lora.dropout,
                target_groups=effective_target_groups,
                extra_metadata={"step": step, "train_loss": step_loss},
            )

    if val_examples:
        final_val_loss = (
            last_val_loss if last_val_step == cfg.train.max_steps else evaluate_val()
        )
    else:
        final_val_loss = None
    max_b_abs = max(
        float(mod.lora_B.detach().abs().max().cpu().item())
        for _, mod in iter_gguf_drama3_lora_modules(model)
    )
    if max_b_abs == 0.0:
        raise RuntimeError("LoRA B matrices remained all-zero after training.")

    final_adapter_dir = output_dir / "final_adapter"
    save_gguf_drama3_lora_adapter(
        model,
        final_adapter_dir,
        base_gguf_path=gguf_path,
        dropout=cfg.lora.dropout,
        target_groups=effective_target_groups,
        extra_metadata={
            "step": cfg.train.max_steps,
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "val_loss": final_val_loss,
            "base_gguf_sha256_policy": GGUF_IDENTITY_POLICY_STRICT_FULL,
        },
    )

    # Strict reload verification: confirm saved adapter reloads cleanly and matches both
    # backbone main_logits (when present) and audio-decoder residual logits.
    model.eval()
    probe_ex = train_examples[0]
    probe_h, probe_frames = _load_example_tensors(
        probe_ex, device=torch_device, dtype=model_dtype
    )
    with torch.no_grad():
        ref_out = model(probe_h, probe_frames)
        ref_ad_logits = ref_out.residual_logits[0].float().cpu()
        ref_main_logits = ref_out.main_logits.float().cpu() if ref_out.main_logits is not None else None

    reload_model = GGUFDrama3Model.from_gguf(
        gguf_path,
        split_layer=split_layer,
        device=torch_device,
        dtype=model_dtype,
    )
    load_gguf_drama3_lora_adapter(
        reload_model,
        final_adapter_dir,
        base_gguf_path=gguf_path,
        strict=True,
    )
    reload_model.eval()
    with torch.no_grad():
        reloaded_out = reload_model(probe_h, probe_frames)
        reloaded_ad_logits = reloaded_out.residual_logits[0].float().cpu()
        reloaded_main_logits = (
            reloaded_out.main_logits.float().cpu() if reloaded_out.main_logits is not None else None
        )
    tol = 1e-3 if model_dtype == torch.float32 else 0.25
    max_ad_diff = float((ref_ad_logits - reloaded_ad_logits).abs().max().item())
    ad_cos = float(
        torch.nn.functional.cosine_similarity(
            ref_ad_logits.reshape(-1), reloaded_ad_logits.reshape(-1), dim=0
        ).item()
    )
    main_cos = (
        float(
            torch.nn.functional.cosine_similarity(
                ref_main_logits.reshape(-1), reloaded_main_logits.reshape(-1), dim=0
            ).item()
        )
        if ref_main_logits is not None and reloaded_main_logits is not None
        else 1.0
    )
    reload_verified = (
        (max_ad_diff <= tol or ad_cos >= 0.9999)
        and main_cos >= 0.9999
        and (final_adapter_dir / ADAPTER_META_FILENAME).is_file()
    )
    del reload_model

    summary_obj = TrainingSummary(
        output_dir=str(output_dir.resolve()),
        final_adapter_dir=str(final_adapter_dir.resolve()),
        best_adapter_dir=str(best_adapter_dir.resolve()) if best_adapter_dir else None,
        gguf_model_path=str(gguf_path),
        codec_sha256=train_examples[0].codec_sha256,
        split_layer=split_layer,
        steps_completed=cfg.train.max_steps,
        train_examples=len(train_examples),
        val_examples=len(val_examples),
        trainable_params=trainable_params,
        frozen_params=frozen_params,
        lora_modules=len(injected_targets),
        initial_loss=round(initial_loss, 6),
        final_loss=round(final_loss, 6),
        initial_semantic_loss=round(initial_sem_loss, 6) if initial_sem_loss is not None else None,
        final_semantic_loss=round(final_sem_loss, 6) if final_sem_loss is not None else None,
        initial_codebook_loss=round(initial_cb_loss, 6) if initial_cb_loss is not None else None,
        final_codebook_loss=round(final_cb_loss, 6) if final_cb_loss is not None else None,
        first_step_grad_norm=round(first_step_grad_norm, 6),
        max_adapter_b_abs=round(max_b_abs, 6),
        reload_verified=reload_verified,
        val_loss=round(final_val_loss, 6) if final_val_loss is not None else None,
        elapsed_s=round(time.perf_counter() - t_start, 2),
    )
    (output_dir / "run_summary.json").write_text(
        json.dumps(asdict(summary_obj), indent=2),
        encoding="utf-8",
    )
    print(
        f"[done] Training completed in {summary_obj.elapsed_s:.1f}s "
        f"(loss {summary_obj.initial_loss:.4f} -> {summary_obj.final_loss:.4f}, "
        f"reload_verified={summary_obj.reload_verified})",
        flush=True,
    )
    return summary_obj


def inspect_gguf_info(gguf_model_path: str | Path) -> dict[str, Any]:
    """Return architecture metadata and strict SHA-256 identity for a Drama-3 GGUF file."""
    path = Path(gguf_model_path).resolve()
    summary = read_drama3_gguf_summary(path)
    identity_sha256 = compute_gguf_identity_sha256(path)
    return {
        "gguf_model_path": str(path),
        "file_size_gb": round(path.stat().st_size / (1024**3), 3),
        "identity_sha256": identity_sha256,
        "summary": asdict(summary),
    }
