#!/usr/bin/env python3
"""Simple standalone inference script for Drama-3 GGUF + LoRA (Windows + NVIDIA GPU).

Applies a trained `drama3-gguf-lora-v2` adapter via `SPEECH_DRAMA3_LORA` on top of
the base `.gguf` model using `speech.exe` (or runs base-model inference when `--adapter`
is omitted).

Examples:
    # Synthesize with a trained LoRA adapter (recommended: --voice none)
    uv run python infer_lora.py `
        --gguf ./models/drama3.gguf `
        --adapter ./loras/my_lora/final_adapter `
        --speech-exe ./bin/speech.exe `
        --text "Hello, this is a test of the trained LoRA voice." `
        --output ./out_lora.wav

    # Synthesize without LoRA (base model baseline)
    uv run python infer_lora.py `
        --gguf ./models/drama3.gguf `
        --speech-exe ./bin/speech.exe `
        --text "Hello, this is a test of the base model." `
        --output ./out_base.wav
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf

from drama3_lora.audio_decoder import ADAPTER_META_FILENAME, GGUF_ADAPTER_WEIGHTS_FILENAME
from drama3_lora.logging_utils import setup_logging
from drama3_lora.trainer import _discover_cuda_bin_dirs

logger = setup_logging("infer_lora")


def resolve_speech_exe(explicit: str | None = None) -> Path:
    """Resolve the ``speech.exe`` executable path."""
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"speech.exe not found at specified --speech-exe path: {p}")
    candidates: list[Path] = []
    env_override = os.environ.get("DRAMA3_SPEECH_EXE")
    if env_override:
        candidates.append(Path(env_override))
    which_hit = shutil.which("speech.exe") or shutil.which("speech")
    if which_hit:
        candidates.append(Path(which_hit))
    candidates.extend(
        [
            Path("./bin/speech.exe"),
            Path("./speech.exe"),
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate speech.exe. Pass --speech-exe, place speech.exe in ./bin/, "
        "or set DRAMA3_SPEECH_EXE."
    )


def _speech_env(device: str, adapter_dir: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    cuda_bins = _discover_cuda_bin_dirs()
    if cuda_bins:
        cur_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(cuda_bins) + (os.pathsep + cur_path if cur_path else "")
    if device.lower() != "cpu":
        # Stability flags for NVIDIA Blackwell GPUs when running the Vulkan backend.
        for flag in ("F16", "COOPMAT", "COOPMAT2"):
            env.setdefault(f"GGML_VK_DISABLE_{flag}", "1")
    if adapter_dir is not None:
        env["SPEECH_DRAMA3_LORA"] = str(adapter_dir)
    else:
        env.pop("SPEECH_DRAMA3_LORA", None)
    return env


def run_inference(
    *,
    gguf_path: Path,
    speech_exe: Path,
    text: str,
    output_path: Path,
    adapter_dir: Path | None = None,
    device: str = "Vulkan0",
    voice: str = "none",
    seed: int = 42,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    max_seconds: float | None = None,
    experts_on_cpu: bool = False,
) -> dict[str, object]:
    """Synthesize a WAV file from text using ``speech.exe tts`` with optional LoRA."""
    if not gguf_path.is_file():
        raise FileNotFoundError(f"Base GGUF model not found: {gguf_path}")
    if not text.strip():
        raise ValueError("Input --text must be non-empty.")

    resolved_adapter: Path | None = None
    if adapter_dir is not None:
        resolved_adapter = adapter_dir.resolve()
        if not (resolved_adapter / ADAPTER_META_FILENAME).is_file():
            raise FileNotFoundError(
                f"Adapter metadata not found: {resolved_adapter / ADAPTER_META_FILENAME}"
            )
        if not (resolved_adapter / GGUF_ADAPTER_WEIGHTS_FILENAME).is_file():
            raise FileNotFoundError(
                f"Adapter weights not found: {resolved_adapter / GGUF_ADAPTER_WEIGHTS_FILENAME}"
            )

    if str(output_path) == "-":
        raise ValueError("Stdout '-' is not supported for --output; pass a .wav file path.")
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(speech_exe),
        "tts",
        str(gguf_path.resolve()),
        "--device",
        device,
        "--voice",
        voice,
        "--seed",
        str(seed),
        "-o",
        str(output_path),
    ]
    if temperature is not None:
        cmd.extend(["--temperature", str(temperature)])
    if top_k is not None:
        cmd.extend(["--top-k", str(top_k)])
    if top_p is not None:
        cmd.extend(["--top-p", str(top_p)])
    if max_seconds is not None:
        cmd.extend(["--max-seconds", str(max_seconds)])
    if experts_on_cpu and device.lower() != "cpu":
        cmd.append("--experts-on-cpu")
    cmd.extend(["--", text.strip()])

    if max_seconds is not None and (max_seconds <= 0 or max_seconds > 95.0):
        logger.warning(
            "Requested max_seconds=%.2f is outside Drama-3's typical range (0 < s <= 95).",
            max_seconds,
        )
    if adapter_dir is not None and voice.strip().lower() != "none":
        logger.warning(
            "Voice preset '%s' is set alongside a LoRA adapter; use '--voice none' to avoid overriding LoRA timbre.",
            voice,
        )

    logger.info(
        "Starting inference: device=%s seed=%d adapter=%s output=%s",
        device,
        seed,
        str(resolved_adapter) if resolved_adapter else "none",
        output_path,
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=_speech_env(device, resolved_adapter),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed_s = time.perf_counter() - t0
    if proc.returncode != 0:
        msg = (
            f"speech.exe failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
        logger.error(msg)
        raise RuntimeError(msg)
    if not output_path.is_file():
        msg = f"Expected output WAV was not created: {output_path}"
        logger.error(msg)
        raise RuntimeError(msg)

    info = sf.info(str(output_path))
    if int(info.frames) <= 0 or float(info.duration) <= 0.0:
        msg = f"speech.exe produced an empty WAV file (0 frames): {output_path}"
        logger.error(msg)
        raise RuntimeError(msg)
    logger.info(
        "Inference completed: %.2fs audio (%d Hz) in %.2fs",
        float(info.duration),
        int(info.samplerate),
        elapsed_s,
    )
    return {
        "output_wav": str(output_path),
        "duration_s": round(float(info.duration), 3),
        "sample_rate": int(info.samplerate),
        "elapsed_s": round(elapsed_s, 3),
        "device": device,
        "seed": seed,
        "adapter_dir": str(resolved_adapter) if resolved_adapter else None,
        "stderr_tail": proc.stderr.strip().splitlines()[-3:],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="infer_lora.py",
        description="Simple Drama-3 GGUF + LoRA inference script via speech.exe.",
    )
    parser.add_argument("--gguf", required=True, help="Path to base (or merged) Drama-3 GGUF.")
    parser.add_argument(
        "--adapter",
        default=None,
        help="Optional trained LoRA adapter directory (omit for base-model inference).",
    )
    parser.add_argument(
        "--speech-exe",
        default=None,
        help="Path to speech.exe (or set DRAMA3_SPEECH_EXE).",
    )
    parser.add_argument("--text", required=True, help="Text prompt to synthesize.")
    parser.add_argument("--output", "-o", required=True, help="Destination .wav file path.")
    parser.add_argument(
        "--device",
        default="Vulkan0",
        help="Inference device (default: Vulkan0; also supports CUDA0, CPU, auto).",
    )
    parser.add_argument("--voice", default="none", help="Voice preset or 'none' (default: none).")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42).")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling parameter.")
    parser.add_argument("--top-p", type=float, default=None, help="Top-p sampling parameter.")
    parser.add_argument("--max-seconds", type=float, default=None, help="Max output duration (s).")
    parser.add_argument(
        "--experts-on-cpu",
        action="store_true",
        help="Offload MoE experts to CPU if VRAM is limited.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        speech_exe = resolve_speech_exe(args.speech_exe)
        report = run_inference(
            gguf_path=Path(args.gguf),
            speech_exe=speech_exe,
            text=args.text,
            output_path=Path(args.output),
            adapter_dir=Path(args.adapter) if args.adapter else None,
            device=args.device,
            voice=args.voice,
            seed=args.seed,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_seconds=args.max_seconds,
            experts_on_cpu=bool(args.experts_on_cpu),
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except Exception:
        logger.exception("Inference failed with unhandled error.")
        raise


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
