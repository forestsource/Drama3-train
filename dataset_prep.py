#!/usr/bin/env python3
"""TTS dataset preprocessing CLI for Drama-3 LoRA (Windows + NVIDIA GPU).

Provides a complete TTS dataset preparation pipeline:
  - Silence-based audio splitting (with automatic splitting of overly long spans)
  - Leading/trailing silence trimming
  - Mono conversion, DC/rumble removal, resampling (default 44.1 kHz), and RMS/peak normalization
  - Automatic speech transcription using `faster-whisper` (with Silero VAD filtering)
  - JSONL manifest generation ready for `train_lora.py`

Examples:
    # Full pipeline: split long WAVs on silence, normalize to 44.1 kHz mono, and transcribe with faster-whisper
    uv run python dataset_prep.py pipeline \\
        --input ./raw_audio \\
        --output-dir ./data/my_speaker \\
        --language ja \\
        --whisper-model large-v3-turbo

    # Transcribe an existing folder of WAV clips only
    uv run python dataset_prep.py transcribe \\
        --input ./data/my_speaker/wavs \\
        --output-manifest ./data/my_speaker/manifest.jsonl \\
        --language ja \\
        --whisper-model large-v3-turbo
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from drama3_lora.logging_utils import setup_logging
from drama3_lora.trainer import _discover_cuda_bin_dirs

logger = setup_logging("dataset_prep")

SUPPORTED_AUDIO_EXTS = {".wav", ".flac", ".ogg", ".aiff", ".aif", ".mp3", ".opus", ".m4a", ".mp4", ".webm"}


def _ensure_cuda_dll_paths() -> None:
    """Ensure Windows CUDA runtime directories are visible to CTranslate2 / faster-whisper."""
    cuda_bins = _discover_cuda_bin_dirs()
    if not cuda_bins:
        return
    cur = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(cuda_bins) + (os.pathsep + cur if cur else "")
    if hasattr(os, "add_dll_directory"):
        for d in cuda_bins:
            try:
                os.add_dll_directory(d)
            except OSError:
                pass


def load_audio_mono(path: Path) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 mono in [-1, 1] (with ffmpeg fallback for m4a/mp4/webm)."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if data.shape[1] > 1:
            mono = data.mean(axis=1, dtype=np.float32)
        else:
            mono = data[:, 0].astype(np.float32, copy=False)
        return mono, int(sr)
    except Exception as sf_err:
        import shutil
        import subprocess
        import tempfile

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            msg = (
                f"Failed to decode '{path.name}' with soundfile ({sf_err}) and ffmpeg was not found on PATH."
            )
            logger.error(msg)
            raise RuntimeError(msg) from sf_err
        logger.warning("soundfile could not decode '%s'; falling back to ffmpeg.", path.name)
        with tempfile.TemporaryDirectory() as td:
            tmp_wav = Path(td) / "decoded.wav"
            proc = subprocess.run(
                [ffmpeg, "-y", "-i", str(path), "-ac", "1", "-c:a", "pcm_f32le", str(tmp_wav)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not tmp_wav.is_file():
                raise RuntimeError(
                    f"ffmpeg failed to decode '{path.name}': {proc.stderr[-400:]}"
                ) from sf_err
            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
            return np.asarray(data, dtype=np.float32), int(sr)


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1-D float32 audio cleanly using FFT bandlimited resampling (or scipy if available)."""
    if src_sr == dst_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly  # type: ignore

        g = math.gcd(src_sr, dst_sr)
        out = resample_poly(audio, dst_sr // g, src_sr // g)
        return np.asarray(out, dtype=np.float32)
    except Exception:
        pass

    # Pure-NumPy bandlimited FFT resampling
    n_in = audio.shape[0]
    n_out = max(1, int(round(n_in * (dst_sr / float(src_sr)))))
    spec = np.fft.rfft(audio.astype(np.float64))
    n_spec_out = n_out // 2 + 1
    out_spec = np.zeros(n_spec_out, dtype=np.complex128)
    copy_bins = min(spec.shape[0], n_spec_out)
    out_spec[:copy_bins] = spec[:copy_bins]
    out = np.fft.irfft(out_spec, n=n_out) * (n_out / float(n_in))
    return out.astype(np.float32)


def remove_dc_and_rumble(audio: np.ndarray, sr: int, highpass_hz: float = 60.0) -> np.ndarray:
    """Remove DC offset and gently attenuate sub-60Hz rumble with a zero-phase FFT rolloff."""
    if audio.size < 16:
        return audio
    x = audio - float(np.mean(audio))
    if highpass_hz <= 0.0:
        return x.astype(np.float32)
    spec = np.fft.rfft(x.astype(np.float64))
    freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / float(sr))
    f_low = highpass_hz * 0.65
    f_high = highpass_hz * 1.15
    gain = np.ones_like(freqs)
    gain[freqs <= f_low] = 0.0
    trans = (freqs > f_low) & (freqs < f_high)
    if np.any(trans):
        t = (freqs[trans] - f_low) / max(1e-6, f_high - f_low)
        gain[trans] = 0.5 * (1.0 - np.cos(np.pi * t))
    spec *= gain
    return np.fft.irfft(spec, n=x.shape[0]).astype(np.float32)


def normalize_audio(
    audio: np.ndarray,
    *,
    target_rms_dbfs: float = -20.0,
    peak_ceiling_dbfs: float = -1.0,
) -> np.ndarray:
    """Normalize clip to target RMS loudness while strictly respecting peak ceiling."""
    if audio.size == 0:
        return audio
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    if rms < 1e-8:
        return audio.astype(np.float32)

    target_rms = 10.0 ** (target_rms_dbfs / 20.0)
    peak_limit = 10.0 ** (peak_ceiling_dbfs / 20.0)
    gain = target_rms / rms
    peak = float(np.max(np.abs(audio)))
    if peak * gain > peak_limit:
        gain = peak_limit / max(peak, 1e-9)
    return np.clip(audio * gain, -peak_limit, peak_limit).astype(np.float32)


def _frame_rms_db(audio: np.ndarray, sr: int, frame_ms: float = 25.0, hop_ms: float = 10.0) -> tuple[np.ndarray, int]:
    """Compute short-time RMS in dBFS."""
    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))
    if audio.size < frame_len:
        rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64))))) if audio.size else 0.0
        db = 20.0 * math.log10(max(rms, 1e-9))
        return np.array([db], dtype=np.float32), hop_len

    n_frames = 1 + (audio.size - frame_len) // hop_len
    # Cumulative sum of squares for O(N) RMS
    sq = np.concatenate(([0.0], np.cumsum(np.square(audio.astype(np.float64)))))
    starts = np.arange(n_frames) * hop_len
    ends = starts + frame_len
    mean_sq = (sq[ends] - sq[starts]) / float(frame_len)
    rms = np.sqrt(np.maximum(mean_sq, 1e-18))
    db = (20.0 * np.log10(rms)).astype(np.float32)
    return db, hop_len


def trim_silence(
    audio: np.ndarray,
    sr: int,
    *,
    silence_db: float = -40.0,
    pad_ms: float = 100.0,
) -> np.ndarray:
    """Trim leading and trailing silence below `silence_db`, keeping `pad_ms` padding."""
    if audio.size == 0:
        return audio
    db, hop_len = _frame_rms_db(audio, sr)
    active = np.flatnonzero(db > silence_db)
    if active.size == 0:
        return np.zeros(0, dtype=np.float32)
    pad_samples = int(round(sr * pad_ms / 1000.0))
    start = max(0, int(active[0]) * hop_len - pad_samples)
    end = min(audio.size, (int(active[-1]) + 1) * hop_len + pad_samples)
    return audio[start:end].astype(np.float32, copy=False)


def _split_long_span(
    audio: np.ndarray,
    sr: int,
    start: int,
    end: int,
    max_samples: int,
    min_samples: int,
    pad_samples: int,
) -> list[tuple[int, int]]:
    """Recursively split a speech span longer than `max_samples` at its quietest internal valley."""
    if end - start <= max_samples:
        return [(start, end)]
    seg = audio[start:end]
    db, hop_len = _frame_rms_db(seg, sr, frame_ms=30.0, hop_ms=10.0)
    if db.size < 6:
        mid = start + (end - start) // 2
        return [(start, mid), (mid, end)]

    # Search interior 25%..75% window for the quietest frame
    lo = max(1, int(db.size * 0.25))
    hi = min(db.size - 1, int(db.size * 0.75))
    if hi <= lo:
        split_frame = db.size // 2
    else:
        split_frame = lo + int(np.argmin(db[lo:hi]))
    split_sample = start + split_frame * hop_len
    left_end = min(end, split_sample + pad_samples // 2)
    right_start = max(start, split_sample - pad_samples // 2)

    if left_end - start < min_samples or end - right_start < min_samples:
        mid = start + (end - start) // 2
        return [(start, mid), (mid, end)]

    return _split_long_span(
        audio, sr, start, left_end, max_samples, min_samples, pad_samples
    ) + _split_long_span(
        audio, sr, right_start, end, max_samples, min_samples, pad_samples
    )


def split_audio_on_silence(
    audio: np.ndarray,
    sr: int,
    *,
    silence_db: float = -40.0,
    min_silence_ms: float = 400.0,
    keep_silence_ms: float = 120.0,
    min_duration_s: float = 1.0,
    max_duration_s: float = 15.0,
) -> list[tuple[int, int]]:
    """Return `(start_sample, end_sample)` spans segmented on silent pauses."""
    if audio.size == 0:
        return []
    db, hop_len = _frame_rms_db(audio, sr, frame_ms=25.0, hop_ms=10.0)
    silent = db <= silence_db
    min_sil_frames = max(1, int(round(min_silence_ms / 10.0)))
    pad_samples = int(round(sr * keep_silence_ms / 1000.0))
    min_samples = int(round(sr * min_duration_s))
    max_samples = max(min_samples + 1, int(round(sr * max_duration_s)))

    # Identify contiguous silent runs >= min_sil_frames
    cut_regions: list[tuple[int, int]] = []
    n = silent.size
    i = 0
    while i < n:
        if silent[i]:
            j = i
            while j < n and silent[j]:
                j += 1
            if j - i >= min_sil_frames:
                cut_regions.append((i * hop_len, min(audio.size, j * hop_len)))
            i = j
        else:
            i += 1

    # Invert cut_regions into speech spans
    raw_spans: list[tuple[int, int]] = []
    cursor = 0
    for c_start, c_end in cut_regions:
        if c_start > cursor:
            raw_spans.append((cursor, c_start))
        cursor = c_end
    if cursor < audio.size:
        raw_spans.append((cursor, audio.size))

    # Apply padding, split overly long spans, and filter out clips shorter than min_duration_s
    final_spans: list[tuple[int, int]] = []
    for s, e in raw_spans:
        ps = max(0, s - pad_samples)
        pe = min(audio.size, e + pad_samples)
        for sub_s, sub_e in _split_long_span(
            audio, sr, ps, pe, max_samples, min_samples, pad_samples
        ):
            if sub_e - sub_s >= min_samples:
                final_spans.append((sub_s, sub_e))
    return final_spans


def collect_audio_files(input_path: Path) -> list[Path]:
    """Collect supported audio files from a file or directory."""
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    files = [
        p
        for p in sorted(input_path.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTS
    ]
    return files


def transcribe_wavs_faster_whisper(
    wav_paths: list[Path],
    *,
    model_size: str = "large-v3-turbo",
    language: str | None = "ja",
    device: str = "auto",
    compute_type: str = "auto",
    beam_size: int = 5,
    vad_filter: bool = True,
    initial_prompt: str | None = None,
    existing_texts: dict[str, str] | None = None,
    skip_existing: bool = True,
) -> dict[str, str]:
    """Transcribe a list of WAV files using faster-whisper."""
    _ensure_cuda_dll_paths()
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Run `uv sync` (or `pip install faster-whisper`) first."
        ) from exc

    resolved_device = device
    if resolved_device == "auto":
        try:
            import torch

            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            resolved_device = "cpu"

    resolved_compute = compute_type
    if resolved_compute == "auto":
        resolved_compute = "float16" if resolved_device == "cuda" else "int8"

    lang_arg = None if (not language or language.lower() == "auto") else language.strip()
    prompt_arg = initial_prompt.strip() if initial_prompt and initial_prompt.strip() else None

    print(
        f"[whisper] Loading faster-whisper model='{model_size}' "
        f"(device={resolved_device}, compute={resolved_compute}, lang={lang_arg or 'auto'})...",
        flush=True,
    )
    model = WhisperModel(model_size, device=resolved_device, compute_type=resolved_compute)

    results: dict[str, str] = dict(existing_texts or {})
    total = len(wav_paths)
    for idx, wav in enumerate(wav_paths, start=1):
        key = str(wav.resolve())
        if skip_existing and results.get(key, "").strip():
            print(f"[prep {idx}/{total}] Skipping (already has text): {wav.name}", flush=True)
            continue

        segments, _info = model.transcribe(
            str(wav),
            language=lang_arg,
            beam_size=beam_size,
            vad_filter=vad_filter,
            initial_prompt=prompt_arg,
            condition_on_previous_text=False,
        )
        text = "".join(seg.text for seg in segments).strip()
        results[key] = text
        preview = text[:48] + ("..." if len(text) > 48 else "")
        print(f"[prep {idx}/{total}] {wav.name} -> {preview}", flush=True)

    return results


def _read_existing_manifest_texts(manifest_path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    rows: list[dict[str, Any]] = []
    texts: dict[str, str] = {}
    base_dir = manifest_path.parent
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        raw_audio = str(obj.get("audio") or obj.get("audio_path") or "")
        resolved = Path(raw_audio) if Path(raw_audio).is_absolute() else (base_dir / raw_audio)
        resolved = resolved.resolve()
        rows.append(
            {
                "audio": str(resolved),
                "text": str(obj.get("text", "")),
                "speaker": str(obj.get("speaker", "0")),
            }
        )
        texts[str(resolved)] = str(obj.get("text", ""))
    return rows, texts


def _write_manifest(manifest_path: Path, rows: list[dict[str, Any]], write_sidecar_txt: bool) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if write_sidecar_txt and row.get("text", "").strip():
                wav = Path(row["audio"])
                if wav.is_file():
                    wav.with_suffix(".txt").write_text(row["text"].strip(), encoding="utf-8")


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    wavs_dir = output_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    source_files = collect_audio_files(input_path)
    if not source_files:
        raise RuntimeError(f"No supported audio files found under: {input_path}")

    print(f"[prep] Found {len(source_files)} source audio file(s).", flush=True)
    processed_wavs: list[Path] = []
    used_names: set[str] = set()
    clip_idx = 0

    for fi, src in enumerate(source_files, start=1):
        print(f"[prep {fi}/{len(source_files)}] Processing audio: {src.name}", flush=True)
        audio, sr = load_audio_mono(src)
        if args.highpass_hz > 0:
            audio = remove_dc_and_rumble(audio, sr, highpass_hz=args.highpass_hz)
        if args.target_sr > 0 and sr != args.target_sr:
            audio = resample_audio(audio, sr, args.target_sr)
            sr = args.target_sr

        if args.split_silence:
            spans = split_audio_on_silence(
                audio,
                sr,
                silence_db=args.silence_db,
                min_silence_ms=args.min_silence_ms,
                keep_silence_ms=args.keep_silence_ms,
                min_duration_s=args.min_duration_s,
                max_duration_s=args.max_duration_s,
            )
        else:
            if args.trim_silence:
                audio = trim_silence(
                    audio,
                    sr,
                    silence_db=args.silence_db,
                    pad_ms=args.keep_silence_ms,
                )
            dur = audio.size / float(sr) if sr > 0 else 0.0
            spans = [(0, audio.size)] if (args.min_duration_s <= dur <= args.max_duration_s) else []

        stem = src.stem
        for sub_i, (s, e) in enumerate(spans, start=1):
            clip = audio[s:e]
            if args.normalize:
                clip = normalize_audio(
                    clip,
                    target_rms_dbfs=args.target_rms_dbfs,
                    peak_ceiling_dbfs=args.peak_ceiling_dbfs,
                )
            clip_idx += 1
            base_name = f"{stem}_{sub_i:04d}.wav" if args.split_silence else f"{stem}.wav"
            out_name = base_name
            if out_name.lower() in used_names:
                out_name = f"{fi:03d}_{base_name}"
            used_names.add(out_name.lower())
            out_path = wavs_dir / out_name
            sf.write(str(out_path), clip, sr, subtype="PCM_16")
            processed_wavs.append(out_path.resolve())

    if not processed_wavs:
        logger.warning("No clips survived duration/silence filtering from input '%s'.", input_path)
    else:
        logger.info("Preprocessed %d clip(s) into '%s'.", len(processed_wavs), wavs_dir)

    print(f"[prep] Wrote {len(processed_wavs)} processed WAV clip(s) to {wavs_dir}", flush=True)

    texts: dict[str, str] = {}
    if args.transcribe and processed_wavs:
        texts = transcribe_wavs_faster_whisper(
            processed_wavs,
            model_size=args.whisper_model,
            language=args.language,
            device=args.whisper_device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            vad_filter=args.vad_filter,
            initial_prompt=args.initial_prompt,
            skip_existing=False,
        )

    rows = [
        {
            "audio": str(w),
            "text": texts.get(str(w), ""),
            "speaker": args.speaker,
        }
        for w in processed_wavs
    ]
    manifest_path = output_dir / "manifest.jsonl"
    _write_manifest(manifest_path, rows, write_sidecar_txt=args.write_txt)

    return {
        "mode": "pipeline",
        "source_files": len(source_files),
        "output_clips": len(processed_wavs),
        "transcribed": sum(1 for r in rows if r["text"].strip()),
        "output_dir": str(output_dir),
        "manifest_path": str(manifest_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_transcribe(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    input_path = Path(args.input).resolve()

    existing_texts: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    if input_path.is_file() and input_path.suffix.lower() == ".jsonl":
        rows, existing_texts = _read_existing_manifest_texts(input_path)
        wav_paths = [Path(r["audio"]) for r in rows if Path(r["audio"]).is_file()]
        out_manifest = Path(args.output_manifest).resolve() if args.output_manifest else input_path
    else:
        wav_paths = collect_audio_files(input_path)
        for w in wav_paths:
            txt_p = w.with_suffix(".txt")
            existing = txt_p.read_text(encoding="utf-8").strip() if txt_p.is_file() else ""
            existing_texts[str(w.resolve())] = existing
            rows.append({"audio": str(w.resolve()), "text": existing, "speaker": args.speaker})
        out_manifest = (
            Path(args.output_manifest).resolve()
            if args.output_manifest
            else (input_path / "manifest.jsonl")
        )

    if not wav_paths:
        raise RuntimeError(f"No WAV files found to transcribe from: {input_path}")

    texts = transcribe_wavs_faster_whisper(
        wav_paths,
        model_size=args.whisper_model,
        language=args.language,
        device=args.whisper_device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
        vad_filter=args.vad_filter,
        initial_prompt=args.initial_prompt,
        existing_texts=existing_texts,
        skip_existing=not args.overwrite,
    )

    for row in rows:
        key = str(Path(row["audio"]).resolve())
        if key in texts:
            row["text"] = texts[key]

    _write_manifest(out_manifest, rows, write_sidecar_txt=args.write_txt)
    return {
        "mode": "transcribe",
        "total_clips": len(rows),
        "transcribed": sum(1 for r in rows if r["text"].strip()),
        "manifest_path": str(out_manifest),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _add_whisper_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--whisper-model",
        default="large-v3-turbo",
        help="faster-whisper model name (default: large-v3-turbo; e.g. large-v3, medium, small).",
    )
    p.add_argument(
        "--language",
        default="ja",
        help="Language code for transcription (default: ja; use 'auto' for auto-detect).",
    )
    p.add_argument(
        "--whisper-device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device for faster-whisper (default: auto).",
    )
    p.add_argument(
        "--compute-type",
        default="auto",
        help="CTranslate2 compute type (default: auto -> float16 on CUDA, int8 on CPU).",
    )
    p.add_argument("--beam-size", type=int, default=5, help="Whisper beam size (default: 5).")
    p.add_argument(
        "--no-vad-filter",
        dest="vad_filter",
        action="store_false",
        default=True,
        help="Disable Silero VAD filtering inside faster-whisper.",
    )
    p.add_argument("--initial-prompt", default=None, help="Optional initial prompt for Whisper.")
    p.add_argument("--speaker", default="0", help="Speaker ID written into manifest rows (default: 0).")
    p.add_argument(
        "--write-txt",
        action="store_true",
        default=True,
        help="Write sidecar .txt transcript files next to each WAV (default: enabled).",
    )
    p.add_argument(
        "--no-write-txt",
        dest="write_txt",
        action="store_false",
        help="Do not write sidecar .txt files.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset_prep.py",
        description="TTS dataset preprocessing & faster-whisper transcription tool for Drama-3 LoRA.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pipe = sub.add_parser(
        "pipeline",
        help="Run full audio preprocessing (silence split, trim, resample, normalize) + optional faster-whisper transcription.",
    )
    p_pipe.add_argument("--input", required=True, help="Input audio file or folder.")
    p_pipe.add_argument("--output-dir", required=True, help="Output directory for processed wavs/ and manifest.jsonl.")
    p_pipe.add_argument("--target-sr", type=int, default=44100, help="Target sample rate in Hz (0 keeps original; default: 44100).")
    p_pipe.add_argument("--split-silence", action="store_true", default=True, help="Split audio on silent pauses (default: enabled).")
    p_pipe.add_argument("--no-split-silence", dest="split_silence", action="store_false", help="Disable silence splitting.")
    p_pipe.add_argument("--trim-silence", action="store_true", default=True, help="Trim leading/trailing silence when not splitting.")
    p_pipe.add_argument("--no-trim-silence", dest="trim_silence", action="store_false", help="Disable silence trimming.")
    p_pipe.add_argument("--silence-db", type=float, default=-40.0, help="Silence threshold in dBFS (default: -40.0).")
    p_pipe.add_argument("--min-silence-ms", type=float, default=400.0, help="Minimum silent pause duration in ms (default: 400).")
    p_pipe.add_argument("--keep-silence-ms", type=float, default=120.0, help="Padding kept around speech in ms (default: 120).")
    p_pipe.add_argument("--min-duration-s", type=float, default=1.0, help="Drop clips shorter than this (s, default: 1.0).")
    p_pipe.add_argument("--max-duration-s", type=float, default=15.0, help="Split/drop clips longer than this (s, default: 15.0).")
    p_pipe.add_argument("--normalize", action="store_true", default=True, help="RMS/peak normalize clips (default: enabled).")
    p_pipe.add_argument("--no-normalize", dest="normalize", action="store_false", help="Disable loudness normalization.")
    p_pipe.add_argument("--target-rms-dbfs", type=float, default=-20.0, help="Target RMS level in dBFS (default: -20.0).")
    p_pipe.add_argument("--peak-ceiling-dbfs", type=float, default=-1.0, help="Peak ceiling in dBFS (default: -1.0).")
    p_pipe.add_argument("--highpass-hz", type=float, default=60.0, help="High-pass rumble filter cutoff Hz (0 disables; default: 60).")
    p_pipe.add_argument("--transcribe", action="store_true", default=True, help="Transcribe processed clips with faster-whisper (default: enabled).")
    p_pipe.add_argument("--no-transcribe", dest="transcribe", action="store_false", help="Skip transcription.")
    _add_whisper_args(p_pipe)
    p_pipe.set_defaults(func=run_pipeline)

    p_tr = sub.add_parser(
        "transcribe",
        help="Transcribe an existing WAV folder or JSONL manifest using faster-whisper.",
    )
    p_tr.add_argument("--input", required=True, help="WAV folder or existing JSONL manifest.")
    p_tr.add_argument("--output-manifest", default=None, help="Output JSONL path (defaults to updating input manifest or <input>/manifest.jsonl).")
    p_tr.add_argument("--overwrite", action="store_true", default=False, help="Re-transcribe clips that already have text.")
    _add_whisper_args(p_tr)
    p_tr.set_defaults(func=run_transcribe)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        logger.info("Starting dataset_prep command='%s' input='%s'", args.command, args.input)
        report = args.func(args)
        logger.info("Completed dataset_prep command='%s' in %.2fs", args.command, report.get("elapsed_s", 0.0))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except KeyboardInterrupt:
        logger.warning("dataset_prep interrupted by user.")
        return 130
    except Exception:
        logger.exception("dataset_prep failed with unhandled error.")
        raise


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
