"""Self-contained smoke tests for the standalone Drama-3 GGUF LoRA trainer.

Runs without requiring external GGUF model weights or drama3-train-bridge.exe.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from drama3_lora.audio_decoder import (
    ADAPTER_META_FILENAME,
    GGUF_ADAPTER_SCHEMA_VERSION,
    GGUFAudioDecoder,
    inject_gguf_audio_decoder_lora,
    iter_gguf_lora_modules,
    load_gguf_lora_adapter,
    merge_gguf_lora_to_new_file,
    save_gguf_lora_adapter,
)
from drama3_lora.gguf_reader import (
    GGML_TYPE_F32,
    GGML_TYPE_Q8_0,
    GGUFReader,
    dequantize_q4_k,
    dequantize_q4_k_torch,
    dequantize_q8_0,
    quantize_q8_0,
)
from drama3_lora.trainer import (
    load_config,
    load_manifest,
    resolve_split_layer,
)
from train_lora import build_parser


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_mini_drama3_gguf(
    path: Path,
    *,
    dim: int = 32,
    heads: int = 4,
    kv_heads: int = 2,
    vocab: int = 64,
    shared: int = 1,
    codebooks: int = 3,
) -> Path:
    """Write a minimal valid GGUF v3 file with Drama-3 audio-decoder metadata and Q8_0/F32 tensors."""
    head_dim = dim // heads
    kv_dim = kv_heads * head_dim
    ffn_dim = dim * 2
    n_residual = codebooks - 1
    rng = np.random.default_rng(1234)

    output_token_ids = [99] + list(range(100, 100 + vocab))
    output_token_ids_payload = struct.pack("<IQ", 4, len(output_token_ids)) + struct.pack(
        f"<{len(output_token_ids)}I", *output_token_ids
    )
    kv_items: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_gguf_str("drama3")),
        ("drama3.codec.sha256", 8, _pack_gguf_str("test-codec-sha256-0123456789abcdef")),
        ("drama3.semantic_start_token_id", 4, struct.pack("<I", 100)),
        ("drama3.semantic_end_token_id", 4, struct.pack("<I", 100 + vocab - 1)),
        ("drama3.eos_token_id", 4, struct.pack("<I", 99)),
        ("drama3.pad_token_id", 4, struct.pack("<I", 98)),
        ("drama3.output.token_ids", 9, output_token_ids_payload),
        ("drama3.text.vocab_size", 4, struct.pack("<I", 256)),
        ("speech.sample_rate", 4, struct.pack("<I", 44100)),
        ("drama3.codec.hop_length", 4, struct.pack("<I", 2048)),
        ("drama3.audio_decoder.dim", 4, struct.pack("<I", dim)),
        ("drama3.audio_decoder.n_head", 4, struct.pack("<I", heads)),
        ("drama3.audio_decoder.n_local_heads", 4, struct.pack("<I", kv_heads)),
        ("drama3.audio_decoder.head_dim", 4, struct.pack("<I", head_dim)),
        ("drama3.audio_decoder.rotary_dim", 4, struct.pack("<I", head_dim)),
        ("drama3.audio_decoder.intermediate_size", 4, struct.pack("<I", ffn_dim)),
        ("drama3.audio_decoder.num_codebooks", 4, struct.pack("<I", codebooks)),
        ("drama3.audio_decoder.vocab_size", 4, struct.pack("<I", vocab)),
        ("drama3.audio_decoder.shared_enrichment_layers", 4, struct.pack("<I", shared)),
        ("drama3.audio_decoder.vq_backbone_codebooks", 4, struct.pack("<I", 0)),
        ("drama3.audio_decoder.norm_eps", 6, struct.pack("<f", 1e-6)),
        ("drama3.audio_decoder.rope_base", 6, struct.pack("<f", 10000.0)),
    ]

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_f32(name: str, shape_rows_cols: tuple[int, ...], arr: np.ndarray) -> None:
        gguf_ne = tuple(reversed(shape_rows_cols))
        tensors.append((name, gguf_ne, GGML_TYPE_F32, arr.astype(np.float32).tobytes()))

    def add_q8(name: str, out_dim: int, in_dim: int) -> None:
        w = (rng.standard_normal((out_dim, in_dim)) * 0.05).astype(np.float32)
        tensors.append((name, (in_dim, out_dim), GGML_TYPE_Q8_0, quantize_q8_0(w)))

    add_f32(
        "ad.codebook_embd",
        ((codebooks - 1) * vocab, dim),
        rng.standard_normal(((codebooks - 1) * vocab, dim)) * 0.05,
    )
    for l_idx in range(shared + n_residual):
        p = f"ad.shared.{l_idx}." if l_idx < shared else f"ad.layer.{l_idx - shared}."
        add_f32(p + "embd", (vocab, dim), rng.standard_normal((vocab, dim)) * 0.05)
        for norm_name in ("enorm", "hnorm", "attn_norm", "ffn_norm", "final_norm"):
            add_f32(p + norm_name, (dim,), np.ones((dim,), dtype=np.float32))
        add_f32(p + "attn_q_norm", (head_dim,), np.ones((head_dim,), dtype=np.float32))
        add_f32(p + "attn_k_norm", (head_dim,), np.ones((head_dim,), dtype=np.float32))
        add_q8(p + "eh_proj", dim, dim * 2)
        add_q8(p + "attn_q", dim, dim)
        add_q8(p + "attn_k", kv_dim, dim)
        add_q8(p + "attn_v", kv_dim, dim)
        add_q8(p + "attn_gate", dim, dim)
        add_q8(p + "attn_output", dim, dim)
        add_q8(p + "ffn_gate", ffn_dim, dim)
        add_q8(p + "ffn_up", ffn_dim, dim)
        add_q8(p + "ffn_down", dim, ffn_dim)
    for b in range(n_residual):
        add_q8(f"ad.head.{b}", vocab, dim)

    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), len(kv_items))
    for k, tid, payload in kv_items:
        header += _pack_gguf_str(k)
        header += struct.pack("<I", tid)
        header += payload

    alignment = 32
    offset = 0
    tensor_infos = bytearray()
    aligned_blobs: list[bytes] = []
    for name, ne, ggml_type, blob in tensors:
        tensor_infos += _pack_gguf_str(name)
        tensor_infos += struct.pack("<I", len(ne))
        for d in ne:
            tensor_infos += struct.pack("<Q", d)
        tensor_infos += struct.pack("<IQ", ggml_type, offset)
        pad = (alignment - (len(blob) % alignment)) % alignment
        aligned_blobs.append(blob + (b"\x00" * pad))
        offset += len(blob) + pad

    header += tensor_infos
    hdr_pad = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * hdr_pad
    path.write_bytes(bytes(header) + b"".join(aligned_blobs))
    return path


def test_q8_0_roundtrip_accuracy() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, 64)).astype(np.float32)
    q = quantize_q8_0(x)
    rec = dequantize_q8_0(q, (8, 64))
    snr = 10.0 * np.log10(np.sum(x**2) / np.sum((x - rec) ** 2))
    assert snr > 35.0


def test_q4_k_numpy_and_torch_dequant_parity() -> None:
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 256, size=(4 * 2, 144), dtype=np.uint8)
    dm = np.array([0.05, 0.02], dtype=np.float16).view(np.uint8)
    raw[:, 0:4] = dm
    raw_bytes = raw.tobytes()

    np_out = dequantize_q4_k(raw_bytes, (4, 512))
    torch_out = dequantize_q4_k_torch(torch.from_numpy(raw.reshape(4, 2, 144))).numpy()
    assert np.allclose(np_out, torch_out, atol=1e-5, rtol=1e-5)


def test_gguf_audio_decoder_lora_save_load_and_merge(tmp_path: Path) -> None:
    torch.manual_seed(0)
    base_gguf = _write_mini_drama3_gguf(tmp_path / "mini.gguf")

    with GGUFReader(base_gguf) as reader:
        assert reader.tensor_count > 10

    model = GGUFAudioDecoder.from_gguf(base_gguf, device="cpu", dtype=torch.float32)
    injected = inject_gguf_audio_decoder_lora(
        model,
        target_groups=["tower_attn", "tower_mlp"],
        rank=4,
        alpha=8.0,
        dropout=0.0,
    )
    assert len(injected) > 0

    for _, mod in iter_gguf_lora_modules(model):
        with torch.no_grad():
            mod.lora_B.fill_(0.05)

    adapter_dir = tmp_path / "adapter"
    save_gguf_lora_adapter(
        model,
        adapter_dir,
        base_gguf_path=base_gguf,
        rank=4,
        alpha=8.0,
        dropout=0.0,
        target_groups=["tower_attn", "tower_mlp"],
    )
    meta = json.loads((adapter_dir / ADAPTER_META_FILENAME).read_text(encoding="utf-8"))
    assert meta["schema_version"] == GGUF_ADAPTER_SCHEMA_VERSION

    reloaded = GGUFAudioDecoder.from_gguf(base_gguf, device="cpu", dtype=torch.float32)
    load_gguf_lora_adapter(reloaded, adapter_dir, base_gguf_path=base_gguf, strict=True)
    h = torch.randn(4, 32)
    frames = torch.tensor(
        [
            [10, 0, 0, 0],
            [101, 2, 3, 4],
            [102, 5, 6, 7],
            [103, 8, 9, 10],
            [99, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    out1 = model(h, frames)
    out2 = reloaded(h, frames)
    assert torch.allclose(out1.residual_logits[0], out2.residual_logits[0], atol=1e-5)

    merged_gguf = tmp_path / "merged.gguf"
    base_bytes_before = base_gguf.read_bytes()
    merge_report = merge_gguf_lora_to_new_file(
        base_gguf_path=base_gguf,
        adapter_dir=adapter_dir,
        output_gguf_path=merged_gguf,
    )
    assert merged_gguf.is_file()
    assert merge_report["merged_tensors"] == len(injected)
    assert base_gguf.read_bytes() == base_bytes_before


def test_config_manifest_and_cli_parser(tmp_path: Path) -> None:
    wav_path = tmp_path / "utt.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        json.dumps({"id": "s1", "audio": "utt.wav", "text": "Hello world.", "speaker": "0"}) + "\n",
        encoding="utf-8",
    )
    records = load_manifest(manifest, min_duration_s=0.5, max_duration_s=10.0)
    assert len(records) == 1
    assert records[0].record_id == "s1"

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"model:\n  gguf_model_path: ./model.gguf\ndata:\n  train_manifest: {manifest.name}\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path, resolve_paths=True)
    assert resolve_split_layer(cfg) == 32

    parser = build_parser()
    parsed = parser.parse_args(["check"])
    assert parsed.command == "check"


def test_lora_linear_bf16_base_uses_fp32_master_weights() -> None:
    from drama3_lora.lora_base import LoRALinear

    base = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    lora = LoRALinear(base, rank=8, alpha=16.0, dropout=0.0)
    assert lora.base_layer.weight.dtype == torch.bfloat16
    assert lora.lora_A.dtype == torch.float32
    assert lora.lora_B.dtype == torch.float32

    # Regression check: in BF16, 0.015625 (2^-6) has ULP ~1.22e-4 so lr=4e-5 stalls.
    # With FP32 master weights, AdamW must move lora_B cleanly past 0.015625.
    with torch.no_grad():
        lora.lora_B.fill_(0.015625)
    opt = torch.optim.AdamW([lora.lora_A, lora.lora_B], lr=4e-5)
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    y = lora(x)
    assert y.dtype == torch.bfloat16
    y.float().pow(2).mean().backward()
    opt.step()
    assert float((lora.lora_B.detach() - 0.015625).abs().max().item()) > 1e-5


def test_validate_config_split_layer_zero_and_leakage(tmp_path: Path) -> None:
    import pytest
    from drama3_lora.trainer import (
        DataConfig,
        LoRAConfig,
        ManifestRecord,
        ModelConfig,
        TrainConfig,
        TrainerConfig,
        check_split_leakage,
        validate_config,
    )

    bad_cfg = TrainerConfig(
        model=ModelConfig(gguf_model_path="./m.gguf"),
        data=DataConfig(train_manifest="./t.jsonl"),
        lora=LoRAConfig(rank=0),
        train=TrainConfig(max_steps=10),
    )
    with pytest.raises(ValueError, match="rank"):
        validate_config(bad_cfg)

    ad_only_cfg = TrainerConfig(
        model=ModelConfig(gguf_model_path="./m.gguf"),
        data=DataConfig(train_manifest="./t.jsonl"),
        lora=LoRAConfig(backbone_suffix_layers=0),
        train=TrainConfig(max_steps=10),
    )
    validate_config(ad_only_cfg)
    assert resolve_split_layer(ad_only_cfg) == 40

    wav = tmp_path / "dup.wav"
    wav.write_bytes(b"RIFF")
    rec = ManifestRecord(record_id="u1", audio=wav, text="hello", speaker="0", duration_s=1.0)
    with pytest.raises(ValueError, match="leakage"):
        check_split_leakage([rec], [rec])


def test_infer_lora_cli_parser() -> None:
    from infer_lora import build_parser

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "--gguf",
            "./model.gguf",
            "--adapter",
            "./loras/final_adapter",
            "--text",
            "Hello",
            "-o",
            "./out.wav",
        ]
    )
    assert parsed.gguf == "./model.gguf"
    assert parsed.adapter == "./loras/final_adapter"
    assert parsed.device == "Vulkan0"
    assert parsed.voice == "none"


def test_explicit_exe_paths_do_not_silently_fallback(tmp_path: Path) -> None:
    import pytest
    from drama3_lora.trainer import resolve_bridge_exe
    from infer_lora import resolve_speech_exe

    missing_speech = tmp_path / "missing_speech.exe"
    missing_bridge = tmp_path / "missing_bridge.exe"
    with pytest.raises(FileNotFoundError, match="speech.exe"):
        resolve_speech_exe(str(missing_speech))
    with pytest.raises(FileNotFoundError, match="drama3-train-bridge.exe"):
        resolve_bridge_exe(str(missing_bridge))


def test_dataset_prep_silence_split_and_normalize(tmp_path: Path) -> None:
    import soundfile as sf
    from dataset_prep import (
        normalize_audio,
        remove_dc_and_rumble,
        resample_audio,
        split_audio_on_silence,
        trim_silence,
    )

    sr = 16000
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    silence = np.zeros(int(sr * 0.8), dtype=np.float32)
    combined = np.concatenate([silence, tone, silence, tone, silence])

    spans = split_audio_on_silence(
        combined,
        sr,
        silence_db=-40.0,
        min_silence_ms=300.0,
        keep_silence_ms=80.0,
        min_duration_s=0.5,
        max_duration_s=5.0,
    )
    assert len(spans) == 2

    trimmed = trim_silence(combined, sr, silence_db=-40.0, pad_ms=50.0)
    assert trimmed.size < combined.size
    assert trimmed.size > tone.size * 2

    cleaned = remove_dc_and_rumble(tone + 0.15, sr, highpass_hz=60.0)
    assert abs(float(np.mean(cleaned))) < 1e-3

    norm = normalize_audio(cleaned, target_rms_dbfs=-20.0, peak_ceiling_dbfs=-1.0)
    assert float(np.max(np.abs(norm))) <= 10.0 ** (-1.0 / 20.0) + 1e-4

    resampled = resample_audio(norm, sr, 44100)
    assert abs(resampled.size - int(round(norm.size * 44100 / sr))) <= 2

    wav_in = tmp_path / "raw.wav"
    sf.write(str(wav_in), combined, sr, subtype="PCM_16")
    assert wav_in.is_file()


def test_dataset_prep_cli_pipeline_no_transcribe(tmp_path: Path) -> None:
    import soundfile as sf
    from dataset_prep import build_parser, run_pipeline

    sr = 16000
    t = np.linspace(0.0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
    tone = 0.3 * np.sin(2.0 * np.pi * 330.0 * t).astype(np.float32)
    sil = np.zeros(int(sr * 0.7), dtype=np.float32)
    raw = np.concatenate([sil, tone, sil, tone, sil])

    in_dir = tmp_path / "raw"
    in_dir.mkdir()
    sf.write(str(in_dir / "session.wav"), raw, sr, subtype="PCM_16")

    out_dir = tmp_path / "processed"
    args = build_parser().parse_args(
        [
            "pipeline",
            "--input",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--no-transcribe",
            "--min-duration-s",
            "0.5",
        ]
    )
    rep = run_pipeline(args)
    assert rep["output_clips"] == 2
    assert (out_dir / "manifest.jsonl").is_file()
    out_wavs = sorted((out_dir / "wavs").glob("*.wav"))
    assert len(out_wavs) == 2
    info = sf.info(str(out_wavs[0]))
    assert info.samplerate == 44100
    assert info.channels == 1


def test_logging_writes_only_warn_and_error_to_error_log(tmp_path: Path) -> None:
    from drama3_lora.logging_utils import setup_logging

    logger = setup_logging("test_err_log_unique", project_root=tmp_path)
    logger.info("info_only_msg")
    logger.warning("warn_persisted_msg")
    logger.error("error_persisted_msg")
    for h in logger.handlers:
        h.flush()

    log_file = tmp_path / "error.log"
    assert log_file.is_file()
    content = log_file.read_text(encoding="utf-8")
    assert "info_only_msg" not in content
    assert "[WARNING] [test_err_log_unique] warn_persisted_msg" in content
    assert "[ERROR] [test_err_log_unique] error_persisted_msg" in content
