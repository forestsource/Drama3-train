"""Trainable PyTorch reference implementation of Drama 3's GGUF Audio Decoder + LoRA.

This module implements the exact 13-layer Codebook-MTP audio decoder (`ad.shared.0..3`
+ `ad.layer.0..8` + `ad.head.0..8` + `ad.codebook_embd`) matching
`speech.cpp/src/families/drama3/audio-decoder.cpp` and `tasks/ft/convert/convert.py`:

  1. Norm weights in GGUF are already shifted (`1 + w` from `zero_centred()` in
     `convert.py`), so RMSNorm multiplies directly by `weight` without adding 1.0.
  2. Attention projections in GGUF are split into 4 matrices (`attn_q`, `attn_gate`,
     `attn_k`, `attn_v`) instead of fused `wqkv`, so each LoRA target corresponds
     1-to-1 to a real GGUF tensor name (`ad.shared.N.*` / `ad.layer.N.*`).
  3. `ad.codebook_embd` holds codebooks 1..9 only (shape `[9 * 4096, dim]`), indexed
     at `(b - 1) * vocab_size + code` for `b = 1 + vq_backbone_codebooks .. num_codebooks - 1`.
  4. Interleaved (adjacent-pair, GGML_ROPE_TYPE_NORMAL) partial RoPE in float32.
  5. Loss computation strictly follows Drama 3 paper §§2-3: single causal shift,
     semantic conditioning on all positions including reference frames, and
     cross-entropy over assistant audio frames only for residual codebooks 1..9.
     The GGUF backbone's reduced 4097-vocab `output` head is NEVER treated as the
     full 252,288-vocab text lm_head.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from drama3_lora.gguf_reader import (
    GGML_TYPE_Q8_0,
    GGUFReader,
    compute_file_sha256,
    compute_gguf_header_fingerprint,
    quantize_q8_0,
    read_sha256sums_entry,
)
from drama3_lora.lora_base import AdapterCompatibilityError, LoRALinear

GGUF_ADAPTER_SCHEMA_VERSION = "drama3-gguf-audio-decoder-lora-v1"
GGUF_ADAPTER_SCHEMA_VERSION_V2 = "drama3-gguf-lora-v2"
GGUF_ADAPTER_SUPPORTED_SCHEMAS = (GGUF_ADAPTER_SCHEMA_VERSION, GGUF_ADAPTER_SCHEMA_VERSION_V2)
GGUF_ALLOWED_BACKBONE_SUFFIXES = frozenset(
    {
        "attn_q",
        "attn_gate",
        "attn_k",
        "attn_v",
        "attn_output",
        "ssm_in_qkv",
        "ssm_in_z",
        "ssm_out",
        "ffn_gate_shexp",
        "ffn_up_shexp",
        "ffn_down_shexp",
    }
)
GGUF_ADAPTER_WEIGHTS_FILENAME = "adapter_model.safetensors"
GGUF_ADAPTER_META_FILENAME = "adapter_meta.json"
ADAPTER_META_FILENAME = GGUF_ADAPTER_META_FILENAME
GGUFLoRALinear = LoRALinear

GGUF_TOWER_TARGET_SUFFIXES: dict[str, tuple[str, ...]] = {
    "tower_attn": ("attn_q", "attn_gate", "attn_k", "attn_v", "attn_output"),
    "tower_mlp": ("eh_proj", "ffn_gate", "ffn_up", "ffn_down"),
}


@dataclass(frozen=True)
class GGUFAudioDecoderConfig:
    dim: int
    n_head: int
    n_local_heads: int
    head_dim: int
    rotary_dim: int
    intermediate_size: int
    num_codebooks: int
    vocab_size: int
    shared_enrichment_layers: int
    vq_backbone_codebooks: int
    norm_eps: float
    rope_base: float
    eos_token_id: int
    semantic_start_token_id: int
    semantic_end_token_id: int
    pad_token_id: int
    codec_sha256: str
    source_repo_url: str
    source_url: str
    model_name: str
    output_head_vocab_size: int
    full_text_vocab_size: int

    @classmethod
    def from_gguf(cls, reader: GGUFReader) -> "GGUFAudioDecoderConfig":
        arch = reader.require_meta("general.architecture")
        if arch != "drama3":
            raise ValueError(f"Expected drama3 GGUF, got architecture={arch!r}")
        a = "drama3.audio_decoder."
        output_ids = reader.require_meta("drama3.output.token_ids")
        if not isinstance(output_ids, list) or len(output_ids) != 1 + int(reader.require_meta(a + "vocab_size")):
            raise ValueError(
                f"Unexpected drama3.output.token_ids length: {len(output_ids) if isinstance(output_ids, list) else type(output_ids)}"
            )
        return cls(
            dim=int(reader.require_meta(a + "dim")),
            n_head=int(reader.require_meta(a + "n_head")),
            n_local_heads=int(reader.require_meta(a + "n_local_heads")),
            head_dim=int(reader.require_meta(a + "head_dim")),
            rotary_dim=int(reader.require_meta(a + "rotary_dim")),
            intermediate_size=int(reader.require_meta(a + "intermediate_size")),
            num_codebooks=int(reader.require_meta(a + "num_codebooks")),
            vocab_size=int(reader.require_meta(a + "vocab_size")),
            shared_enrichment_layers=int(reader.require_meta(a + "shared_enrichment_layers")),
            vq_backbone_codebooks=int(reader.require_meta(a + "vq_backbone_codebooks")),
            norm_eps=float(reader.require_meta(a + "norm_eps")),
            rope_base=float(reader.require_meta(a + "rope_base")),
            eos_token_id=int(reader.require_meta("drama3.eos_token_id")),
            semantic_start_token_id=int(reader.require_meta("drama3.semantic_start_token_id")),
            semantic_end_token_id=int(reader.require_meta("drama3.semantic_end_token_id")),
            pad_token_id=int(reader.require_meta("drama3.pad_token_id")),
            codec_sha256=str(reader.require_meta("drama3.codec.sha256")),
            source_repo_url=str(reader.get_meta("general.source.repo_url", "")),
            source_url=str(reader.get_meta("general.source.url", "")),
            model_name=str(reader.get_meta("general.name", "Drama-3-Japanese")),
            output_head_vocab_size=len(output_ids),
            full_text_vocab_size=int(reader.require_meta("drama3.text.vocab_size")),
        )

    @property
    def num_residual_layers(self) -> int:
        return self.num_codebooks - 1

    @property
    def total_layers(self) -> int:
        return self.shared_enrichment_layers + self.num_residual_layers

    @property
    def base_model_id(self) -> str:
        repo = self.source_repo_url.rstrip("/")
        if "huggingface.co/" in repo:
            return repo.split("huggingface.co/", 1)[1]
        return self.model_name

    @property
    def base_revision(self) -> str:
        if "/tree/" in self.source_url:
            return self.source_url.rsplit("/tree/", 1)[1].strip("/")
        return "unknown"


class DirectRMSNorm(nn.Module):
    """RMSNorm multiplying directly by pre-shifted GGUF weight (`1 + w` from convert.py)."""

    def __init__(self, dim: int, eps: float, *, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype, device=device), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (x_f32 * rms) * self.weight.float()
        return out.to(x.dtype)


def _apply_normal_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int,
    rope_base: float,
) -> torch.Tensor:
    """GGML_ROPE_TYPE_NORMAL (adjacent pairs) partial RoPE in float32.

    x: [seq_len, n_heads, head_dim], positions: [seq_len]
    """
    exponents = torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32)
    freqs = positions.float()[:, None] * (rope_base ** (-exponents / float(rotary_dim)))
    cos = freqs.cos()[:, None, :]
    sin = freqs.sin()[:, None, :]
    x_rot = x[..., :rotary_dim].float()
    even = x_rot[..., 0::2]
    odd = x_rot[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)
    if rotary_dim < x.shape[-1]:
        return torch.cat((rotated.to(x.dtype), x[..., rotary_dim:]), dim=-1)
    return rotated.to(x.dtype)


def quantize_dequantize_q8_0_torch(x: torch.Tensor) -> torch.Tensor:
    """Emulate ggml Q8_0 activation quantization + dequantization in PyTorch.

    Used strictly for matched-precision parity verification against ggml CPU `mul_mat`,
    which quantizes activations to Q8_0/Q8_1 blocks of 32 before dot products.
    """
    k = x.shape[-1]
    if k % 32 != 0:
        raise ValueError(f"Q8_0 activation emulation requires last dim divisible by 32; got {k}")
    x_f32 = x.float()
    blocks = x_f32.reshape(*x_f32.shape[:-1], k // 32, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    d_f16 = (amax / 127.0).to(torch.float16)
    d_eff = d_f16.to(torch.float32)
    inv_d = torch.where(d_eff != 0.0, 1.0 / d_eff, 0.0)
    scaled = blocks * inv_d
    qs = torch.clamp(torch.trunc(scaled + torch.where(scaled >= 0.0, 0.5, -0.5)), -127.0, 127.0)
    return (qs * d_eff).reshape_as(x_f32).to(x.dtype)


def _apply_proj(module: nn.Module, inp: torch.Tensor, *, quantize_q8: bool) -> torch.Tensor:
    """Apply linear or LoRALinear with optional Q8_0 activation quantization on base weight."""
    if not quantize_q8:
        return module(inp)
    q_inp = quantize_dequantize_q8_0_torch(inp)
    if isinstance(module, LoRALinear):
        base_out = module.base_layer(q_inp)
        if not module.enabled:
            return base_out
        delta = F.linear(
            F.linear(module.lora_dropout(inp), module.lora_A),
            module.lora_B,
        )
        return base_out + delta * module.scaling
    return module(q_inp)


class GGUFAudioDecoderLayer(nn.Module):
    """Single Drama 3 AudioDecoder layer matching `audio-decoder.cpp::layer` op-for-op."""

    def __init__(
        self,
        cfg: GGUFAudioDecoderConfig,
        gguf_prefix: str,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.gguf_prefix = gguf_prefix  # e.g. "ad.shared.0." or "ad.layer.0."
        self.q8_act_emulation: bool = False
        q_dim = cfg.n_head * cfg.head_dim
        kv_dim = cfg.n_local_heads * cfg.head_dim

        self.embd = nn.Embedding(cfg.vocab_size, cfg.dim, dtype=dtype, device=device)
        self.enorm = DirectRMSNorm(cfg.dim, cfg.norm_eps, dtype=dtype, device=device)
        self.hnorm = DirectRMSNorm(cfg.dim, cfg.norm_eps, dtype=dtype, device=device)
        self.eh_proj = nn.Linear(2 * cfg.dim, cfg.dim, bias=False, dtype=dtype, device=device)

        self.attn_norm = DirectRMSNorm(cfg.dim, cfg.norm_eps, dtype=dtype, device=device)
        self.attn_q = nn.Linear(cfg.dim, q_dim, bias=False, dtype=dtype, device=device)
        self.attn_gate = nn.Linear(cfg.dim, q_dim, bias=False, dtype=dtype, device=device)
        self.attn_k = nn.Linear(cfg.dim, kv_dim, bias=False, dtype=dtype, device=device)
        self.attn_v = nn.Linear(cfg.dim, kv_dim, bias=False, dtype=dtype, device=device)
        self.attn_q_norm = DirectRMSNorm(cfg.head_dim, cfg.norm_eps, dtype=dtype, device=device)
        self.attn_k_norm = DirectRMSNorm(cfg.head_dim, cfg.norm_eps, dtype=dtype, device=device)
        self.attn_output = nn.Linear(q_dim, cfg.dim, bias=False, dtype=dtype, device=device)

        self.ffn_norm = DirectRMSNorm(cfg.dim, cfg.norm_eps, dtype=dtype, device=device)
        self.ffn_gate = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False, dtype=dtype, device=device)
        self.ffn_up = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False, dtype=dtype, device=device)
        self.ffn_down = nn.Linear(cfg.intermediate_size, cfg.dim, bias=False, dtype=dtype, device=device)

        self.final_norm = DirectRMSNorm(cfg.dim, cfg.norm_eps, dtype=dtype, device=device)

    def forward(
        self,
        hidden: torch.Tensor,
        codes: torch.Tensor,
        audio_mask: torch.Tensor,
        positions: torch.Tensor,
        unseen: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward over a single sequence of length L.

        hidden: [L, dim]
        codes: [L] int64 (clamped to [0, vocab_size - 1])
        audio_mask: [L, 1] float (1.0 where next frame is semantic audio, else 0.0)
        positions: [L] int64
        unseen: optional [L, dim] summed embeddings of unseen codebooks (layer 0 only)
        """
        cfg = self.cfg
        L = hidden.shape[0]
        codes_clamped = codes.clamp(0, cfg.vocab_size - 1)
        e = self.embd(codes_clamped) * audio_mask.to(hidden.dtype)
        if unseen is not None:
            e = e + unseen.to(hidden.dtype)

        q8 = self.q8_act_emulation
        x = _apply_proj(self.eh_proj, torch.cat((self.enorm(e), self.hnorm(hidden)), dim=-1), quantize_q8=q8)

        h = self.attn_norm(x)
        q = _apply_proj(self.attn_q, h, quantize_q8=q8).view(L, cfg.n_head, cfg.head_dim)
        k = _apply_proj(self.attn_k, h, quantize_q8=q8).view(L, cfg.n_local_heads, cfg.head_dim)
        v = _apply_proj(self.attn_v, h, quantize_q8=q8).view(L, cfg.n_local_heads, cfg.head_dim)
        gate = torch.sigmoid(_apply_proj(self.attn_gate, h, quantize_q8=q8))

        q = _apply_normal_rope(self.attn_q_norm(q), positions, cfg.rotary_dim, cfg.rope_base)
        k = _apply_normal_rope(self.attn_k_norm(k), positions, cfg.rotary_dim, cfg.rope_base)

        # Causal GQA attention matching ggml_flash_attn_ext / KeysValues::attend
        q_t = q.transpose(0, 1).unsqueeze(0)  # [1, n_head, L, head_dim]
        k_t = k.transpose(0, 1).unsqueeze(0)  # [1, n_local_heads, L, head_dim]
        v_t = v.transpose(0, 1).unsqueeze(0)
        if cfg.n_head != cfg.n_local_heads:
            repeat = cfg.n_head // cfg.n_local_heads
            k_t = k_t.repeat_interleave(repeat, dim=1)
            v_t = v_t.repeat_interleave(repeat, dim=1)

        attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
        attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(L, cfg.n_head * cfg.head_dim)
        x = x + _apply_proj(self.attn_output, attn_out * gate, quantize_q8=q8)

        h = self.ffn_norm(x)
        h = F.silu(_apply_proj(self.ffn_gate, h, quantize_q8=q8)) * _apply_proj(self.ffn_up, h, quantize_q8=q8)
        # ffn_down uses mul_mat_f32_activations (f32_act=true) in audio-decoder.cpp
        x = x + _apply_proj(self.ffn_down, h, quantize_q8=False)
        return self.final_norm(x)


@dataclass
class GGUFAudioDecoderLoss:
    total_loss: torch.Tensor
    codebook_loss: torch.Tensor
    per_codebook_losses: list[float]
    codebook_tokens: int

    @property
    def loss(self) -> torch.Tensor:
        return self.total_loss

    @property
    def audio_tokens(self) -> int:
        return self.codebook_tokens


@dataclass
class GGUFAudioDecoderForwardOutput:
    layer_outputs: list[torch.Tensor]
    residual_logits: list[torch.Tensor]


class GGUFAudioDecoder(nn.Module):
    """Full 13-layer Drama 3 Audio Decoder loaded directly from a Drama 3 GGUF file."""

    def __init__(
        self,
        cfg: GGUFAudioDecoderConfig,
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.q8_act_emulation: bool = False
        dev = torch.device(device)
        self.codebook_embd = nn.Embedding(
            (cfg.num_codebooks - 1) * cfg.vocab_size, cfg.dim, dtype=dtype, device=dev
        )
        self.shared_layers = nn.ModuleList(
            GGUFAudioDecoderLayer(cfg, f"ad.shared.{i}.", dtype=dtype, device=dev)
            for i in range(cfg.shared_enrichment_layers)
        )
        self.residual_layers = nn.ModuleList(
            GGUFAudioDecoderLayer(cfg, f"ad.layer.{i}.", dtype=dtype, device=dev)
            for i in range(cfg.num_residual_layers)
        )
        self.heads = nn.ModuleList(
            nn.Linear(cfg.dim, cfg.vocab_size, bias=False, dtype=dtype, device=dev)
            for _ in range(cfg.num_residual_layers)
        )
        # Freeze all base parameters by default.
        for p in self.parameters():
            p.requires_grad = False

    def set_q8_activation_emulation(self, enabled: bool) -> None:
        self.q8_act_emulation = bool(enabled)
        for layer in self.shared_layers:
            layer.q8_act_emulation = bool(enabled)
        for layer in self.residual_layers:
            layer.q8_act_emulation = bool(enabled)

    @property
    def device(self) -> torch.device:
        return self.codebook_embd.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.codebook_embd.weight.dtype

    def is_semantic(self, main_tokens: torch.Tensor) -> torch.Tensor:
        return (main_tokens >= self.cfg.semantic_start_token_id) & (
            main_tokens <= self.cfg.semantic_end_token_id
        )

    def gguf_to_module_path(self) -> dict[str, str]:
        """Map every trainable-eligible GGUF linear tensor name to its PyTorch submodule path."""
        mapping: dict[str, str] = {}
        linear_parts = (
            "eh_proj",
            "attn_q",
            "attn_gate",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        )
        for i in range(self.cfg.shared_enrichment_layers):
            for part in linear_parts:
                mapping[f"ad.shared.{i}.{part}"] = f"shared_layers.{i}.{part}"
        for i in range(self.cfg.num_residual_layers):
            for part in linear_parts:
                mapping[f"ad.layer.{i}.{part}"] = f"residual_layers.{i}.{part}"
        return mapping

    def all_gguf_tensor_names(self) -> list[str]:
        """Exact list of all 231 `ad.*` tensors required from the GGUF file."""
        names = ["ad.codebook_embd"]
        layer_parts = (
            "embd",
            "enorm",
            "hnorm",
            "eh_proj",
            "final_norm",
            "attn_norm",
            "ffn_norm",
            "attn_q",
            "attn_gate",
            "attn_k",
            "attn_v",
            "attn_q_norm",
            "attn_k_norm",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        )
        for i in range(self.cfg.shared_enrichment_layers):
            for part in layer_parts:
                names.append(f"ad.shared.{i}.{part}")
        for i in range(self.cfg.num_residual_layers):
            for part in layer_parts:
                names.append(f"ad.layer.{i}.{part}")
        for i in range(self.cfg.num_residual_layers):
            names.append(f"ad.head.{i}")
        return names

    @classmethod
    @torch.no_grad()
    def from_gguf_with_reader(
        cls,
        gguf_path: str | Path,
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> tuple["GGUFAudioDecoder", GGUFReader]:
        """Load and dequantize ONLY `ad.*` (231 tensors) from a Drama 3 GGUF file."""
        reader = GGUFReader(gguf_path)
        cfg = GGUFAudioDecoderConfig.from_gguf(reader)
        model = cls(cfg, dtype=dtype, device=device)
        model._gguf_path = Path(gguf_path).resolve()

        needed = model.all_gguf_tensor_names()
        missing = [n for n in needed if n not in reader.tensors]
        if missing:
            raise ValueError(f"GGUF {gguf_path} missing audio decoder tensors: {missing[:5]}")

        tensors = reader.read_tensors_torch(needed, dtype=dtype, device=device)

        def _copy(dst: torch.Tensor, name: str) -> None:
            src = tensors[name]
            if tuple(dst.shape) != tuple(src.shape):
                raise ValueError(f"Shape mismatch for {name}: model {tuple(dst.shape)} != GGUF {tuple(src.shape)}")
            dst.copy_(src)

        _copy(model.codebook_embd.weight, "ad.codebook_embd")

        def _load_layer(layer: GGUFAudioDecoderLayer, prefix: str) -> None:
            _copy(layer.embd.weight, prefix + "embd")
            _copy(layer.enorm.weight, prefix + "enorm")
            _copy(layer.hnorm.weight, prefix + "hnorm")
            _copy(layer.eh_proj.weight, prefix + "eh_proj")
            _copy(layer.final_norm.weight, prefix + "final_norm")
            _copy(layer.attn_norm.weight, prefix + "attn_norm")
            _copy(layer.ffn_norm.weight, prefix + "ffn_norm")
            _copy(layer.attn_q.weight, prefix + "attn_q")
            _copy(layer.attn_gate.weight, prefix + "attn_gate")
            _copy(layer.attn_k.weight, prefix + "attn_k")
            _copy(layer.attn_v.weight, prefix + "attn_v")
            _copy(layer.attn_q_norm.weight, prefix + "attn_q_norm")
            _copy(layer.attn_k_norm.weight, prefix + "attn_k_norm")
            _copy(layer.attn_output.weight, prefix + "attn_output")
            _copy(layer.ffn_gate.weight, prefix + "ffn_gate")
            _copy(layer.ffn_up.weight, prefix + "ffn_up")
            _copy(layer.ffn_down.weight, prefix + "ffn_down")

        for i, layer in enumerate(model.shared_layers):
            _load_layer(layer, f"ad.shared.{i}.")
        for i, layer in enumerate(model.residual_layers):
            _load_layer(layer, f"ad.layer.{i}.")
        for i, head in enumerate(model.heads):
            _copy(head.weight, f"ad.head.{i}")

        for p in model.parameters():
            p.requires_grad = False
        return model, reader

    @classmethod
    @torch.no_grad()
    def from_gguf(
        cls,
        gguf_path: str | Path,
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> "GGUFAudioDecoder":
        model, _ = cls.from_gguf_with_reader(gguf_path, dtype=dtype, device=device)
        return model

    def compute_unseen(self, input_frames: torch.Tensor) -> torch.Tensor | None:
        """Compute summed embeddings of unseen codebooks `1 + seen .. codebooks - 1`.

        Matches `audio-decoder.cpp::rows`:
          for (int b = 1 + seen_; b < codebooks_; b++)
            id = (b - 1) * vocab_ + frames[i, 1 + b]
          unseen = sum_b(ad.codebook_embd[id]) * is_semantic(frames[i, 0])
        """
        cfg = self.cfg
        first_b = 1 + cfg.vq_backbone_codebooks
        if first_b >= cfg.num_codebooks:
            return None
        own_audio = self.is_semantic(input_frames[:, 0]).to(self.dtype).unsqueeze(-1)
        acc: torch.Tensor | None = None
        for b in range(first_b, cfg.num_codebooks):
            codes_b = input_frames[:, 1 + b].clamp(0, cfg.vocab_size - 1)
            ids = (b - 1) * cfg.vocab_size + codes_b
            emb = self.codebook_embd(ids)
            acc = emb if acc is None else (acc + emb)
        assert acc is not None
        return acc * own_audio

    def forward_sequence(
        self,
        backbone_hidden: torch.Tensor,
        input_frames: torch.Tensor,
        target_frames: torch.Tensor,
        *,
        return_layer_outputs: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
        """Teacher-forced forward matching `audio-decoder.cpp::build_prefill` + `ad.head.*`.

        backbone_hidden: [L, dim] detached cached hidden states from frozen GGUF backbone
        input_frames: [L, 1 + codebooks] int64 (own frames)
        target_frames: [L, 1 + codebooks] int64 (next frames)

        Returns:
          head_logits: list of 9 tensors, each [L, vocab_size] (float32)
          layer_outputs: optional list of 13 tensors, each [L, dim]
        """
        L = backbone_hidden.shape[0]
        device = self.device
        x = backbone_hidden.to(device=device, dtype=self.dtype)
        in_f = input_frames.to(device=device, dtype=torch.long)
        tgt_f = target_frames.to(device=device, dtype=torch.long)

        positions = torch.arange(L, device=device, dtype=torch.long)
        audio_mask = self.is_semantic(tgt_f[:, 0]).to(self.dtype).unsqueeze(-1)
        unseen = self.compute_unseen(in_f)

        layer_outputs: list[torch.Tensor] | None = [] if return_layer_outputs else None

        # Shared enrichment layers mix in next frame's code 0 (column 1).
        c0_next = tgt_f[:, 1]
        for idx, layer in enumerate(self.shared_layers):
            x = layer(x, c0_next, audio_mask, positions, unseen if idx == 0 else None)
            if layer_outputs is not None:
                layer_outputs.append(x)

        # Residual layers: layer k mixes in next frame's code k (column 1 + k)
        # and head k predicts next frame's code k + 1 (column 2 + k).
        head_logits: list[torch.Tensor] = []
        for k, (layer, head) in enumerate(zip(self.residual_layers, self.heads)):
            x = layer(x, tgt_f[:, 1 + k], audio_mask, positions, None)
            if layer_outputs is not None:
                layer_outputs.append(x)
            head_logits.append(_apply_proj(head, x, quantize_q8=self.q8_act_emulation).float())

        return head_logits, layer_outputs

    def forward(
        self,
        backbone_hidden: torch.Tensor,
        frames: torch.Tensor,
        *,
        return_layer_outputs: bool = False,
    ) -> GGUFAudioDecoderForwardOutput:
        """Forward over [L, dim] hidden states and [L + 1, 1 + codebooks] frames."""
        if frames.shape[0] != backbone_hidden.shape[0] + 1:
            raise ValueError(
                f"Expected frames.shape[0] == hidden.shape[0] + 1; "
                f"got frames={tuple(frames.shape)}, hidden={tuple(backbone_hidden.shape)}"
            )
        head_logits, layer_outs = self.forward_sequence(
            backbone_hidden,
            frames[:-1],
            frames[1:],
            return_layer_outputs=return_layer_outputs,
        )
        return GGUFAudioDecoderForwardOutput(
            layer_outputs=layer_outs or [],
            residual_logits=head_logits,
        )

    def compute_loss(
        self,
        backbone_hidden: torch.Tensor,
        input_frames: torch.Tensor,
        target_frames: torch.Tensor | None = None,
        codebook_loss_mask: torch.Tensor | None = None,
        *,
        codebook_loss_weight: float = 1.0,
    ) -> GGUFAudioDecoderLoss:
        """Compute official residual codebook cross-entropy loss over supervised audio frames."""
        if target_frames is None:
            frames = input_frames
            if frames.shape[0] != backbone_hidden.shape[0] + 1:
                raise ValueError(
                    f"Expected frames.shape[0] == hidden.shape[0] + 1; "
                    f"got frames={tuple(frames.shape)}, hidden={tuple(backbone_hidden.shape)}"
                )
            input_frames = frames[:-1]
            target_frames = frames[1:]
        if codebook_loss_mask is None:
            codebook_loss_mask = self.is_semantic(target_frames[:, 0])
        mask = codebook_loss_mask.to(device=self.device, dtype=torch.bool)
        n_cb = int(mask.sum().item())
        if n_cb == 0:
            raise ValueError("Example has zero supervised codebook frames")

        head_logits, _ = self.forward_sequence(backbone_hidden, input_frames, target_frames)
        tgt_f = target_frames.to(device=self.device, dtype=torch.long)

        cb_losses: list[torch.Tensor] = []
        per_cb_vals: list[float] = []
        for k, logits_k in enumerate(head_logits):
            sel_logits = logits_k[mask]  # [n_cb, 4096]
            sel_targets = tgt_f[mask, 2 + k]  # [n_cb]
            loss_k = F.cross_entropy(sel_logits, sel_targets, reduction="mean")
            cb_losses.append(loss_k)
            per_cb_vals.append(float(loss_k.detach().item()))

        cb_loss = torch.stack(cb_losses).mean()
        total_loss = cb_loss * float(codebook_loss_weight)
        return GGUFAudioDecoderLoss(
            total_loss=total_loss,
            codebook_loss=cb_loss,
            per_codebook_losses=per_cb_vals,
            codebook_tokens=n_cb,
        )


def _set_submodule(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent = root.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else root
    setattr(parent, parts[-1], new_module)


def discover_gguf_lora_targets(
    model: GGUFAudioDecoder,
    target_groups: list[str],
    target_modules_regex: list[str] | None = None,
) -> list[str]:
    """Return GGUF tensor names (e.g. `ad.shared.0.attn_q`) to receive LoRA."""
    allowed_suffixes: set[str] = set()
    for g in target_groups:
        if g in GGUF_TOWER_TARGET_SUFFIXES:
            allowed_suffixes.update(GGUF_TOWER_TARGET_SUFFIXES[g])
        elif g in ("backbone_attn", "backbone_shared_mlp"):
            # Explicitly refuse backbone groups in audio-decoder-only GGUF mode.
            raise ValueError(
                f"GGUF audio-decoder-only LoRA does not support backbone target group {g!r}. "
                "Use only 'tower_attn' and/or 'tower_mlp'."
            )
        else:
            raise ValueError(f"Unknown target group {g!r}")

    regexes = [re.compile(p) for p in (target_modules_regex or [])]
    gguf_map = model.gguf_to_module_path()
    matched: list[str] = []
    for gguf_name in gguf_map:
        suffix = gguf_name.rsplit(".", 1)[-1]
        if suffix in allowed_suffixes or any(r.search(gguf_name) for r in regexes):
            matched.append(gguf_name)
    if not matched:
        raise ValueError(
            f"GGUF audio-decoder LoRA matched 0 tensors for target_groups={target_groups!r}"
        )
    return matched


def inject_gguf_lora(
    model: GGUFAudioDecoder,
    *,
    rank: int,
    alpha: float,
    dropout: float = 0.0,
    target_groups: list[str] | None = None,
    target_modules_regex: list[str] | None = None,
) -> list[str]:
    """Attach LoRALinear to selected GGUF audio decoder matrices; freeze all base weights."""
    for p in model.parameters():
        p.requires_grad = False

    groups = target_groups if target_groups is not None else ["tower_attn", "tower_mlp"]
    gguf_targets = discover_gguf_lora_targets(model, groups, target_modules_regex)
    gguf_map = model.gguf_to_module_path()

    for gguf_name in gguf_targets:
        mod_path = gguf_map[gguf_name]
        existing = model.get_submodule(mod_path)
        if isinstance(existing, LoRALinear):
            raise ValueError(f"GGUF target {gguf_name!r} already has LoRALinear attached")
        wrapped = LoRALinear(existing, rank=rank, alpha=alpha, dropout=dropout)
        _set_submodule(model, mod_path, wrapped)

    for name, param in model.named_parameters():
        param.requires_grad = name.endswith(".lora_A") or name.endswith(".lora_B")
    return gguf_targets


inject_gguf_audio_decoder_lora = inject_gguf_lora


def remove_gguf_lora(model: GGUFAudioDecoder) -> list[str]:
    removed: list[str] = []
    for gguf_name, mod_path in model.gguf_to_module_path().items():
        mod = model.get_submodule(mod_path)
        if isinstance(mod, LoRALinear):
            _set_submodule(model, mod_path, mod.base_layer)
            removed.append(gguf_name)
    return removed


def iter_gguf_lora_modules(model: GGUFAudioDecoder) -> list[tuple[str, LoRALinear]]:
    out: list[tuple[str, LoRALinear]] = []
    for gguf_name, mod_path in model.gguf_to_module_path().items():
        mod = model.get_submodule(mod_path)
        if isinstance(mod, LoRALinear):
            out.append((gguf_name, mod))
    return out


def get_gguf_lora_parameters(model: GGUFAudioDecoder) -> list[nn.Parameter]:
    return [
        p
        for name, p in model.named_parameters()
        if (name.endswith(".lora_A") or name.endswith(".lora_B")) and p.requires_grad
    ]


def save_gguf_lora_adapter(
    model: GGUFAudioDecoder,
    output_dir: str | Path,
    *,
    gguf_reader: GGUFReader | None = None,
    base_gguf_path: str | Path | None = None,
    base_gguf_sha256: str | None = None,
    base_gguf_header_sha256: str | None = None,
    rank: int | None = None,
    alpha: float | None = None,
    dropout: float | None = None,
    target_groups: list[str] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Save GGUF audio-decoder LoRA weights (F32 safetensors) + strict identity metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    lora_modules = iter_gguf_lora_modules(model)
    if not lora_modules:
        raise ValueError("Cannot save GGUF LoRA adapter: no LoRALinear modules attached")

    if gguf_reader is None:
        resolved_path = base_gguf_path or getattr(model, "_gguf_path", None)
        if resolved_path is None:
            raise ValueError("save_gguf_lora_adapter requires gguf_reader or base_gguf_path")
        gguf_reader = GGUFReader(resolved_path)

    first_mod = lora_modules[0][1]
    eff_rank = int(rank if rank is not None else first_mod.rank)
    eff_alpha = float(alpha if alpha is not None else first_mod.alpha)
    eff_dropout = float(dropout if dropout is not None else 0.0)
    eff_groups = list(target_groups) if target_groups is not None else ["tower_attn", "tower_mlp"]
    eff_header_sha = base_gguf_header_sha256 or compute_gguf_header_fingerprint(gguf_reader.path)
    eff_base_sha = base_gguf_sha256 or resolve_gguf_base_sha256(gguf_reader.path)

    tensors: dict[str, torch.Tensor] = {}
    target_tensors: dict[str, dict[str, Any]] = {}
    for gguf_name, mod in lora_modules:
        info = gguf_reader.tensors[gguf_name]
        # Always store F32 contiguous so speech.cpp C++ loader reads directly without dtype conversion.
        tensors[f"{gguf_name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.float32).contiguous()
        tensors[f"{gguf_name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.float32).contiguous()
        target_tensors[gguf_name] = {
            "in_features": int(mod.in_features),
            "out_features": int(mod.out_features),
            "ggml_ne": [int(info.ne[0]), int(info.ne[1])],
            "base_type": info.type_name,
        }

    meta: dict[str, Any] = {
        "schema_version": GGUF_ADAPTER_SCHEMA_VERSION,
        "backend": "gguf_audio_decoder",
        "base_model_id": model.cfg.base_model_id,
        "base_revision": model.cfg.base_revision,
        "base_gguf_filename": gguf_reader.path.name,
        "base_gguf_bytes": int(gguf_reader.file_size),
        "base_gguf_sha256": eff_base_sha,
        "base_gguf_header_sha256": eff_header_sha,
        "codec_sha256": model.cfg.codec_sha256,
        "rank": eff_rank,
        "alpha": eff_alpha,
        "scale": eff_alpha / float(eff_rank),
        "dropout": eff_dropout,
        "target_groups": eff_groups,
        "target_tensors": target_tensors,
        "num_lora_modules": len(lora_modules),
        "trainable_params": sum(int(t.numel()) for t in tensors.values()),
    }
    if extra_metadata:
        meta["extra"] = extra_metadata

    weights_path = out / GGUF_ADAPTER_WEIGHTS_FILENAME
    meta_path = out / GGUF_ADAPTER_META_FILENAME
    tmp_w = weights_path.with_suffix(".safetensors.tmp")
    tmp_m = meta_path.with_suffix(".json.tmp")
    safetensors_save_file(tensors, str(tmp_w))
    tmp_m.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_w, weights_path)
    os.replace(tmp_m, meta_path)
    return out


def read_gguf_adapter_metadata(adapter_dir: str | Path) -> dict[str, Any]:
    meta_path = Path(adapter_dir) / GGUF_ADAPTER_META_FILENAME
    if not meta_path.is_file():
        raise AdapterCompatibilityError(f"GGUF adapter metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema_version") not in GGUF_ADAPTER_SUPPORTED_SCHEMAS:
        raise AdapterCompatibilityError(
            f"Unsupported GGUF adapter schema_version={meta.get('schema_version')!r}; "
            f"expected one of {GGUF_ADAPTER_SUPPORTED_SCHEMAS!r}"
        )
    if not isinstance(meta.get("target_tensors"), dict) or not meta["target_tensors"]:
        raise AdapterCompatibilityError("GGUF adapter metadata missing target_tensors")
    return meta


def verify_gguf_adapter_compatibility(
    adapter_dir: str | Path,
    gguf_reader: GGUFReader,
    *,
    verify_full_sha256: bool = False,
) -> dict[str, Any]:
    """Strictly check base hash, file size, codec_sha256, rank/alpha, and tensor shapes."""
    ad_dir = Path(adapter_dir)
    meta = read_gguf_adapter_metadata(ad_dir)
    weights_path = ad_dir / GGUF_ADAPTER_WEIGHTS_FILENAME
    if not weights_path.is_file():
        raise AdapterCompatibilityError(f"GGUF adapter weights not found: {weights_path}")

    cfg = GGUFAudioDecoderConfig.from_gguf(gguf_reader)
    if meta.get("codec_sha256") != cfg.codec_sha256:
        raise AdapterCompatibilityError(
            f"Codec SHA-256 mismatch: adapter={meta.get('codec_sha256')!r} != GGUF={cfg.codec_sha256!r}"
        )
    if int(meta.get("base_gguf_bytes", -1)) != int(gguf_reader.file_size):
        raise AdapterCompatibilityError(
            f"Base GGUF size mismatch: adapter={meta.get('base_gguf_bytes')} != GGUF={gguf_reader.file_size}"
        )
    actual_header_fp = compute_gguf_header_fingerprint(gguf_reader.path)
    if meta.get("base_gguf_header_sha256") != actual_header_fp:
        raise AdapterCompatibilityError(
            f"Base GGUF header fingerprint mismatch: adapter={meta.get('base_gguf_header_sha256')!r} "
            f"!= GGUF={actual_header_fp!r}"
        )
    if verify_full_sha256:
        actual_sha = compute_file_sha256(gguf_reader.path)
        if meta.get("base_gguf_sha256") != actual_sha:
            raise AdapterCompatibilityError(
                f"Base GGUF SHA-256 mismatch: adapter={meta.get('base_gguf_sha256')!r} != GGUF={actual_sha!r}"
            )

    rank = int(meta["rank"])
    alpha = float(meta["alpha"])
    if rank < 1 or alpha <= 0.0:
        raise AdapterCompatibilityError(f"Invalid rank={rank} or alpha={alpha}")

    allow_backbone = meta.get("schema_version") == GGUF_ADAPTER_SCHEMA_VERSION_V2
    target_tensors: dict[str, dict[str, Any]] = meta["target_tensors"]
    for gguf_name, spec in target_tensors.items():
        is_ad = gguf_name.startswith("ad.shared.") or gguf_name.startswith("ad.layer.")
        is_blk = allow_backbone and gguf_name.startswith("blk.") and (gguf_name.rsplit(".", 1)[-1] in GGUF_ALLOWED_BACKBONE_SUFFIXES)
        if not (is_ad or is_blk):
            raise AdapterCompatibilityError(
                f"Disallowed target tensor {gguf_name!r} for schema {meta.get('schema_version')!r}"
            )
        if gguf_name not in gguf_reader.tensors:
            raise AdapterCompatibilityError(f"Target tensor {gguf_name!r} missing in GGUF")
        info = gguf_reader.tensors[gguf_name]
        expected_ne = [int(spec["in_features"]), int(spec["out_features"])]
        if list(info.ne) != expected_ne:
            raise AdapterCompatibilityError(
                f"Tensor {gguf_name!r} shape mismatch: GGUF ne={list(info.ne)} != adapter {expected_ne}"
            )
    return meta


def load_gguf_lora_adapter(
    model: GGUFAudioDecoder,
    adapter_dir: str | Path,
    gguf_reader: GGUFReader | None = None,
    *,
    base_gguf_path: str | Path | None = None,
    strict: bool = True,
    verify_full_sha256: bool = False,
) -> dict[str, Any]:
    """Strictly verify and load a saved GGUF audio-decoder LoRA adapter onto `model`."""
    ad_dir = Path(adapter_dir)
    if gguf_reader is None:
        resolved_path = base_gguf_path or getattr(model, "_gguf_path", None)
        if resolved_path is None:
            raise ValueError("load_gguf_lora_adapter requires gguf_reader or base_gguf_path")
        gguf_reader = GGUFReader(resolved_path)
    meta = verify_gguf_adapter_compatibility(
        ad_dir, gguf_reader, verify_full_sha256=verify_full_sha256
    )
    remove_gguf_lora(model)

    rank = int(meta["rank"])
    alpha = float(meta["alpha"])
    dropout = float(meta.get("dropout", 0.0))
    target_tensors: dict[str, dict[str, Any]] = meta["target_tensors"]
    gguf_map = model.gguf_to_module_path()

    for p in model.parameters():
        p.requires_grad = False

    for gguf_name, spec in target_tensors.items():
        if gguf_name not in gguf_map:
            raise AdapterCompatibilityError(f"Unknown GGUF target tensor {gguf_name!r}")
        mod_path = gguf_map[gguf_name]
        base_mod = model.get_submodule(mod_path)
        if not isinstance(base_mod, nn.Linear):
            raise AdapterCompatibilityError(f"{mod_path} is not nn.Linear")
        if base_mod.in_features != int(spec["in_features"]) or base_mod.out_features != int(spec["out_features"]):
            raise AdapterCompatibilityError(
                f"{gguf_name} dims mismatch: model [{base_mod.in_features}, {base_mod.out_features}] "
                f"!= adapter [{spec['in_features']}, {spec['out_features']}]"
            )
        wrapped = LoRALinear(base_mod, rank=rank, alpha=alpha, dropout=dropout)
        _set_submodule(model, mod_path, wrapped)

    state = safetensors_load_file(str(ad_dir / GGUF_ADAPTER_WEIGHTS_FILENAME))
    expected_keys = {
        k for name in target_tensors for k in (f"{name}.lora_A", f"{name}.lora_B")
    }
    if set(state.keys()) != expected_keys:
        raise AdapterCompatibilityError(
            f"Adapter safetensors keys mismatch: missing={sorted(expected_keys - set(state))[:5]}, "
            f"extra={sorted(set(state) - expected_keys)[:5]}"
        )

    with torch.no_grad():
        for gguf_name in target_tensors:
            mod = model.get_submodule(gguf_map[gguf_name])
            assert isinstance(mod, LoRALinear)
            a_t = state[f"{gguf_name}.lora_A"]
            b_t = state[f"{gguf_name}.lora_B"]
            if tuple(a_t.shape) != tuple(mod.lora_A.shape) or tuple(b_t.shape) != tuple(mod.lora_B.shape):
                raise AdapterCompatibilityError(
                    f"LoRA tensor shape mismatch for {gguf_name}: "
                    f"A={tuple(a_t.shape)} vs {tuple(mod.lora_A.shape)}, "
                    f"B={tuple(b_t.shape)} vs {tuple(mod.lora_B.shape)}"
                )
            mod.lora_A.copy_(a_t.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.copy_(b_t.to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))

    for name, p in model.named_parameters():
        p.requires_grad = name.endswith(".lora_A") or name.endswith(".lora_B")
    meta["loaded_tensors"] = len(target_tensors)
    return meta


def merge_gguf_lora_to_new_file(
    base_gguf_path: str | Path,
    adapter_dir: str | Path,
    output_gguf_path: str | Path,
    *,
    verify_full_sha256: bool = False,
) -> dict[str, Any]:
    """Merge trained `ad.*` LoRA deltas into a NEW GGUF file (never overwrites base GGUF).

    Because every target `ad.*` matrix in Drama-35B-A3B-Japanese-v3-Q4_K.gguf is Q8_0,
    re-quantizing `W_dequant + scale * (B @ A)` back to Q8_0 preserves exact tensor byte
    sizes and file offsets, enabling safe streaming copy + in-place patch of the new file.
    """
    base_path = Path(base_gguf_path).resolve()
    out_path = Path(output_gguf_path).resolve()
    if out_path == base_path:
        raise ValueError("Refusing to overwrite base GGUF file; specify a distinct output_gguf_path.")

    reader = GGUFReader(base_path)
    meta = verify_gguf_adapter_compatibility(
        adapter_dir, reader, verify_full_sha256=verify_full_sha256
    )
    scale = float(meta["alpha"]) / float(meta["rank"])
    state = safetensors_load_file(str(Path(adapter_dir) / GGUF_ADAPTER_WEIGHTS_FILENAME))
    target_tensors: dict[str, dict[str, Any]] = meta["target_tensors"]

    # Prepare patched byte payloads for target tensors first (validating types & sizes).
    patches: list[tuple[int, bytes, str, float]] = []
    with base_path.open("rb") as f:
        for gguf_name in target_tensors:
            info = reader.tensors[gguf_name]
            if info.ggml_type != GGML_TYPE_Q8_0:
                raise ValueError(
                    f"merge_gguf_lora_to_new_file currently requires Q8_0 target tensors; "
                    f"{gguf_name} is {info.type_name}"
                )
            w_f32 = reader.read_tensor_f32(gguf_name, fp=f)  # [out, in]
            a_f32 = state[f"{gguf_name}.lora_A"].float().numpy()  # [r, in]
            b_f32 = state[f"{gguf_name}.lora_B"].float().numpy()  # [out, r]
            delta = (b_f32 @ a_f32) * np.float32(scale)
            merged = np.ascontiguousarray(w_f32 + delta, dtype=np.float32)
            max_delta = float(np.max(np.abs(delta)))
            packed = quantize_q8_0(merged)
            if len(packed) != info.nbytes:
                raise RuntimeError(
                    f"Re-quantized Q8_0 size mismatch for {gguf_name}: {len(packed)} != {info.nbytes}"
                )
            patches.append((reader.data_offset + info.offset, packed, gguf_name, max_delta))

    # Stream copy base GGUF to temporary file, then apply patches and atomically rename.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
    chunk_size = 16 * 1024 * 1024
    with base_path.open("rb") as src, tmp_out.open("wb") as dst:
        while True:
            buf = src.read(chunk_size)
            if not buf:
                break
            dst.write(buf)
    with tmp_out.open("r+b") as dst:
        for abs_offset, packed, _, _ in patches:
            dst.seek(abs_offset)
            dst.write(packed)
    os.replace(tmp_out, out_path)

    return {
        "base_gguf": str(base_path),
        "output_gguf": str(out_path),
        "adapter_dir": str(Path(adapter_dir).resolve()),
        "merged_tensors": len(patches),
        "max_abs_delta": max((p[3] for p in patches), default=0.0),
    }


def resolve_gguf_base_sha256(gguf_path: str | Path, *, force_compute: bool = False) -> str:
    """Return full SHA-256 of base GGUF (uses sibling SHA256SUMS.txt if present unless force_compute)."""
    if not force_compute:
        cached = read_sha256sums_entry(gguf_path)
        if cached is not None:
            return cached
    return compute_file_sha256(gguf_path)
