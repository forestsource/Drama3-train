"""Trainable PyTorch implementation of Drama 3's GGUF Qwen3.5-MoE Backbone (suffix or full) + Audio Decoder.

Matches `speech.cpp/src/common/qwen35-decoder.cpp`, `src/families/drama3/text-model.cpp`,
and `src/families/drama3/audio-decoder.cpp` op-for-op, enabling direct LoRA training on
`Drama-35B-A3B-Japanese-v3-Q4_K.gguf` (both backbone `blk.L.*` AND audio decoder `ad.*`)
within a single 32 GB GPU (e.g., RTX 5090) using:

  1. Prefix split (`split_layer`, e.g. 32 of 40): frozen layers `0..split_layer-1` run once
     in `drama3-train-bridge prepare-batch` (Vulkan GPU), caching `h_prefix` `[T, 2048]`.
     (When `split_layer == 40`, runs pure Audio-Decoder-Only mode; when `split_layer < 40`,
     trains BOTH suffix backbone layers `split_layer..39` AND all 13 audio decoder layers,
     optimizing BOTH `output` head semantic+EOS loss AND residual codebook 1..9 loss!)
  2. Packed Q4_K routed MoE experts (`[256, out, n_blocks, 144]` uint8 = 453 MB/layer)
     with custom `RematerializingQ4KMoEFunction` autograd that dequantizes micro-groups of
     active experts on the fly during forward & backward without saving dequantized weights.
  3. Selective activation checkpointing (`use_reentrant=False`) on mixer + shared expert
     (outside MoE, avoiding 3x MoE rematerialization) and non-inplace chunked Gated DeltaNet.
  4. 1-to-1 GGUF tensor LoRA names (`blk.<L>.{attn_*,ssm_*,ffn_*_shexp}` + `ad.{shared,layer}.*`)
     compatible with `speech.cpp` runtime `SPEECH_DRAMA3_LORA` AND non-destructive Q8_0 GGUF merge.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from drama3_lora.audio_decoder import (
    ADAPTER_META_FILENAME,
    DirectRMSNorm,
    GGUF_ADAPTER_SCHEMA_VERSION,
    GGUF_ADAPTER_WEIGHTS_FILENAME,
    GGUF_TOWER_TARGET_SUFFIXES,
    GGUFAudioDecoder,
    GGUFAudioDecoderConfig,
    _apply_proj,
    _set_submodule,
    resolve_gguf_base_sha256,
)
from drama3_lora.gguf_reader import (
    GGML_TYPE_Q4_K,
    GGUFReader,
    compute_file_sha256,
    compute_gguf_header_fingerprint,
    dequantize_q4_k_torch,
)
from drama3_lora.lora_base import AdapterCompatibilityError, LoRALinear

GGUF_LORA_V2_SCHEMA_VERSION = "drama3-gguf-lora-v2"

GGUF_BACKBONE_TARGET_SUFFIXES: dict[str, tuple[str, ...]] = {
    "backbone_attn": (
        "attn_q",
        "attn_gate",
        "attn_k",
        "attn_v",
        "attn_output",
        "ssm_in_qkv",
        "ssm_in_z",
        "ssm_out",
    ),
    "backbone_shared_mlp": (
        "ffn_gate_shexp",
        "ffn_up_shexp",
        "ffn_down_shexp",
    ),
}

ALL_ALLOWED_BACKBONE_SUFFIXES: frozenset[str] = frozenset(
    s for vals in GGUF_BACKBONE_TARGET_SUFFIXES.values() for s in vals
)
ALL_ALLOWED_TOWER_SUFFIXES: frozenset[str] = frozenset(
    s for vals in GGUF_TOWER_TARGET_SUFFIXES.values() for s in vals
)


@dataclass(frozen=True)
class GGUFBackboneConfig:
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    rms_norm_eps: float
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    eos_token_id: int
    semantic_start_token_id: int
    semantic_end_token_id: int
    output_head_vocab_size: int

    @classmethod
    def from_gguf(cls, reader: GGUFReader) -> "GGUFBackboneConfig":
        arch = reader.require_meta("general.architecture")
        if arch != "drama3":
            raise ValueError(f"Expected drama3 GGUF, got architecture={arch!r}")
        x = "drama3.text."
        eos = int(reader.require_meta("drama3.eos_token_id"))
        sem_start = int(reader.require_meta("drama3.semantic_start_token_id"))
        sem_end = int(reader.require_meta("drama3.semantic_end_token_id"))
        out_ids = reader.require_meta("drama3.output.token_ids")
        expected_ids = sorted([eos, *range(sem_start, sem_end + 1)])
        if list(out_ids) != expected_ids or expected_ids[0] != eos:
            raise ValueError(
                f"Unexpected drama3.output.token_ids layout: len={len(out_ids)}, first={out_ids[0] if out_ids else None}, eos={eos}"
            )
        return cls(
            hidden_size=int(reader.require_meta(x + "hidden_size")),
            num_hidden_layers=int(reader.require_meta(x + "num_hidden_layers")),
            layer_types=tuple(str(t) for t in reader.require_meta(x + "layer_types")),
            num_attention_heads=int(reader.require_meta(x + "num_attention_heads")),
            num_key_value_heads=int(reader.require_meta(x + "num_key_value_heads")),
            head_dim=int(reader.require_meta(x + "head_dim")),
            rotary_dim=int(reader.require_meta(x + "rotary_dim")),
            rope_theta=float(reader.require_meta(x + "rope_theta")),
            rms_norm_eps=float(reader.require_meta(x + "rms_norm_eps")),
            linear_num_key_heads=int(reader.require_meta(x + "linear_num_key_heads")),
            linear_num_value_heads=int(reader.require_meta(x + "linear_num_value_heads")),
            linear_key_head_dim=int(reader.require_meta(x + "linear_key_head_dim")),
            linear_value_head_dim=int(reader.require_meta(x + "linear_value_head_dim")),
            linear_conv_kernel_dim=int(reader.require_meta(x + "linear_conv_kernel_dim")),
            num_experts=int(reader.require_meta(x + "num_experts")),
            num_experts_per_tok=int(reader.require_meta(x + "num_experts_per_tok")),
            moe_intermediate_size=int(reader.require_meta(x + "moe_intermediate_size")),
            shared_expert_intermediate_size=int(reader.require_meta(x + "shared_expert_intermediate_size")),
            norm_topk_prob=bool(reader.require_meta(x + "norm_topk_prob")),
            eos_token_id=eos,
            semantic_start_token_id=sem_start,
            semantic_end_token_id=sem_end,
            output_head_vocab_size=len(out_ids),
        )


def _apply_neox_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    rotary_dim: int,
    rope_theta: float,
) -> torch.Tensor:
    """GGML_ROPE_TYPE_NEOX (split-half) partial RoPE in float32.

    x: [L, n_heads, head_dim], positions: [L]
    """
    half = rotary_dim // 2
    exponents = torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32)
    freqs = positions.float()[:, None] * (rope_theta ** (-exponents / float(rotary_dim)))
    cos = freqs.cos()[:, None, :]
    sin = freqs.sin()[:, None, :]
    x_rot = x[..., :rotary_dim].float()
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    rotated = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    if rotary_dim < x.shape[-1]:
        return torch.cat((rotated.to(x.dtype), x[..., rotary_dim:]), dim=-1)
    return rotated.to(x.dtype)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Non-inplace chunked Gated DeltaNet recurrence in float32 (safe for activation checkpointing).

    query, key, value: [L, H, D] (already repeat_interleaved to H=value_heads; query/key NOT yet l2normed)
    decay, beta: [L, H]
    returns: [L, H, D] in query.dtype
    """
    out_dtype = query.dtype
    length, heads, key_dim = key.shape
    value_dim = value.shape[-1]

    # [H, L, D] and [H, L]
    q = _l2norm(query.transpose(0, 1).float()) * (key_dim ** -0.5)
    k = _l2norm(key.transpose(0, 1).float())
    v = value.transpose(0, 1).float()
    b = beta.transpose(0, 1).float()
    g = decay.transpose(0, 1).float()

    pad = (chunk_size - length % chunk_size) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        b = F.pad(b, (0, pad))
        g = F.pad(g, (0, pad))
    n_chunks = (length + pad) // chunk_size

    v_beta = v * b.unsqueeze(-1)
    k_beta = k * b.unsqueeze(-1)

    q = q.reshape(heads, n_chunks, chunk_size, key_dim)
    k = k.reshape(heads, n_chunks, chunk_size, key_dim)
    k_beta = k_beta.reshape(heads, n_chunks, chunk_size, key_dim)
    v_beta = v_beta.reshape(heads, n_chunks, chunk_size, value_dim)
    g = g.reshape(heads, n_chunks, chunk_size)

    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cumulative = g.cumsum(dim=-1)
    pairwise = (
        (cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2))
        .masked_fill(upper, float("-inf"))
        .exp()
    )
    system = (k_beta @ k.transpose(-1, -2)) * pairwise
    intra = (q @ k.transpose(-1, -2)) * pairwise
    decayed_k_beta = k_beta * cumulative.exp().unsqueeze(-1)

    new_values = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    key_cum_decay = torch.linalg.solve_triangular(system, decayed_k_beta, upper=False, unitriangular=True)

    q_scaled = q * cumulative.exp().unsqueeze(-1)
    k_scaled = k * (cumulative[..., -1:] - cumulative).exp().unsqueeze(-1)
    chunk_decay = cumulative[..., -1].exp()[..., None, None]

    state = q.new_zeros(heads, key_dim, value_dim)
    chunk_outputs: list[torch.Tensor] = []
    for c_idx in range(n_chunks):
        corrected = new_values[:, c_idx] - key_cum_decay[:, c_idx] @ state
        out_c = q_scaled[:, c_idx] @ state + intra[:, c_idx] @ corrected
        chunk_outputs.append(out_c)
        state = state * chunk_decay[:, c_idx] + k_scaled[:, c_idx].transpose(-1, -2) @ corrected

    out = torch.stack(chunk_outputs, dim=1).reshape(heads, n_chunks * chunk_size, value_dim)[:, :length]
    return out.transpose(0, 1).contiguous().to(out_dtype)


def _build_group_scatter_indices(
    counts_list: list[int],
    g_start: int,
    g_end: int,
    device: torch.device,
) -> tuple[int, torch.Tensor]:
    """Return (max_m, flat_dst_indices) mapping compacted group tokens into [G, max_m] rows."""
    grp_counts = counts_list[g_start:g_end]
    max_m = max(grp_counts)
    dst: list[int] = []
    for li, c in enumerate(grp_counts):
        base = li * max_m
        dst.extend(range(base, base + c))
    return max_m, torch.tensor(dst, device=device, dtype=torch.long)


class RematerializingQ4KMoEFunction(torch.autograd.Function):
    """Memory-exact frozen Q4_K MoE autograd function with batched bmm per expert micro-group.

    Dequantizes active experts in micro-groups of `group_size` during forward & backward
    without storing any dequantized expert weights in autograd SavedVariables.
    Computes exact `grad_x` AND `grad_topk_weights` (routing weights gradient).
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        gate_q4k: torch.Tensor,
        up_q4k: torch.Tensor,
        down_q4k: torch.Tensor,
        group_size: int = 32,
    ) -> torch.Tensor:
        L, H = x.shape
        K = topk_ids.shape[1]
        compute_dtype = x.dtype
        dev = x.device

        flat_ids = topk_ids.reshape(-1)
        flat_toks = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(1).expand(L, K).reshape(-1)
        flat_weights = topk_weights.reshape(-1)

        sort_idx = torch.argsort(flat_ids)
        sorted_ids = flat_ids[sort_idx]
        sorted_toks = flat_toks[sort_idx]
        sorted_w = flat_weights[sort_idx]

        unique_e, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
        counts_list = counts.cpu().tolist()
        offsets = [0]
        for c in counts_list:
            offsets.append(offsets[-1] + c)

        out = torch.zeros((L, H), device=dev, dtype=torch.float32)

        n_active = len(counts_list)
        for g_start in range(0, n_active, group_size):
            g_end = min(n_active, g_start + group_size)
            G = g_end - g_start
            s_beg, s_end = offsets[g_start], offsets[g_end]
            tok_idx_grp = sorted_toks[s_beg:s_end]
            w_grp = sorted_w[s_beg:s_end].to(torch.float32)

            max_m, flat_dst = _build_group_scatter_indices(counts_list, g_start, g_end, dev)
            e_idx_dev = unique_e[g_start:g_end].to(gate_q4k.device)
            w_gate_grp = dequantize_q4_k_torch(
                gate_q4k.index_select(0, e_idx_dev).to(dev, non_blocking=True),
                out_dtype=compute_dtype,
            )  # [G, I, H]
            w_up_grp = dequantize_q4_k_torch(
                up_q4k.index_select(0, e_idx_dev).to(dev, non_blocking=True),
                out_dtype=compute_dtype,
            )  # [G, I, H]
            w_down_grp = dequantize_q4_k_torch(
                down_q4k.index_select(0, e_idx_dev).to(dev, non_blocking=True),
                out_dtype=compute_dtype,
            )  # [G, H, I]

            x_pad = torch.zeros((G * max_m, H), device=dev, dtype=compute_dtype)
            x_pad.index_copy_(0, flat_dst, x.index_select(0, tok_idx_grp))
            x_pad_3d = x_pad.view(G, max_m, H)

            g_out = torch.bmm(x_pad_3d, w_gate_grp.transpose(1, 2))
            u_out = torch.bmm(x_pad_3d, w_up_grp.transpose(1, 2))
            h_act = (F.silu(g_out.float()) * u_out.float()).to(compute_dtype)
            y_pad = torch.bmm(h_act, w_down_grp.transpose(1, 2)).reshape(G * max_m, H)
            y_sel = y_pad.index_select(0, flat_dst).float() * w_grp.unsqueeze(-1)
            out.index_add_(0, tok_idx_grp, y_sel)

            del w_gate_grp, w_up_grp, w_down_grp, x_pad, g_out, u_out, h_act, y_pad

        ctx.save_for_backward(x, topk_ids, topk_weights)
        ctx.gate_q4k = gate_q4k
        ctx.up_q4k = up_q4k
        ctx.down_q4k = down_q4k
        ctx.group_size = group_size
        return out.to(compute_dtype)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        x, topk_ids, topk_weights = ctx.saved_tensors
        gate_q4k = ctx.gate_q4k
        up_q4k = ctx.up_q4k
        down_q4k = ctx.down_q4k
        group_size = ctx.group_size

        L, H = x.shape
        K = topk_ids.shape[1]
        compute_dtype = x.dtype
        dev = x.device

        flat_ids = topk_ids.reshape(-1)
        flat_toks = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(1).expand(L, K).reshape(-1)
        flat_slots = torch.arange(L * K, device=dev, dtype=torch.long)
        flat_weights = topk_weights.reshape(-1)

        sort_idx = torch.argsort(flat_ids)
        sorted_ids = flat_ids[sort_idx]
        sorted_toks = flat_toks[sort_idx]
        sorted_slots = flat_slots[sort_idx]
        sorted_w = flat_weights[sort_idx]

        unique_e, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
        counts_list = counts.cpu().tolist()
        offsets = [0]
        for c in counts_list:
            offsets.append(offsets[-1] + c)

        grad_x = torch.zeros((L, H), device=dev, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        grad_w_flat = (
            torch.zeros((L * K,), device=dev, dtype=torch.float32) if ctx.needs_input_grad[2] else None
        )

        n_active = len(counts_list)
        for g_start in range(0, n_active, group_size):
            g_end = min(n_active, g_start + group_size)
            G = g_end - g_start
            s_beg, s_end = offsets[g_start], offsets[g_end]
            tok_idx_grp = sorted_toks[s_beg:s_end]
            slot_idx_grp = sorted_slots[s_beg:s_end]
            w_grp = sorted_w[s_beg:s_end].to(torch.float32)

            max_m, flat_dst = _build_group_scatter_indices(counts_list, g_start, g_end, dev)
            e_idx_dev = unique_e[g_start:g_end].to(gate_q4k.device)
            w_gate_grp = dequantize_q4_k_torch(
                gate_q4k.index_select(0, e_idx_dev).to(dev, non_blocking=True),
                out_dtype=compute_dtype,
            )
            w_up_grp = dequantize_q4_k_torch(
                up_q4k.index_select(0, e_idx_dev).to(dev, non_blocking=True),
                out_dtype=compute_dtype,
            )
            w_down_grp = dequantize_q4_k_torch(
                down_q4k.index_select(0, e_idx_dev).to(dev, non_blocking=True),
                out_dtype=compute_dtype,
            )

            x_pad = torch.zeros((G * max_m, H), device=dev, dtype=compute_dtype)
            x_pad.index_copy_(0, flat_dst, x.index_select(0, tok_idx_grp))
            x_pad_3d = x_pad.view(G, max_m, H)

            g_pre = torch.bmm(x_pad_3d, w_gate_grp.transpose(1, 2)).float()
            u_pre = torch.bmm(x_pad_3d, w_up_grp.transpose(1, 2)).float()
            sig_g = torch.sigmoid(g_pre)
            silu_g = g_pre * sig_g
            h_act = (silu_g * u_pre).to(compute_dtype)

            go_sel = grad_out.index_select(0, tok_idx_grp).float()

            if grad_w_flat is not None:
                y_pad = torch.bmm(h_act, w_down_grp.transpose(1, 2)).reshape(G * max_m, H)
                y_sel = y_pad.index_select(0, flat_dst).float()
                gw_e = (go_sel * y_sel).sum(dim=-1)
                grad_w_flat.index_put_((slot_idx_grp,), gw_e)
                del y_pad

            if grad_x is not None:
                g_exp_pad = torch.zeros((G * max_m, H), device=dev, dtype=compute_dtype)
                g_exp_pad.index_copy_(0, flat_dst, (go_sel * w_grp.unsqueeze(-1)).to(compute_dtype))
                g_h = torch.bmm(g_exp_pad.view(G, max_m, H), w_down_grp).float()
                silu_prime = sig_g * (1.0 + g_pre * (1.0 - sig_g))
                g_gate = (g_h * u_pre * silu_prime).to(compute_dtype)
                g_up = (g_h * silu_g).to(compute_dtype)
                gx_pad = (
                    torch.bmm(g_gate, w_gate_grp).float() + torch.bmm(g_up, w_up_grp).float()
                ).reshape(G * max_m, H)
                grad_x.index_add_(0, tok_idx_grp, gx_pad.index_select(0, flat_dst))
                del g_exp_pad, g_h, g_gate, g_up, gx_pad

            del w_gate_grp, w_up_grp, w_down_grp, x_pad, g_pre, u_pre, sig_g, silu_g, h_act

        out_gx = grad_x.to(compute_dtype) if grad_x is not None else None
        out_gw = grad_w_flat.reshape(L, K).to(topk_weights.dtype) if grad_w_flat is not None else None
        return out_gx, None, out_gw, None, None, None, None


class GGUFBackboneLayer(nn.Module):
    """Single Drama 3 Qwen3.5-MoE backbone layer matching `qwen35-decoder.cpp` op-for-op."""

    def __init__(
        self,
        cfg: GGUFBackboneConfig,
        layer_idx: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
        expert_device: torch.device | None = None,
        moe_group_size: int = 32,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.layer_type = cfg.layer_types[layer_idx]
        self.gguf_prefix = f"blk.{layer_idx}."
        self.moe_group_size = int(moe_group_size)
        self.gradient_checkpointing: bool = False
        self.q8_act_emulation: bool = False

        h = cfg.hidden_size
        self.attn_norm = DirectRMSNorm(h, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.post_attn_norm = DirectRMSNorm(h, cfg.rms_norm_eps, dtype=dtype, device=device)

        if self.layer_type == "full_attention":
            q_dim = cfg.num_attention_heads * cfg.head_dim
            kv_dim = cfg.num_key_value_heads * cfg.head_dim
            self.attn_q = nn.Linear(h, q_dim, bias=False, dtype=dtype, device=device)
            self.attn_gate = nn.Linear(h, q_dim, bias=False, dtype=dtype, device=device)
            self.attn_k = nn.Linear(h, kv_dim, bias=False, dtype=dtype, device=device)
            self.attn_v = nn.Linear(h, kv_dim, bias=False, dtype=dtype, device=device)
            self.attn_q_norm = DirectRMSNorm(cfg.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
            self.attn_k_norm = DirectRMSNorm(cfg.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
            self.attn_output = nn.Linear(q_dim, h, bias=False, dtype=dtype, device=device)
        elif self.layer_type == "linear_attention":
            conv_ch = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
            v_dim_total = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            self.ssm_in_qkv = nn.Linear(h, conv_ch, bias=False, dtype=dtype, device=device)
            self.ssm_in_z = nn.Linear(h, v_dim_total, bias=False, dtype=dtype, device=device)
            self.ssm_in_b = nn.Linear(h, cfg.linear_num_value_heads, bias=False, dtype=torch.float32, device=device)
            self.ssm_in_a = nn.Linear(h, cfg.linear_num_value_heads, bias=False, dtype=torch.float32, device=device)
            self.ssm_conv1d = nn.Parameter(
                torch.zeros(conv_ch, cfg.linear_conv_kernel_dim, dtype=torch.float32, device=device),
                requires_grad=False,
            )
            self.ssm_dt_bias = nn.Parameter(
                torch.zeros(cfg.linear_num_value_heads, dtype=torch.float32, device=device),
                requires_grad=False,
            )
            self.ssm_a_log = nn.Parameter(
                torch.zeros(cfg.linear_num_value_heads, dtype=torch.float32, device=device),
                requires_grad=False,
            )
            self.ssm_norm = DirectRMSNorm(cfg.linear_value_head_dim, cfg.rms_norm_eps, dtype=torch.float32, device=device)
            self.ssm_out = nn.Linear(v_dim_total, h, bias=False, dtype=dtype, device=device)
        else:
            raise ValueError(f"Unsupported layer_type {self.layer_type!r} at layer {layer_idx}")

        # Router + shared expert (non-expert FFN parts)
        self.ffn_gate_inp = nn.Linear(h, cfg.num_experts, bias=False, dtype=torch.float32, device=device)
        self.ffn_gate_inp_shexp = nn.Linear(h, 1, bias=False, dtype=torch.float32, device=device)
        self.ffn_gate_shexp = nn.Linear(h, cfg.shared_expert_intermediate_size, bias=False, dtype=dtype, device=device)
        self.ffn_up_shexp = nn.Linear(h, cfg.shared_expert_intermediate_size, bias=False, dtype=dtype, device=device)
        self.ffn_down_shexp = nn.Linear(cfg.shared_expert_intermediate_size, h, bias=False, dtype=dtype, device=device)

        # Packed Q4_K routed experts (stored as non-parameter buffers)
        exp_dev = expert_device or device
        self.register_buffer(
            "ffn_gate_exps_q4k",
            torch.empty(cfg.num_experts, cfg.moe_intermediate_size, h // 256, 144, dtype=torch.uint8, device=exp_dev),
            persistent=False,
        )
        self.register_buffer(
            "ffn_up_exps_q4k",
            torch.empty(cfg.num_experts, cfg.moe_intermediate_size, h // 256, 144, dtype=torch.uint8, device=exp_dev),
            persistent=False,
        )
        self.register_buffer(
            "ffn_down_exps_q4k",
            torch.empty(cfg.num_experts, h, cfg.moe_intermediate_size // 256, 144, dtype=torch.uint8, device=exp_dev),
            persistent=False,
        )
        # Optional dense expert fallback (used only in tiny synthetic unit tests where experts aren't Q4_K)
        self._dense_exps: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def _mixer_forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        L = x.shape[0]
        h = self.attn_norm(x)
        q8 = self.q8_act_emulation

        if self.layer_type == "full_attention":
            q = _apply_proj(self.attn_q, h, quantize_q8=q8).view(L, cfg.num_attention_heads, cfg.head_dim)
            k = _apply_proj(self.attn_k, h, quantize_q8=q8).view(L, cfg.num_key_value_heads, cfg.head_dim)
            v = _apply_proj(self.attn_v, h, quantize_q8=q8).view(L, cfg.num_key_value_heads, cfg.head_dim)
            gate = torch.sigmoid(_apply_proj(self.attn_gate, h, quantize_q8=q8))

            q = _apply_neox_rope(self.attn_q_norm(q), positions, cfg.rotary_dim, cfg.rope_theta)
            k = _apply_neox_rope(self.attn_k_norm(k), positions, cfg.rotary_dim, cfg.rope_theta)

            q_t = q.transpose(0, 1).unsqueeze(0)
            k_t = k.transpose(0, 1).unsqueeze(0)
            v_t = v.transpose(0, 1).unsqueeze(0)
            if cfg.num_attention_heads != cfg.num_key_value_heads:
                rep = cfg.num_attention_heads // cfg.num_key_value_heads
                k_t = k_t.repeat_interleave(rep, dim=1)
                v_t = v_t.repeat_interleave(rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(L, cfg.num_attention_heads * cfg.head_dim)
            return _apply_proj(self.attn_output, attn_out * gate, quantize_q8=q8)

        # linear_attention (Gated DeltaNet)
        qkv = _apply_proj(self.ssm_in_qkv, h, quantize_q8=q8)  # [L, conv_ch]
        qkv_f32 = qkv.float().transpose(0, 1).unsqueeze(0)  # [1, conv_ch, L]
        qkv_pad = F.pad(qkv_f32, (cfg.linear_conv_kernel_dim - 1, 0))
        conv_out = F.conv1d(qkv_pad, self.ssm_conv1d.unsqueeze(1), groups=qkv_f32.shape[1])
        mixed = F.silu(conv_out.squeeze(0).transpose(0, 1))  # [L, conv_ch]

        keys_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        q = mixed[:, :keys_dim].view(L, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
        k = mixed[:, keys_dim : 2 * keys_dim].view(L, cfg.linear_num_key_heads, cfg.linear_key_head_dim)
        v = mixed[:, 2 * keys_dim :].view(L, cfg.linear_num_value_heads, cfg.linear_value_head_dim)

        groups = cfg.linear_num_value_heads // cfg.linear_num_key_heads
        if groups > 1:
            q = q.repeat_interleave(groups, dim=1)
            k = k.repeat_interleave(groups, dim=1)

        h_f32 = h.float()
        beta = torch.sigmoid(self.ssm_in_b(h_f32))
        a = F.softplus(self.ssm_in_a(h_f32) + self.ssm_dt_bias)
        decay = -torch.exp(self.ssm_a_log) * a

        core = _chunk_gated_delta_rule(q, k, v, decay, beta, chunk_size=64)  # [L, nv, dv] float32
        z = _apply_proj(self.ssm_in_z, h, quantize_q8=q8).float().view(
            L, cfg.linear_num_value_heads, cfg.linear_value_head_dim
        )
        core = self.ssm_norm(core) * F.silu(z)
        core_flat = core.reshape(L, cfg.linear_num_value_heads * cfg.linear_value_head_dim).to(x.dtype)
        return _apply_proj(self.ssm_out, core_flat, quantize_q8=q8)

    def _shared_expert_forward(self, normed: torch.Tensor) -> torch.Tensor:
        q8 = self.q8_act_emulation
        g = F.silu(_apply_proj(self.ffn_gate_shexp, normed, quantize_q8=q8))
        u = _apply_proj(self.ffn_up_shexp, normed, quantize_q8=q8)
        # ffn_down_shexp uses mul_mat_f32_activations in qwen35-decoder.cpp
        shared = _apply_proj(self.ffn_down_shexp, g * u, quantize_q8=False)
        gate_s = torch.sigmoid(self.ffn_gate_inp_shexp(normed.float())).to(shared.dtype)
        return shared * gate_s

    def _routed_experts_forward(self, normed: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        router_logits = self.ffn_gate_inp(normed.float())  # [L, E]
        probs = F.softmax(router_logits, dim=-1)
        topk_weights, topk_ids = torch.topk(probs, k=cfg.num_experts_per_tok, dim=-1, sorted=True)
        if cfg.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        if self._dense_exps is not None:
            w_gate, w_up, w_down = self._dense_exps
            L, H = normed.shape
            out = torch.zeros((L, H), device=normed.device, dtype=torch.float32)
            for k_i in range(cfg.num_experts_per_tok):
                e_ids = topk_ids[:, k_i]
                w_k = topk_weights[:, k_i].unsqueeze(-1)
                for tok_i in range(L):
                    e = int(e_ids[tok_i].item())
                    xe = normed[tok_i : tok_i + 1]
                    ye = F.linear(F.silu(F.linear(xe, w_gate[e])) * F.linear(xe, w_up[e]), w_down[e]).float()
                    out[tok_i : tok_i + 1] += ye * w_k[tok_i : tok_i + 1]
            return out.to(normed.dtype)

        return RematerializingQ4KMoEFunction.apply(
            normed,
            topk_ids,
            topk_weights,
            self.ffn_gate_exps_q4k,
            self.ffn_up_exps_q4k,
            self.ffn_down_exps_q4k,
            self.moe_group_size,
        )

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            mixer_out = torch_checkpoint(self._mixer_forward, x, positions, use_reentrant=False)
        else:
            mixer_out = self._mixer_forward(x, positions)
        x = x + mixer_out

        normed = self.post_attn_norm(x)
        routed_out = self._routed_experts_forward(normed)
        if self.gradient_checkpointing and self.training:
            shared_out = torch_checkpoint(self._shared_expert_forward, normed, use_reentrant=False)
        else:
            shared_out = self._shared_expert_forward(normed)
        return x + routed_out + shared_out


@dataclass
class GGUFDrama3Loss:
    total_loss: torch.Tensor
    semantic_loss: torch.Tensor
    codebook_loss: torch.Tensor
    per_codebook_losses: list[float]
    semantic_tokens: int
    codebook_tokens: int

    @property
    def loss(self) -> torch.Tensor:
        return self.total_loss

    @property
    def audio_tokens(self) -> int:
        return self.codebook_tokens


@dataclass
class GGUFDrama3ForwardOutput:
    hidden_final: torch.Tensor
    main_logits: torch.Tensor | None
    layer_outputs: list[torch.Tensor]
    residual_logits: list[torch.Tensor]


class GGUFDrama3Model(nn.Module):
    """Combined Drama 3 GGUF Suffix-Backbone (blk.<split_layer>..39 + output) + 13-layer Audio Decoder.

    When `split_layer == 40`, no backbone layers are loaded and this model operates in pure
    Audio-Decoder-Only mode. When `0 <= split_layer < 40` (recommended: `split_layer = 32`,
    last 8 backbone layers), BOTH the suffix backbone (optimizing codebook-0 semantic tokens
    + EOS via `output` [4097, 2048]) AND all 13 audio decoder layers (optimizing residual
    codebooks 1..9) are trained end-to-end with LoRA.
    """

    def __init__(
        self,
        backbone_cfg: GGUFBackboneConfig,
        audio_cfg: GGUFAudioDecoderConfig,
        *,
        split_layer: int = 32,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
        expert_device: str | torch.device | None = None,
        moe_group_size: int = 32,
    ) -> None:
        super().__init__()
        if split_layer < 0 or split_layer > backbone_cfg.num_hidden_layers:
            raise ValueError(
                f"split_layer={split_layer} out of range [0, {backbone_cfg.num_hidden_layers}]"
            )
        self.backbone_cfg = backbone_cfg
        self.cfg = audio_cfg
        self.split_layer = int(split_layer)
        self.q8_act_emulation: bool = False
        dev = torch.device(device)
        exp_dev = torch.device(expert_device) if expert_device is not None else dev

        self.backbone_layers = nn.ModuleList(
            GGUFBackboneLayer(
                backbone_cfg,
                layer_idx,
                dtype=dtype,
                device=dev,
                expert_device=exp_dev,
                moe_group_size=moe_group_size,
            )
            for layer_idx in range(self.split_layer, backbone_cfg.num_hidden_layers)
        )
        if self.has_backbone:
            self.output_norm: DirectRMSNorm | None = DirectRMSNorm(
                backbone_cfg.hidden_size, backbone_cfg.rms_norm_eps, dtype=dtype, device=dev
            )
            self.output_head: nn.Linear | None = nn.Linear(
                backbone_cfg.hidden_size,
                backbone_cfg.output_head_vocab_size,
                bias=False,
                dtype=dtype,
                device=dev,
            )
        else:
            self.output_norm = None
            self.output_head = None

        self.audio_decoder = GGUFAudioDecoder(audio_cfg, dtype=dtype, device=dev)

        for p in self.parameters():
            p.requires_grad = False

    @property
    def has_backbone(self) -> bool:
        return self.split_layer < self.backbone_cfg.num_hidden_layers

    @property
    def device(self) -> torch.device:
        return self.audio_decoder.device

    @property
    def dtype(self) -> torch.dtype:
        return self.audio_decoder.dtype

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        for layer in self.backbone_layers:
            layer.gradient_checkpointing = bool(enabled)

    def set_q8_activation_emulation(self, enabled: bool) -> None:
        self.q8_act_emulation = bool(enabled)
        for layer in self.backbone_layers:
            layer.q8_act_emulation = bool(enabled)
        self.audio_decoder.set_q8_activation_emulation(enabled)

    def gguf_to_module_path(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for idx, layer in enumerate(self.backbone_layers):
            l_id = layer.layer_idx
            if layer.layer_type == "full_attention":
                parts = ("attn_q", "attn_gate", "attn_k", "attn_v", "attn_output")
            else:
                parts = ("ssm_in_qkv", "ssm_in_z", "ssm_out")
            for part in parts:
                mapping[f"blk.{l_id}.{part}"] = f"backbone_layers.{idx}.{part}"
            for part in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                mapping[f"blk.{l_id}.{part}"] = f"backbone_layers.{idx}.{part}"
        for gguf_name, ad_path in self.audio_decoder.gguf_to_module_path().items():
            mapping[gguf_name] = f"audio_decoder.{ad_path}"
        return mapping

    @classmethod
    @torch.no_grad()
    def from_gguf_with_reader(
        cls,
        gguf_path: str | Path,
        *,
        split_layer: int = 32,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
        expert_device: str | torch.device | None = None,
        moe_group_size: int = 32,
    ) -> tuple["GGUFDrama3Model", GGUFReader]:
        reader = GGUFReader(gguf_path)
        b_cfg = GGUFBackboneConfig.from_gguf(reader)
        a_cfg = GGUFAudioDecoderConfig.from_gguf(reader)
        model = cls(
            b_cfg,
            a_cfg,
            split_layer=split_layer,
            dtype=dtype,
            device=device,
            expert_device=expert_device,
            moe_group_size=moe_group_size,
        )
        model._gguf_path = Path(gguf_path).resolve()
        dev = torch.device(device)
        exp_dev = torch.device(expert_device) if expert_device is not None else dev

        def _copy(dst: torch.Tensor, name: str, fp: Any) -> None:
            arr = reader.read_tensor_f32(name, fp=fp)
            src = torch.from_numpy(np.array(arr, copy=True)).to(device=dst.device, dtype=dst.dtype)
            if tuple(dst.shape) != tuple(src.shape):
                raise ValueError(f"Shape mismatch for {name}: model {tuple(dst.shape)} != GGUF {tuple(src.shape)}")
            dst.copy_(src)

        with reader.path.open("rb") as fp:
            # Load suffix backbone layers
            for layer in model.backbone_layers:
                p = layer.gguf_prefix
                _copy(layer.attn_norm.weight, p + "attn_norm", fp)
                _copy(layer.post_attn_norm.weight, p + "post_attn_norm", fp)
                if layer.layer_type == "full_attention":
                    _copy(layer.attn_q.weight, p + "attn_q", fp)
                    _copy(layer.attn_gate.weight, p + "attn_gate", fp)
                    _copy(layer.attn_k.weight, p + "attn_k", fp)
                    _copy(layer.attn_v.weight, p + "attn_v", fp)
                    _copy(layer.attn_q_norm.weight, p + "attn_q_norm", fp)
                    _copy(layer.attn_k_norm.weight, p + "attn_k_norm", fp)
                    _copy(layer.attn_output.weight, p + "attn_output", fp)
                else:
                    _copy(layer.ssm_in_qkv.weight, p + "ssm_in_qkv", fp)
                    _copy(layer.ssm_in_z.weight, p + "ssm_in_z", fp)
                    _copy(layer.ssm_in_b.weight, p + "ssm_in_b", fp)
                    _copy(layer.ssm_in_a.weight, p + "ssm_in_a", fp)
                    _copy(layer.ssm_conv1d, p + "ssm_conv1d", fp)
                    _copy(layer.ssm_dt_bias, p + "ssm_dt_bias", fp)
                    _copy(layer.ssm_a_log, p + "ssm_a_log", fp)
                    _copy(layer.ssm_norm.weight, p + "ssm_norm", fp)
                    _copy(layer.ssm_out.weight, p + "ssm_out", fp)
                _copy(layer.ffn_gate_inp.weight, p + "ffn_gate_inp", fp)
                _copy(layer.ffn_gate_inp_shexp.weight, p + "ffn_gate_inp_shexp", fp)
                _copy(layer.ffn_gate_shexp.weight, p + "ffn_gate_shexp", fp)
                _copy(layer.ffn_up_shexp.weight, p + "ffn_up_shexp", fp)
                _copy(layer.ffn_down_shexp.weight, p + "ffn_down_shexp", fp)

                # Routed experts: keep packed Q4_K on exp_dev if stored as Q4_K, else dense fallback.
                info_g = reader.tensors[p + "ffn_gate_exps"]
                if info_g.ggml_type == GGML_TYPE_Q4_K:
                    layer.ffn_gate_exps_q4k.copy_(
                        reader.read_tensor_q4_k_packed(p + "ffn_gate_exps", device=exp_dev, fp=fp)
                    )
                    layer.ffn_up_exps_q4k.copy_(
                        reader.read_tensor_q4_k_packed(p + "ffn_up_exps", device=exp_dev, fp=fp)
                    )
                    layer.ffn_down_exps_q4k.copy_(
                        reader.read_tensor_q4_k_packed(p + "ffn_down_exps", device=exp_dev, fp=fp)
                    )
                else:
                    wg = torch.from_numpy(np.array(reader.read_tensor_f32(p + "ffn_gate_exps", fp=fp), copy=True)).to(
                        device=dev, dtype=dtype
                    )
                    wu = torch.from_numpy(np.array(reader.read_tensor_f32(p + "ffn_up_exps", fp=fp), copy=True)).to(
                        device=dev, dtype=dtype
                    )
                    wd = torch.from_numpy(np.array(reader.read_tensor_f32(p + "ffn_down_exps", fp=fp), copy=True)).to(
                        device=dev, dtype=dtype
                    )
                    layer._dense_exps = (wg, wu, wd)

            if model.output_norm is not None and model.output_head is not None:
                _copy(model.output_norm.weight, "output_norm", fp)
                _copy(model.output_head.weight, "output", fp)

            # Load 13-layer audio decoder
            ad = model.audio_decoder
            ad._gguf_path = model._gguf_path
            _copy(ad.codebook_embd.weight, "ad.codebook_embd", fp)

            def _load_ad_layer(ad_layer: Any, prefix: str) -> None:
                for attr, suffix in (
                    ("embd.weight", "embd"),
                    ("enorm.weight", "enorm"),
                    ("hnorm.weight", "hnorm"),
                    ("eh_proj.weight", "eh_proj"),
                    ("final_norm.weight", "final_norm"),
                    ("attn_norm.weight", "attn_norm"),
                    ("ffn_norm.weight", "ffn_norm"),
                    ("attn_q.weight", "attn_q"),
                    ("attn_gate.weight", "attn_gate"),
                    ("attn_k.weight", "attn_k"),
                    ("attn_v.weight", "attn_v"),
                    ("attn_q_norm.weight", "attn_q_norm"),
                    ("attn_k_norm.weight", "attn_k_norm"),
                    ("attn_output.weight", "attn_output"),
                    ("ffn_gate.weight", "ffn_gate"),
                    ("ffn_up.weight", "ffn_up"),
                    ("ffn_down.weight", "ffn_down"),
                ):
                    sub_mod_name, param_name = attr.split(".")
                    dst = getattr(getattr(ad_layer, sub_mod_name), param_name)
                    _copy(dst, prefix + suffix, fp)

            for i, ad_l in enumerate(ad.shared_layers):
                _load_ad_layer(ad_l, f"ad.shared.{i}.")
            for i, ad_l in enumerate(ad.residual_layers):
                _load_ad_layer(ad_l, f"ad.layer.{i}.")
            for i, head in enumerate(ad.heads):
                _copy(head.weight, f"ad.head.{i}", fp)

        for p in model.parameters():
            p.requires_grad = False
        return model, reader

    @classmethod
    @torch.no_grad()
    def from_gguf(
        cls,
        gguf_path: str | Path,
        *,
        split_layer: int = 32,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
        expert_device: str | torch.device | None = None,
        moe_group_size: int = 32,
    ) -> "GGUFDrama3Model":
        model, _ = cls.from_gguf_with_reader(
            gguf_path,
            split_layer=split_layer,
            dtype=dtype,
            device=device,
            expert_device=expert_device,
            moe_group_size=moe_group_size,
        )
        return model

    def forward_backbone(self, h_prefix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run suffix backbone layers `split_layer..39` + `output_norm` + `output` head.

        h_prefix: [L, hidden_size]
        returns: (h_final [L, hidden_size], main_logits [L, 4097] float32 or None if split_layer==40)
        """
        x = h_prefix.to(device=self.device, dtype=self.dtype)
        if not self.has_backbone:
            return x, None
        L = x.shape[0]
        positions = torch.arange(L, device=self.device, dtype=torch.long)
        for layer in self.backbone_layers:
            x = layer(x, positions)
        assert self.output_norm is not None and self.output_head is not None
        h_final = self.output_norm(x)
        main_logits = _apply_proj(self.output_head, h_final, quantize_q8=self.q8_act_emulation).float()
        return h_final, main_logits

    def forward(
        self,
        h_prefix: torch.Tensor,
        frames: torch.Tensor,
        *,
        return_layer_outputs: bool = False,
    ) -> GGUFDrama3ForwardOutput:
        """Full suffix-backbone + audio-decoder forward for [L, dim] h_prefix and [L+1, 11] frames."""
        if frames.shape[0] != h_prefix.shape[0] + 1:
            raise ValueError(
                f"Expected frames.shape[0] == h_prefix.shape[0] + 1; "
                f"got frames={tuple(frames.shape)}, h_prefix={tuple(h_prefix.shape)}"
            )
        h_final, main_logits = self.forward_backbone(h_prefix)
        ad_out = self.audio_decoder(h_final, frames, return_layer_outputs=return_layer_outputs)
        return GGUFDrama3ForwardOutput(
            hidden_final=h_final,
            main_logits=main_logits,
            layer_outputs=ad_out.layer_outputs,
            residual_logits=ad_out.residual_logits,
        )

    def compute_loss(
        self,
        h_prefix: torch.Tensor,
        frames: torch.Tensor,
        *,
        prompt_rows: int | None = None,
        semantic_loss_weight: float = 1.0,
        codebook_loss_weight: float = 1.0,
    ) -> GGUFDrama3Loss:
        """Compute Drama 3 semantic+EOS loss (via GGUF output head) + residual codebook 1..9 loss.

        Strictly masks loss to assistant positions (`i >= prompt_rows - 1`), never prompt/reference frames!
        """
        if frames.shape[0] != h_prefix.shape[0] + 1:
            raise ValueError(
                f"Expected frames.shape[0] == h_prefix.shape[0] + 1; "
                f"got frames={tuple(frames.shape)}, h_prefix={tuple(h_prefix.shape)}"
            )
        L = h_prefix.shape[0]
        device = self.device
        f_dev = frames.to(device=device, dtype=torch.long)
        input_frames = f_dev[:-1]
        target_frames = f_dev[1:]

        if prompt_rows is not None and prompt_rows >= 1:
            assistant_mask = torch.arange(L, device=device) >= (int(prompt_rows) - 1)
        else:
            assistant_mask = torch.ones(L, device=device, dtype=torch.bool)

        is_sem = self.audio_decoder.is_semantic(target_frames[:, 0])
        is_eos = target_frames[:, 0] == self.backbone_cfg.eos_token_id
        cb_mask = assistant_mask & is_sem
        sem_eos_mask = assistant_mask & (is_sem | is_eos)

        n_cb = int(cb_mask.sum().item())
        if n_cb == 0:
            raise ValueError("Example has zero supervised assistant audio frames")

        h_final, main_logits = self.forward_backbone(h_prefix)

        # Semantic + EOS loss over GGUF's 4097-class `output` head
        # Class 0 = EOS (248046), Class 1..4096 = semantic_start + 0..4095
        n_sem = int(sem_eos_mask.sum().item())
        if main_logits is not None and float(semantic_loss_weight) > 0.0 and n_sem > 0:
            sel_main = main_logits[sem_eos_mask]  # [n_sem, 4097]
            tgt_ids = target_frames[sem_eos_mask, 0]
            tgt_cls = torch.where(
                tgt_ids == self.backbone_cfg.eos_token_id,
                torch.zeros_like(tgt_ids),
                1 + (tgt_ids - self.backbone_cfg.semantic_start_token_id),
            )
            sem_loss = F.cross_entropy(sel_main, tgt_cls, reduction="mean")
        else:
            sem_loss = torch.zeros((), device=device, dtype=torch.float32)

        # Residual codebook 1..9 loss via AudioDecoder
        if float(codebook_loss_weight) > 0.0:
            ad_loss = self.audio_decoder.compute_loss(
                h_final,
                input_frames,
                target_frames,
                cb_mask,
                codebook_loss_weight=1.0,
            )
            cb_loss = ad_loss.codebook_loss
            per_cb = ad_loss.per_codebook_losses
        else:
            cb_loss = torch.zeros((), device=device, dtype=torch.float32)
            per_cb = []

        total_loss = sem_loss * float(semantic_loss_weight) + cb_loss * float(codebook_loss_weight)
        return GGUFDrama3Loss(
            total_loss=total_loss,
            semantic_loss=sem_loss,
            codebook_loss=cb_loss,
            per_codebook_losses=per_cb,
            semantic_tokens=n_sem,
            codebook_tokens=n_cb,
        )


def discover_gguf_drama3_lora_targets(
    model: GGUFDrama3Model,
    target_groups: list[str],
    target_modules_regex: list[str] | None = None,
) -> list[str]:
    allowed_backbone: set[str] = set()
    allowed_tower: set[str] = set()
    for g in target_groups:
        if g in GGUF_BACKBONE_TARGET_SUFFIXES:
            if not model.has_backbone:
                raise ValueError(
                    f"Target group {g!r} requires backbone suffix layers (split_layer < {model.backbone_cfg.num_hidden_layers})"
                )
            allowed_backbone.update(GGUF_BACKBONE_TARGET_SUFFIXES[g])
        elif g in GGUF_TOWER_TARGET_SUFFIXES:
            allowed_tower.update(GGUF_TOWER_TARGET_SUFFIXES[g])
        else:
            raise ValueError(f"Unknown target group {g!r}")

    regexes = [re.compile(p) for p in (target_modules_regex or [])]
    gguf_map = model.gguf_to_module_path()
    matched: list[str] = []
    for gguf_name in gguf_map:
        suffix = gguf_name.rsplit(".", 1)[-1]
        is_blk = gguf_name.startswith("blk.")
        if (is_blk and suffix in allowed_backbone) or (not is_blk and suffix in allowed_tower):
            matched.append(gguf_name)
        elif any(r.search(gguf_name) for r in regexes):
            matched.append(gguf_name)
    if not matched:
        raise ValueError(f"GGUF Drama 3 LoRA matched 0 tensors for target_groups={target_groups!r}")
    return matched


def inject_gguf_drama3_lora(
    model: GGUFDrama3Model,
    *,
    rank: int,
    alpha: float,
    dropout: float = 0.0,
    target_groups: list[str] | None = None,
    target_modules_regex: list[str] | None = None,
) -> list[str]:
    for p in model.parameters():
        p.requires_grad = False

    if target_groups is None:
        groups = (
            ["backbone_attn", "backbone_shared_mlp", "tower_attn", "tower_mlp"]
            if model.has_backbone
            else ["tower_attn", "tower_mlp"]
        )
    else:
        groups = list(target_groups)

    gguf_targets = discover_gguf_drama3_lora_targets(model, groups, target_modules_regex)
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


def remove_gguf_drama3_lora(model: GGUFDrama3Model) -> list[str]:
    removed: list[str] = []
    for gguf_name, mod_path in model.gguf_to_module_path().items():
        mod = model.get_submodule(mod_path)
        if isinstance(mod, LoRALinear):
            _set_submodule(model, mod_path, mod.base_layer)
            removed.append(gguf_name)
    return removed


def iter_gguf_drama3_lora_modules(model: GGUFDrama3Model) -> list[tuple[str, LoRALinear]]:
    out: list[tuple[str, LoRALinear]] = []
    for gguf_name, mod_path in model.gguf_to_module_path().items():
        mod = model.get_submodule(mod_path)
        if isinstance(mod, LoRALinear):
            out.append((gguf_name, mod))
    return out


def save_gguf_drama3_lora_adapter(
    model: GGUFDrama3Model,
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
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    lora_modules = iter_gguf_drama3_lora_modules(model)
    if not lora_modules:
        raise ValueError("Cannot save GGUF LoRA adapter: no LoRALinear modules attached")

    if gguf_reader is None:
        resolved_path = base_gguf_path or getattr(model, "_gguf_path", None)
        if resolved_path is None:
            raise ValueError("save_gguf_drama3_lora_adapter requires gguf_reader or base_gguf_path")
        gguf_reader = GGUFReader(resolved_path)

    has_blk = any(name.startswith("blk.") for name, _ in lora_modules)
    schema_version = GGUF_LORA_V2_SCHEMA_VERSION if has_blk else GGUF_ADAPTER_SCHEMA_VERSION
    backend_label = "gguf_drama3" if has_blk else "gguf_audio_decoder"

    first_mod = lora_modules[0][1]
    eff_rank = int(rank if rank is not None else first_mod.rank)
    eff_alpha = float(alpha if alpha is not None else first_mod.alpha)
    eff_dropout = float(dropout if dropout is not None else 0.0)
    eff_groups = list(target_groups) if target_groups is not None else []
    eff_header_sha = base_gguf_header_sha256 or compute_gguf_header_fingerprint(gguf_reader.path)
    eff_base_sha = base_gguf_sha256 or resolve_gguf_base_sha256(gguf_reader.path)

    tensors: dict[str, torch.Tensor] = {}
    target_tensors: dict[str, dict[str, Any]] = {}
    for gguf_name, mod in lora_modules:
        info = gguf_reader.tensors[gguf_name]
        tensors[f"{gguf_name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.float32).contiguous()
        tensors[f"{gguf_name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.float32).contiguous()
        target_tensors[gguf_name] = {
            "in_features": int(mod.in_features),
            "out_features": int(mod.out_features),
            "ggml_ne": [int(info.ne[0]), int(info.ne[1])],
            "base_type": info.type_name,
        }

    meta: dict[str, Any] = {
        "schema_version": schema_version,
        "backend": backend_label,
        "base_model_id": model.cfg.base_model_id,
        "base_revision": model.cfg.base_revision,
        "base_gguf_filename": gguf_reader.path.name,
        "base_gguf_bytes": int(gguf_reader.file_size),
        "base_gguf_sha256": eff_base_sha,
        "base_gguf_header_sha256": eff_header_sha,
        "codec_sha256": model.cfg.codec_sha256,
        "split_layer": int(model.split_layer),
        "backbone_suffix_layers": int(model.backbone_cfg.num_hidden_layers - model.split_layer),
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
    meta_path = out / ADAPTER_META_FILENAME
    tmp_w = weights_path.with_suffix(".safetensors.tmp")
    tmp_m = meta_path.with_suffix(".json.tmp")
    safetensors_save_file(tensors, str(tmp_w))
    tmp_m.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_w, weights_path)
    os.replace(tmp_m, meta_path)
    return out


def load_gguf_drama3_lora_adapter(
    model: GGUFDrama3Model,
    adapter_dir: str | Path,
    gguf_reader: GGUFReader | None = None,
    *,
    base_gguf_path: str | Path | None = None,
    strict: bool = True,
    verify_full_sha256: bool = False,
) -> dict[str, Any]:
    ad_dir = Path(adapter_dir)
    if gguf_reader is None:
        resolved_path = base_gguf_path or getattr(model, "_gguf_path", None)
        if resolved_path is None:
            raise ValueError("load_gguf_drama3_lora_adapter requires gguf_reader or base_gguf_path")
        gguf_reader = GGUFReader(resolved_path)

    meta_path = ad_dir / ADAPTER_META_FILENAME
    if not meta_path.is_file():
        raise AdapterCompatibilityError(f"GGUF adapter metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schema = meta.get("schema_version")
    if schema not in (GGUF_ADAPTER_SCHEMA_VERSION, GGUF_LORA_V2_SCHEMA_VERSION):
        raise AdapterCompatibilityError(f"Unsupported GGUF adapter schema_version={schema!r}")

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
        raise AdapterCompatibilityError("Base GGUF header fingerprint mismatch")
    if verify_full_sha256:
        actual_sha = compute_file_sha256(gguf_reader.path)
        if meta.get("base_gguf_sha256") != actual_sha:
            raise AdapterCompatibilityError("Base GGUF full SHA-256 mismatch")

    remove_gguf_drama3_lora(model)
    rank = int(meta["rank"])
    alpha = float(meta["alpha"])
    dropout = float(meta.get("dropout", 0.0))
    target_tensors: dict[str, dict[str, Any]] = meta["target_tensors"]
    gguf_map = model.gguf_to_module_path()

    for p in model.parameters():
        p.requires_grad = False

    for gguf_name, spec in target_tensors.items():
        if gguf_name not in gguf_map:
            raise AdapterCompatibilityError(
                f"Target tensor {gguf_name!r} is not loaded in this GGUFDrama3Model (split_layer={model.split_layer})"
            )
        mod_path = gguf_map[gguf_name]
        base_mod = model.get_submodule(mod_path)
        if not isinstance(base_mod, nn.Linear):
            raise AdapterCompatibilityError(f"{mod_path} is not nn.Linear")
        if base_mod.in_features != int(spec["in_features"]) or base_mod.out_features != int(spec["out_features"]):
            raise AdapterCompatibilityError(f"Dimension mismatch for {gguf_name}")
        wrapped = LoRALinear(base_mod, rank=rank, alpha=alpha, dropout=dropout)
        _set_submodule(model, mod_path, wrapped)

    state = safetensors_load_file(str(ad_dir / GGUF_ADAPTER_WEIGHTS_FILENAME))
    expected_keys = {k for name in target_tensors for k in (f"{name}.lora_A", f"{name}.lora_B")}
    if strict and set(state.keys()) != expected_keys:
        raise AdapterCompatibilityError(
            f"Adapter safetensors keys mismatch: missing={sorted(expected_keys - set(state))[:5]}, "
            f"extra={sorted(set(state) - expected_keys)[:5]}"
        )

    with torch.no_grad():
        for gguf_name in target_tensors:
            mod = model.get_submodule(gguf_map[gguf_name])
            assert isinstance(mod, LoRALinear)
            mod.lora_A.copy_(state[f"{gguf_name}.lora_A"].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.copy_(state[f"{gguf_name}.lora_B"].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))

    for name, p in model.named_parameters():
        p.requires_grad = name.endswith(".lora_A") or name.endswith(".lora_B")
    meta["loaded_tensors"] = len(target_tensors)
    return meta
