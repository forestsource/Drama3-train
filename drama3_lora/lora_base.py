"""Core PyTorch LoRA layer primitives and compatibility exceptions."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class AdapterCompatibilityError(ValueError):
    """Raised when a LoRA adapter checkpoint is incompatible with the target GGUF model."""


class LoRALinear(nn.Module):
    """Drop-in low-rank adapter wrapper over ``nn.Linear``.

    The base weight stays frozen. ``lora_B`` is zero-initialized so the initial forward
    pass matches the base model exactly.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"LoRALinear requires nn.Linear; got {type(base_layer).__name__}")
        self.base_layer = base_layer
        for param in self.base_layer.parameters():
            param.requires_grad = False

        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.enabled = True

        weight = base_layer.weight
        # Always keep LoRA weights in FP32 master precision so small AdamW updates
        # (e.g. lr=4e-5) never underflow to zero against BF16/FP16 ULP floors.
        adapter_dtype = torch.float32
        self.lora_A = nn.Parameter(
            torch.empty(
                (self.rank, self.in_features),
                dtype=adapter_dtype,
                device=weight.device,
            )
        )
        self.lora_B = nn.Parameter(
            torch.zeros(
                (self.out_features, self.rank),
                dtype=adapter_dtype,
                device=weight.device,
            )
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        """Expose the underlying frozen weight tensor."""
        return self.base_layer.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if not self.enabled:
            return base_out
        dropped = self.lora_dropout(x).to(self.lora_A.dtype)
        delta = (dropped @ self.lora_A.T) @ self.lora_B.T
        return base_out + (delta * self.scaling).to(base_out.dtype)
