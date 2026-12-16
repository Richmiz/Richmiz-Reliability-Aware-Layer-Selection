"""Matched-budget LoRA adapters for DINOv2 ViT-S/14.

Implements exact low-rank adaptation on attention query and value projections
so early (blocks 1-4, r=3), late (blocks 9-12, r=3), and uniform (blocks 1-12,
r=1) placements share an identical trainable parameter count and LoRA scaling.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear layer with a trainable low-rank bypass."""

    def __init__(self, base: nn.Linear, rank: int, scaling: float = 1.0) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1; got {rank}")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.rank = rank
        self.scaling = float(scaling)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (x @ self.lora_a.T) @ self.lora_b.T
        return base_out + self.scaling * lora_out


def inject_dinov2_lora(
    encoder: nn.Module,
    blocks: Sequence[int],
    rank: int,
    scaling: float = 1.0,
    target_projections: Sequence[str] = ("query", "value"),
) -> int:
    """Freeze ``encoder`` and inject LoRA adapters into 1-based transformer blocks.

    Returns the number of adapted linear projections.
    """
    for param in encoder.parameters():
        param.requires_grad_(False)

    if not blocks or rank == 0:
        return 0

    layers = encoder.encoder.layer
    n_layers = len(layers)
    adapted = 0
    for block_idx in blocks:
        if block_idx < 1 or block_idx > n_layers:
            raise ValueError(f"Block index {block_idx} out of range 1..{n_layers}")
        attn = layers[block_idx - 1].attention.attention
        for proj_name in target_projections:
            if not hasattr(attn, proj_name):
                raise AttributeError(f"Attention module has no projection {proj_name!r}")
            base = getattr(attn, proj_name)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"Expected nn.Linear at block {block_idx}.{proj_name}, got {type(base)}")
            setattr(attn, proj_name, LoRALinear(base, rank=rank, scaling=scaling))
            adapted += 1
    return adapted


class DINOv2BinaryClassifier(nn.Module):
    """DINOv2 backbone (with optional LoRA) + binary linear classification head."""

    def __init__(self, encoder: nn.Module, head: nn.Linear) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(pixel_values=pixel_values)
        features = getattr(outputs, "pooler_output", None)
        if features is None:
            features = outputs.last_hidden_state[:, 0]
        return self.head(features).squeeze(-1)


def count_trainable_parameters(model: DINOv2BinaryClassifier) -> dict[str, int]:
    """Count exact trainable parameters split between LoRA adapters and head."""
    head_params = sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    adapter_params = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "trainable_total": adapter_params + head_params,
        "trainable_adapter": adapter_params,
        "trainable_head": head_params,
        "model_total": total_params,
    }
