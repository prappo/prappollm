#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model configuration and size presets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    vocab_size: int = 8000
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 8          # < n_heads  =>  grouped-query attention
    d_ff: Optional[int] = None   # None -> SwiGLU sized automatically
    max_seq_len: int = 1024
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_weights: bool = True

    def __post_init__(self):
        if self.d_ff is None:
            hidden = int(8 * self.d_model / 3)
            self.d_ff = max(64, ((hidden + 63) // 64) * 64)
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim (d_model / n_heads) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def preset(cls, name: str, **overrides) -> "ModelConfig":
        presets = {
            "tiny":   dict(d_model=256,  n_layers=4,  n_heads=4,  n_kv_heads=4, max_seq_len=512),
            "small":  dict(d_model=384,  n_layers=6,  n_heads=6,  n_kv_heads=6, max_seq_len=1024),
            "medium": dict(d_model=512,  n_layers=8,  n_heads=8,  n_kv_heads=2, max_seq_len=1024),
            "large":  dict(d_model=768,  n_layers=12, n_heads=12, n_kv_heads=4, max_seq_len=2048),
            "xl":     dict(d_model=1024, n_layers=16, n_heads=16, n_kv_heads=4, max_seq_len=2048),
        }
        if name not in presets:
            raise ValueError(f"unknown preset '{name}'. choose from {list(presets)}")
        return cls(**{**presets[name], **overrides})
