#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Transformer model: RMSNorm, RoPE, grouped-query attention, SwiGLU MLP."""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from config import ModelConfig
from utils import IGNORE_INDEX


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        x = x.float()
        inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * inv * self.weight.float()).to(dt)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_len: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)                 # (T, dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)          # (T, dim)
        self.register_buffer("cos", emb.cos()[None, None], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None], persistent=False)

    def forward(self, seq_len: int, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cos[:, :, offset:offset + seq_len], self.sin[:, :, offset:offset + seq_len]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.q_dim = cfg.n_heads * self.head_dim
        self.kv_dim = cfg.n_kv_heads * self.head_dim
        self.dropout = cfg.dropout

        self.wq = nn.Linear(cfg.d_model, self.q_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.kv_dim, bias=False)
        self.wo = nn.Linear(self.q_dim, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, past_kv=None, use_cache=False, attn_mask=None, is_causal=False):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # rotate only the NEW positions; cached keys are already rotated
        q = apply_rope(q.float(), cos, sin).to(v.dtype)
        k = apply_rope(k.float(), cos, sin).to(v.dtype)

        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        present = (k, v) if use_cache else None

        if self.n_kv_heads != self.n_heads:            # grouped-query attention
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            is_causal=is_causal and attn_mask is None,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        return self.wo(out), present


class MLP(nn.Module):
    """SwiGLU feed-forward."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = MLP(cfg)
        self.layer_idx = layer_idx

    def forward(self, x, cos, sin, past_kv=None, use_cache=False, attn_mask=None, is_causal=False):
        h, present = self.attn(self.norm1(x), cos, sin, past_kv, use_cache, attn_mask, is_causal)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, present


class LLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)  # shared
        self._grad_ckpt = False
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # scaled residual init (GPT-2 / GPT-NeoX style)
        for pn, p in self.named_parameters():
            if pn.endswith("wo.weight") or pn.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def gradient_checkpointing(self, flag: bool) -> None:
        self._grad_ckpt = flag

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None,
                past_kv: Optional[List] = None, use_cache: bool = False):
        """
        idx      : (B, T) long
        targets  : (B, T) long, already aligned with idx (targets[t] = next token after
                   idx[t]); positions equal to IGNORE_INDEX are excluded from the loss
        past_kv  : list of (k, v) per layer or None
        returns  : (logits (B, T, V), loss scalar or None, new_past_kv or None)
        """
        T = idx.shape[1]
        past_len = past_kv[0][0].shape[2] if past_kv else 0
        if past_len + T > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {past_len + T} exceeds max_seq_len "
                             f"{self.cfg.max_seq_len}")
        cos, sin = self.rope(T, past_len)

        attn_mask, is_causal = None, False
        if T > 1:
            if past_len == 0:
                is_causal = True
            else:                                   # chunked prefill with a cache
                q_pos = torch.arange(past_len, past_len + T, device=idx.device)
                k_pos = torch.arange(past_len + T, device=idx.device)
                attn_mask = (q_pos[:, None] >= k_pos[None, :])[None, None]

        x = self.tok_emb(idx)
        new_kv: Optional[List] = [] if use_cache else None
        use_ckpt = self._grad_ckpt and self.training and torch.is_grad_enabled() and not use_cache
        for i, block in enumerate(self.blocks):
            layer_past = past_kv[i] if past_kv else None
            if use_ckpt:
                x, present = torch.utils.checkpoint.checkpoint(
                    block, x, cos, sin, layer_past, use_cache, attn_mask, is_causal,
                    use_reentrant=False)
            else:
                x, present = block(x, cos, sin, layer_past, use_cache, attn_mask, is_causal)
            if use_cache:
                new_kv.append(present)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            flat = targets.reshape(-1)
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), flat,
                                       ignore_index=IGNORE_INDEX, reduction="sum")
            loss = loss_sum / (flat != IGNORE_INDEX).sum().clamp(min=1)
        return logits, loss, new_kv
