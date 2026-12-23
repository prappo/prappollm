#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Token sampling (temperature, top-k, top-p, min-p, repetition penalty)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch


def sample_tokens(logits: torch.Tensor, *, temperature: float = 0.8, top_k: int = 0,
                  top_p: float = 1.0, min_p: float = 0.0, repetition_penalty: float = 1.0,
                  history: Optional[Sequence[int]] = None) -> int:
    """Sample one token id from a 1-D logits vector."""
    logits = logits.float().reshape(-1).clone()

    if repetition_penalty != 1.0 and history:
        idx = torch.tensor(sorted(set(int(t) for t in history)), dtype=torch.long,
                           device=logits.device)
        sel = logits[idx]
        logits[idx] = torch.where(sel > 0, sel / repetition_penalty, sel * repetition_penalty)

    if temperature <= 1e-5:
        return int(torch.argmax(logits))
    logits = logits / temperature

    if top_k and 0 < top_k < logits.numel():
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    probs = torch.softmax(logits, dim=-1)
    if min_p > 0:                                   # relative to the top probability
        probs = probs.masked_fill(probs < min_p * probs.max(), 0.0)
        probs = probs / probs.sum().clamp(min=1e-12)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        mass_before = torch.cumsum(sp, dim=-1) - sp
        sp = sp.masked_fill(mass_before > top_p, 0.0)
        probs = torch.zeros_like(probs).scatter_(0, si, sp)

    total = probs.sum()
    if not torch.isfinite(total) or total <= 0:
        return int(torch.argmax(logits))
    return int(torch.multinomial(probs / total, 1))
