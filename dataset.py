#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Datasets / batches (both return (x, y) with y already shifted)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from data_prep import _read_meta
from utils import IGNORE_INDEX, _parse_dtype, log


class PretrainDataset:
    def __init__(self, data_dir: Path, seq_len: int, split: str = "train", val_frac: float = 0.01):
        meta = _read_meta(data_dir, "pretrain")
        path = data_dir / meta.get("file", "tokens.npy")
        self.data = np.memmap(path, dtype=_parse_dtype(meta["dtype"]), mode="r")
        n = len(self.data)
        self.seq_len = seq_len
        if n < seq_len + 1:
            raise SystemExit(f"Dataset has {n} tokens; need at least seq_len+1 = {seq_len + 1}. "
                             f"Use more data or a smaller --max-seq-len.")
        n_val = max(seq_len + 1, int(n * val_frac))
        if n - n_val < seq_len + 1:
            if split == "train":
                log("  warning: dataset too small for a held-out split; validating on train data")
            self.lo, self.hi = 0, n
        elif split == "train":
            self.lo, self.hi = 0, n - n_val
        else:
            self.lo, self.hi = n - n_val, n
        self.n_tokens = self.hi - self.lo

    def __len__(self):
        return max(1, self.n_tokens // self.seq_len)

    def get_batch(self, bs: int, device):
        L = self.seq_len
        ix = np.random.randint(self.lo, self.hi - L, size=(bs,))
        xb = np.stack([self.data[i:i + L] for i in ix]).astype(np.int64)
        yb = np.stack([self.data[i + 1:i + L + 1] for i in ix]).astype(np.int64)
        return torch.from_numpy(xb).to(device), torch.from_numpy(yb).to(device)


class SFTDataset:
    def __init__(self, data_dir: Path, split: str = "train", val_frac: float = 0.02):
        meta = _read_meta(data_dir, "sft")
        self.ids = np.load(data_dir / meta.get("ids_file", "sft_ids.npy"), mmap_mode="r")
        self.mask = np.load(data_dir / meta.get("mask_file", "sft_mask.npy"), mmap_mode="r")
        self.seq_len = int(meta["seq_len"])
        n = len(self.ids)
        n_val = max(1, int(n * val_frac)) if n >= 20 else 0
        if n_val == 0:
            if split == "train":
                log("  warning: too few SFT blocks for a held-out split; validating on train data")
            self.lo, self.hi = 0, n
        elif split == "train":
            self.lo, self.hi = 0, n - n_val
        else:
            self.lo, self.hi = n - n_val, n
        self.n_tokens = (self.hi - self.lo) * self.seq_len

    def __len__(self):
        return self.hi - self.lo

    def get_batch(self, bs: int, device):
        rows = np.random.randint(self.lo, self.hi, size=(bs,))
        blk = np.asarray(self.ids[rows]).astype(np.int64)
        m = np.asarray(self.mask[rows])
        xb = blk[:, :-1]
        yb = blk[:, 1:].copy()
        yb[m[:, 1:] == 0] = IGNORE_INDEX          # loss only on assistant tokens
        return (torch.from_numpy(np.ascontiguousarray(xb)).to(device),
                torch.from_numpy(yb).to(device))
