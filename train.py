#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training loop (pretrain or SFT).

 Usage:
   python train.py --mode pretrain --data data/pretrain --out out/pretrain
   python train.py --mode sft --data data/sft --out out/sft --init out/pretrain/best.pt
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn

from config import ModelConfig
from dataset import PretrainDataset, SFTDataset
from model import LLM
from tokenizer import BPETokenizer
from utils import _clean_state_dict, count_params, get_device, human, log, set_seed


@dataclass
class TrainConfig:
    data: str = "data"
    out: str = "out"
    mode: str = "pretrain"            # pretrain | sft
    preset: str = "medium"
    max_seq_len: int = 1024
    batch_size: int = 8               # per micro-step
    grad_accum: int = 4
    steps: int = 3000
    warmup_steps: int = 200
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    dropout: float = 0.0
    dtype: str = "bf16"               # bf16 | fp16 | fp32
    seed: int = 1337
    device: str = "auto"
    eval_every: int = 500
    eval_iters: int = 20
    save_every: int = 1000
    log_every: int = 10
    grad_ckpt: bool = False
    compile: bool = False
    resume: str = ""                  # continue a run (weights + optimizer + step)
    init: str = ""                    # start from weights only (e.g. pretrain -> SFT)
    epochs: float = 0.0               # optional; overrides steps if > 0


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * step / max(1, cfg.warmup_steps)
    prog = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    prog = min(1.0, prog)
    cos = 0.5 * (1 + math.cos(math.pi * prog))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cos)


def _amp_setup(dtype_name: str, device: torch.device):
    """Return (autocast context factory, amp dtype, GradScaler or None)."""
    want = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    if device.type == "cuda":
        if want is torch.bfloat16 and not torch.cuda.is_bf16_supported():
            log("bf16 not supported on this GPU; falling back to fp16")
            want = torch.float16
        enabled = want is not torch.float32
    elif device.type == "cpu":
        enabled = want is torch.bfloat16      # fp16 autocast on CPU is slow/unsupported
    else:
        enabled = False                       # MPS etc.: run in fp32
    if not enabled:
        if want is not torch.float32:
            log(f"mixed precision {dtype_name} not used on {device.type}; training in fp32")
        return contextlib.nullcontext, torch.float32, None
    scaler = None
    if want is torch.float16:
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler()
    return (lambda: torch.autocast(device_type=device.type, dtype=want)), want, scaler


def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg.data)
    log(f"Device: {device}")

    tok = BPETokenizer.load(data_dir / "tokenizer.json")
    tok.save(out / "tokenizer.json")           # keep tokenizer next to the checkpoints
    log(f"Tokenizer: {tok.vocab_size} tokens")

    # ---- model config: from checkpoint (resume / init) or from a preset
    ck = init_ck = None
    if cfg.resume:
        ck = torch.load(cfg.resume, map_location="cpu", weights_only=False)
        mcfg = ModelConfig(**ck["model_config"])
    elif cfg.init:
        init_ck = torch.load(cfg.init, map_location="cpu", weights_only=False)
        mcfg = ModelConfig(**init_ck["model_config"])
    else:
        mcfg = ModelConfig.preset(cfg.preset, vocab_size=tok.vocab_size,
                                  max_seq_len=cfg.max_seq_len)
    mcfg.dropout = cfg.dropout
    src = ck or init_ck
    if src is not None:
        if mcfg.vocab_size != tok.vocab_size:
            raise SystemExit(f"Checkpoint vocab ({mcfg.vocab_size}) != data tokenizer "
                             f"({tok.vocab_size}). Prepare the data with the same tokenizer "
                             f"(prepare --tokenizer <path>).")
        if "tokenizer" in src and src["tokenizer"]["vocab"] != tok.vocab:
            raise SystemExit("Checkpoint was trained with a different tokenizer than "
                             f"{data_dir/'tokenizer.json'}. Re-run prepare with --tokenizer.")

    # ---- datasets
    if cfg.mode == "pretrain":
        seq_len = min(cfg.max_seq_len, mcfg.max_seq_len)
        train_ds = PretrainDataset(data_dir, seq_len, "train")
        val_ds = PretrainDataset(data_dir, seq_len, "val")
    else:
        train_ds = SFTDataset(data_dir, "train")
        val_ds = SFTDataset(data_dir, "val")
        seq_len = train_ds.seq_len - 1
        if seq_len > mcfg.max_seq_len:
            if src is not None:
                raise SystemExit(f"SFT blocks need context {seq_len} but the model has "
                                 f"{mcfg.max_seq_len}. Re-run prepare with --seq-len "
                                 f"{mcfg.max_seq_len + 1} or less.")
            mcfg = ModelConfig(**{**asdict(mcfg), "max_seq_len": seq_len})
    log(f"Dataset: {human(train_ds.n_tokens)} train tokens, {human(val_ds.n_tokens)} val tokens, "
        f"seq_len={seq_len}")

    raw_model = LLM(mcfg)
    if src is not None:
        raw_model.load_state_dict(_clean_state_dict(src["model"]))
        log(f"Loaded weights from {cfg.resume or cfg.init}")
    raw_model.to(device)
    total, trainable = count_params(raw_model)
    log(f"Model: {human(total)} params ({human(trainable)} trainable)")
    log(f"  d_model={mcfg.d_model} layers={mcfg.n_layers} heads={mcfg.n_heads} "
        f"kv_heads={mcfg.n_kv_heads} ff={mcfg.d_ff} ctx={mcfg.max_seq_len}")

    # ---- optimizer with decay/no-decay groups
    decay, nodecay = [], []
    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "norm" in name.lower() or name.endswith("tok_emb.weight"):
            nodecay.append(p)
        else:
            decay.append(p)
    opt_kwargs = dict(betas=cfg.betas, lr=cfg.lr, eps=1e-8)
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                             {"params": nodecay, "weight_decay": 0.0}], **opt_kwargs)

    amp_ctx, amp_dtype, scaler = _amp_setup(cfg.dtype, device)
    log(f"AMP dtype={amp_dtype} scaler={scaler is not None}")

    start_step, best_val = 0, float("inf")
    if ck is not None:
        opt.load_state_dict(ck["opt"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start_step = int(ck.get("step", 0))
        best_val = ck.get("best_val", float("inf"))
        log(f"Resumed from {cfg.resume} @ step {start_step}")
    del ck, init_ck, src

    if cfg.epochs > 0:
        per_step = cfg.batch_size * cfg.grad_accum * seq_len
        cfg.steps = max(1, math.ceil(cfg.epochs * train_ds.n_tokens / per_step))
        log(f"epochs={cfg.epochs} -> steps={cfg.steps}")
    if cfg.warmup_steps >= cfg.steps:
        cfg.warmup_steps = max(1, cfg.steps // 10)
        log(f"warmup >= steps; using warmup={cfg.warmup_steps}")
    if start_step >= cfg.steps:
        log(f"Checkpoint already at step {start_step} >= steps {cfg.steps}; nothing to do.")
        return

    if cfg.grad_ckpt:
        raw_model.gradient_checkpointing(True)
    model: nn.Module = raw_model
    if cfg.compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(raw_model)
            log("torch.compile enabled")
        except Exception as e:
            log(f"compile failed ({e}); continuing eager")

    def save(path: Path, step: int) -> None:
        _save(path, raw_model, opt, scaler, step, best_val, mcfg, cfg, tok)

    log_file = out / "train_log.jsonl"
    t0, tokens_done = time.time(), 0
    model.train()

    for step in range(start_step + 1, cfg.steps + 1):
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        t_step = time.time()
        loss_acc = torch.zeros((), device=device)

        for _ in range(cfg.grad_accum):
            xb, yb = train_ds.get_batch(cfg.batch_size, device)
            with amp_ctx():
                _, loss, _ = model(xb, yb)
            scaled = loss / cfg.grad_accum
            if scaler is not None:
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            loss_acc += loss.detach()
            tokens_done += xb.numel()

        if scaler is not None:
            scaler.unscale_(opt)
        grad_norm = float("nan")
        if cfg.grad_clip > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip))
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

        if step % cfg.log_every == 0 or step == cfg.steps:
            loss_avg = loss_acc.item() / cfg.grad_accum
            dt = time.time() - t_step
            tps = tokens_done / max(1e-6, time.time() - t0)
            log(f"step {step}/{cfg.steps} | loss {loss_avg:.4f} | "
                f"ppl {math.exp(min(loss_avg, 20)):.2f} | lr {lr:.2e} | gnorm {grad_norm:.2f} | "
                f"{tps/1000:.1f}K tok/s | {dt*1000:.0f} ms/step")
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "loss": loss_avg, "lr": lr, "grad_norm": grad_norm,
                                    "tok_s": tps, "ts": time.time()}) + "\n")

        # ---- evaluation
        if step % cfg.eval_every == 0 or step == cfg.steps:
            val = evaluate(model, val_ds, cfg, device, amp_ctx)
            log(f"  >> VAL loss {val:.4f} | ppl {math.exp(min(val, 20)):.2f}")
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "val_loss": val, "ts": time.time()}) + "\n")
            if val < best_val:
                best_val = val
                save(out / "best.pt", step)
                log(f"  ** new best saved -> {out/'best.pt'}")

        if step % cfg.save_every == 0 or step == cfg.steps:
            save(out / "last.pt", step)

    log(f"Training complete. best val loss = {best_val:.4f}")


@torch.no_grad()
def evaluate(model, ds, cfg: TrainConfig, device, amp_ctx) -> float:
    model.eval()
    losses = []
    for _ in range(max(1, cfg.eval_iters)):
        xb, yb = ds.get_batch(cfg.batch_size, device)
        with amp_ctx():
            _, loss, _ = model(xb, yb)
        losses.append(loss.item())
    model.train()
    return float(sum(losses) / len(losses))


def _save(path, model, opt, scaler, step, best_val, mcfg, cfg, tok) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "model": model.state_dict(), "opt": opt.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step, "best_val": best_val,
        "model_config": asdict(mcfg), "train_config": asdict(cfg),
        "vocab_size": tok.vocab_size, "tokenizer": tok.to_dict(),
    }, tmp)
    os.replace(tmp, path)                      # atomic: never leaves a half-written ckpt


def cmd_train(args) -> None:
    train(TrainConfig(
        data=args.data, out=args.out, mode=args.mode, preset=args.preset,
        max_seq_len=args.max_seq_len, batch_size=args.batch_size,
        grad_accum=args.grad_accum, steps=args.steps, epochs=args.epochs,
        warmup_steps=args.warmup, lr=args.lr, min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay, grad_clip=args.grad_clip, dropout=args.dropout,
        dtype=args.dtype, seed=args.seed, device=args.device,
        eval_every=args.eval_every, eval_iters=args.eval_iters, save_every=args.save_every,
        log_every=args.log_every, grad_ckpt=args.grad_ckpt, compile=args.compile,
        resume=args.resume, init=args.init,
    ))


def add_args(tp: argparse.ArgumentParser) -> None:
    tp.add_argument("--data", default="data")
    tp.add_argument("--out", default="out")
    tp.add_argument("--mode", choices=["pretrain", "sft"], default="pretrain")
    tp.add_argument("--preset", default="medium",
                    choices=["tiny", "small", "medium", "large", "xl"])
    tp.add_argument("--max-seq-len", type=int, default=1024)
    tp.add_argument("--batch-size", type=int, default=8)
    tp.add_argument("--grad-accum", type=int, default=4)
    tp.add_argument("--steps", type=int, default=3000)
    tp.add_argument("--epochs", type=float, default=0.0)
    tp.add_argument("--warmup", type=int, default=200)
    tp.add_argument("--lr", type=float, default=3e-4)
    tp.add_argument("--min-lr-ratio", type=float, default=0.1)
    tp.add_argument("--weight-decay", type=float, default=0.1)
    tp.add_argument("--grad-clip", type=float, default=1.0)
    tp.add_argument("--dropout", type=float, default=0.0)
    tp.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    tp.add_argument("--seed", type=int, default=1337)
    tp.add_argument("--device", default="auto")
    tp.add_argument("--eval-every", type=int, default=500)
    tp.add_argument("--eval-iters", type=int, default=20)
    tp.add_argument("--save-every", type=int, default=1000)
    tp.add_argument("--log-every", type=int, default=10)
    tp.add_argument("--grad-ckpt", action="store_true")
    tp.add_argument("--compile", action="store_true")
    tp.add_argument("--resume", default="", help="continue a run (weights+optimizer+step)")
    tp.add_argument("--init", default="", help="initialise weights only (e.g. pretrain -> sft)")
    tp.set_defaults(func=cmd_train)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="pretrain or SFT")
    add_args(parser)
    cmd_train(parser.parse_args())
