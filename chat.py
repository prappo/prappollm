#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Terminal commands: interactive chat, scripted talk, raw generate, checkpoint info.

 Usage:
   python chat.py chat --ckpt out/sft/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys

import torch

from inference import ChatSession
from utils import DEFAULT_SYSTEM_PROMPT, count_params, human


def cmd_chat(args) -> None:
    s = ChatSession(args.ckpt, args.device, args.system,
                    temperature=args.temperature, top_k=args.top_k,
                    top_p=args.top_p, min_p=args.min_p,
                    repetition_penalty=args.repetition_penalty)
    s.max_history = args.memory if args.memory >= 0 else None
    total, _ = count_params(s.model)
    print("=" * 78)
    print(f"  Mini-LLM chat  |  {human(total)} params  |  ctx {s.cfg.max_seq_len}  |  {s.device}")
    print(f"  system: {s.system_prompt[:70]}{'...' if len(s.system_prompt) > 70 else ''}")
    print("  commands: /reset  /system <text>  /temp <t>  /topk <k>  /topp <p>  /minp <p>")
    print("            /rep <r>  /max <n>  /quit")
    print("=" * 78)

    setters = {"/temp": ("temperature", float), "/topk": ("top_k", int),
               "/topp": ("top_p", float), "/minp": ("min_p", float),
               "/rep": ("repetition_penalty", float)}
    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user:
            continue
        cmd, _, rest = user.partition(" ")
        if cmd in ("/quit", "/exit", "/q"):
            print("Bye!")
            break
        if cmd == "/reset":
            s.reset()
            print("↺ context cleared")
            continue
        if cmd == "/system":
            s.set_system(rest.strip())
            print("↺ system prompt updated")
            continue
        if cmd in setters or cmd == "/max":
            try:
                if cmd == "/max":
                    args.max_new_tokens = int(rest)
                    print(f"max_new_tokens={args.max_new_tokens}")
                else:
                    key, conv = setters[cmd]
                    s.sampler[key] = conv(rest)
                    print(f"{key}={s.sampler[key]}")
            except ValueError:
                print(f"usage: {cmd} <number>")
            continue

        print("Bot: ", end="", flush=True)
        try:
            s.generate(user, max_new_tokens=args.max_new_tokens, stream=True)
        except KeyboardInterrupt:
            print("\n[interrupted]")
            s.reset()
        except (RuntimeError, ValueError) as e:
            print(f"\n[error] {e}\n[context cleared]")
            s.reset()


def cmd_talk(args) -> None:
    """Non-interactive multi-turn from stdin lines (scriptable)."""
    s = ChatSession(args.ckpt, args.device, args.system, temperature=args.temperature)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        print(s.generate(line, max_new_tokens=args.max_new_tokens, stream=False), flush=True)


def cmd_generate(args) -> None:
    s = ChatSession(args.ckpt, args.device, system_prompt="")
    prompt = args.prompt if args.prompt else sys.stdin.read()
    print(s.complete(prompt, max_new_tokens=args.max_new_tokens,
                     temperature=args.temperature, top_k=args.top_k, top_p=args.top_p))


def cmd_info(args) -> None:
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    n_params = sum(v.numel() for v in ck["model"].values())
    print(json.dumps({"step": ck.get("step"), "best_val": ck.get("best_val"),
                      "params(state_dict)": n_params, "vocab_size": ck.get("vocab_size"),
                      "model_config": ck.get("model_config"),
                      "train_config": ck.get("train_config")}, indent=2, default=str))


def add_chat_args(cp: argparse.ArgumentParser) -> None:
    cp.add_argument("--ckpt", required=True)
    cp.add_argument("--device", default="auto")
    cp.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT)
    cp.add_argument("--temperature", type=float, default=0.8)
    cp.add_argument("--top-k", type=int, default=50)
    cp.add_argument("--top-p", type=float, default=0.95)
    cp.add_argument("--min-p", type=float, default=0.0)
    cp.add_argument("--repetition-penalty", type=float, default=1.1)
    cp.add_argument("--max-new-tokens", type=int, default=512)
    cp.add_argument("--memory", type=int, default=-1,
                    help="previous exchanges kept as context (-1 = all that fit)")
    cp.set_defaults(func=cmd_chat)


def add_talk_args(tp2: argparse.ArgumentParser) -> None:
    tp2.add_argument("--ckpt", required=True)
    tp2.add_argument("--device", default="auto")
    tp2.add_argument("--system", default=DEFAULT_SYSTEM_PROMPT)
    tp2.add_argument("--temperature", type=float, default=0.8)
    tp2.add_argument("--max-new-tokens", type=int, default=256)
    tp2.set_defaults(func=cmd_talk)


def add_generate_args(gp: argparse.ArgumentParser) -> None:
    gp.add_argument("--ckpt", required=True)
    gp.add_argument("--prompt", default="")
    gp.add_argument("--device", default="auto")
    gp.add_argument("--temperature", type=float, default=0.8)
    gp.add_argument("--top-k", type=int, default=50)
    gp.add_argument("--top-p", type=float, default=0.95)
    gp.add_argument("--max-new-tokens", type=int, default=200)
    gp.set_defaults(func=cmd_generate)


def add_info_args(ip: argparse.ArgumentParser) -> None:
    ip.add_argument("--ckpt", required=True)
    ip.set_defaults(func=cmd_info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="chat with a trained checkpoint")
    sub = parser.add_subparsers(dest="cmd", required=True)
    add_chat_args(sub.add_parser("chat", help="interactive chat REPL"))
    add_talk_args(sub.add_parser("talk", help="scripted multi-turn (stdin)"))
    add_generate_args(sub.add_parser("generate", help="raw completion"))
    add_info_args(sub.add_parser("info", help="print checkpoint metadata"))
    args = parser.parse_args()
    args.func(args)
