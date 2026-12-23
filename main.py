#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 PrappoLLM : a complete LLM (train + chat) in pure PyTorch
================================================================================
 Pipeline:
   1) python main.py prepare --data corpus.txt --out data/pretrain
        # trains a byte-level BPE tokenizer + packs tokens
   2) python main.py train   --mode pretrain --data data/pretrain --out out/pretrain
   3) python main.py prepare --mode sft --data chat.jsonl --out data/sft \
                                       --tokenizer data/pretrain/tokenizer.json
   4) python main.py train   --mode sft --data data/sft --out out/sft \
                                       --init out/pretrain/best.pt
   5) python main.py chat    --ckpt out/sft/best.pt

 Each step can also be run from its own file, e.g. `python train.py ...`.

 Files:
   utils.py          constants + small helpers
   tokenizer.py      byte-level BPE tokenizer
   config.py         ModelConfig + presets
   model.py          the transformer
   chat_template.py  chat format + chat-data loaders
   data_prep.py      tokenizer training + data packing   (prepare)
   dataset.py        batch loaders for training
   train.py          training loop                       (train)
   sampling.py       token sampling
   inference.py      ChatSession with KV cache
   chat.py           chat / talk / generate / info commands
   serve.py          local web chat (+ chat_ui.html)     (serve)

 Dependencies:  pip install torch numpy      (optional: `regex` for better BPE)
================================================================================
"""
from __future__ import annotations

import argparse

import chat
import data_prep
import serve
import train


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PrappoLLM: train and chat with your own LLM")
    sub = p.add_subparsers(dest="cmd", required=True)
    data_prep.add_args(sub.add_parser("prepare", help="train tokenizer + pack dataset"))
    train.add_args(sub.add_parser("train", help="pretrain or SFT"))
    chat.add_chat_args(sub.add_parser("chat", help="interactive chat REPL"))
    chat.add_talk_args(sub.add_parser("talk", help="scripted multi-turn (stdin)"))
    chat.add_generate_args(sub.add_parser("generate", help="raw completion"))
    serve.add_args(sub.add_parser("serve", help="local web chat in the browser"))
    chat.add_info_args(sub.add_parser("info", help="print checkpoint metadata"))
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
