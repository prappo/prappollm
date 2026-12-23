#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chat template (shared by SFT data and inference) and chat-data loaders."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

from tokenizer import BPETokenizer
from utils import log


class ChatTemplate:
    """Llama-3-ish role template. ONE encoder is used for SFT data and for inference,
    so the token boundaries the model sees at chat time match training exactly."""

    BOS = "<|begin_of_text|>"
    EOT = "<|end_of_text|>"
    H_START = "<|start_header_id|>"
    H_END = "<|end_header_id|>"
    EOT_ID = "<|eot_id|>"

    @classmethod
    def header(cls, role: str) -> str:
        return f"{cls.H_START}{role}{cls.H_END}\n\n"

    @classmethod
    def encode(cls, tok: BPETokenizer, messages: List[Dict[str, str]], add_bos: bool = True,
               add_generation_prompt: bool = False) -> Tuple[List[int], List[int]]:
        """Returns (ids, loss_mask); mask = 1 on assistant content + its <|eot_id|>."""
        ids: List[int] = []
        mask: List[int] = []
        eot = tok.special_to_id[cls.EOT_ID]
        nl = tok.encode("\n")
        if add_bos:
            ids.append(tok.special_to_id[cls.BOS])
            mask.append(0)
        for m in messages:
            role = (m.get("role") or "user").strip()
            content = (m.get("content") or "").strip()
            head = tok.encode(cls.header(role))
            ids += head
            mask += [0] * len(head)
            body = tok.encode(content, allow_special=False) + [eot]
            ids += body
            mask += [1 if role == "assistant" else 0] * len(body)
            ids += nl
            mask += [0] * len(nl)
        if add_generation_prompt:
            head = tok.encode(cls.header("assistant"))
            ids += head
            mask += [0] * len(head)
        return ids, mask


def load_conversations(path: Path) -> Iterator[List[Dict[str, str]]]:
    """Supports JSONL of {'messages':[...]} / ShareGPT {'conversations':[...]} / Alpaca,
    or a JSON file holding a list of those."""
    with open(path, "r", encoding="utf-8-sig") as f:
        head = f.read(4096).lstrip()
        f.seek(0)
        if head.startswith("["):
            for conv in json.load(f):
                yield _normalize(conv)
            return
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                log(f"  skipping {path}:{lineno}: bad JSON ({e})")
                continue
            yield _normalize(obj)


_ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
             "bot": "assistant", "model": "assistant", "system": "system"}


def _normalize(obj: Dict) -> List[Dict[str, str]]:
    if "messages" in obj:
        return [{"role": _ROLE_MAP.get(m.get("role", "user"), m.get("role", "user")),
                 "content": m.get("content") or ""} for m in obj["messages"]]
    if "conversations" in obj:
        out = []
        for c in obj["conversations"]:
            role = _ROLE_MAP.get(c.get("from", c.get("role", "user")), "user")
            out.append({"role": role, "content": c.get("value", c.get("content", "")) or ""})
        return out
    if "instruction" in obj:
        msgs = []
        if obj.get("system"):
            msgs.append({"role": "system", "content": obj["system"]})
        user = obj["instruction"] + (("\n" + obj["input"]) if obj.get("input") else "")
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": obj.get("output", "")})
        return msgs
    raise ValueError(f"Unrecognized chat sample keys: {list(obj)}")
