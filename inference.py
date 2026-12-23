#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inference: ChatSession with KV cache (chat + raw completion)."""
from __future__ import annotations

import codecs
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch

from chat_template import ChatTemplate
from config import ModelConfig
from model import LLM
from sampling import sample_tokens
from tokenizer import BPETokenizer
from utils import DEFAULT_SYSTEM_PROMPT, _clean_state_dict, get_device


def _load_tokenizer_for_ckpt(ck: Dict, ckpt_path: str) -> BPETokenizer:
    if ck.get("tokenizer"):
        return BPETokenizer.from_dict(ck["tokenizer"])
    candidates = [Path(ckpt_path).parent / "tokenizer.json"]
    data_dir = (ck.get("train_config") or {}).get("data")
    if data_dir:
        candidates.append(Path(data_dir) / "tokenizer.json")
    for p in candidates:
        if p.exists():
            return BPETokenizer.load(p)
    raise SystemExit(f"tokenizer.json not found (looked in: {', '.join(map(str, candidates))})")


class ChatSession:
    REP_WINDOW = 256          # repetition penalty looks at the last N generated tokens

    def __init__(self, ckpt_path: str, device_pref: str = "auto",
                 system_prompt: str = DEFAULT_SYSTEM_PROMPT, **sampler_kwargs):
        self.device = get_device(device_pref)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ModelConfig(**ck["model_config"])
        self.cfg.dropout = 0.0
        self.tok = _load_tokenizer_for_ckpt(ck, ckpt_path)
        self.model = LLM(self.cfg)
        self.model.load_state_dict(_clean_state_dict(ck["model"]))
        self.model.to(self.device).eval()
        del ck
        self.sampler = dict(temperature=0.8, top_k=50, top_p=0.95, min_p=0.0,
                            repetition_penalty=1.1)
        self.sampler.update({k: v for k, v in sampler_kwargs.items()
                             if k in self.sampler and v is not None})
        sid = self.tok.special_to_id
        self.eot_id = sid[ChatTemplate.EOT_ID]
        self.chat_stop_ids = {sid[t] for t in (ChatTemplate.EOT_ID, ChatTemplate.EOT,
                                               "<|eos|>", ChatTemplate.H_START) if t in sid}
        self.text_stop_ids = {sid[t] for t in (ChatTemplate.EOT, "<|eos|>") if t in sid}
        self.ban_ids = torch.tensor([sid[t] for t in ("<|pad|>", "<|unk|>", "<|bos|>",
                                                      ChatTemplate.BOS, ChatTemplate.H_END)
                                     if t in sid], dtype=torch.long, device=self.device)
        self.newline_ids = self.tok.encode("\n")
        self.system_prompt = system_prompt
        # how many previous user/assistant exchanges to keep as context (None = all that fit).
        # Small models copy their own earlier replies (e.g. a refusal), so less can be better.
        self.max_history: Optional[int] = None
        self.messages: List[Dict[str, str]] = []
        self._clear_cache()

    # ---------------- low level ----------------
    def _clear_cache(self) -> None:
        self.past_kv = None
        self.n_cached = 0
        self.last_logits: Optional[torch.Tensor] = None

    @torch.no_grad()
    def _feed(self, ids: List[int]) -> None:
        if not ids:
            return
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        logits, _, self.past_kv = self.model(x, past_kv=self.past_kv, use_cache=True)
        self.last_logits = logits[0, -1]
        self.n_cached += len(ids)

    def _next_token(self, history: List[int]) -> int:
        logits = self.last_logits.clone()
        if self.ban_ids.numel():
            logits[self.ban_ids] = float("-inf")
        return sample_tokens(logits, history=history[-self.REP_WINDOW:], **self.sampler)

    def reset(self) -> None:
        self.messages = []
        self._clear_cache()

    def set_system(self, prompt: str) -> None:
        self.system_prompt = prompt
        self.reset()

    # ---------------- generation ----------------
    def _rebuild(self, reserve: int) -> None:
        """Re-encode the conversation from scratch, dropping the oldest turns if needed."""
        self._clear_cache()
        max_ctx = self.cfg.max_seq_len
        sys_msgs = [{"role": "system", "content": self.system_prompt}] if self.system_prompt else []
        msgs = list(self.messages)
        while True:
            ids, _ = ChatTemplate.encode(self.tok, sys_msgs + msgs, add_bos=True,
                                         add_generation_prompt=True)
            if len(ids) + reserve <= max_ctx or len(msgs) <= 1:
                break
            msgs = msgs[1:]
            while len(msgs) > 1 and msgs[0]["role"] != "user":
                msgs = msgs[1:]
        # prefer a shorter reply over cutting the prompt; truncate only as a last resort
        min_room = min(reserve, max(1, max_ctx // 8))
        limit = max(1, max_ctx - min_room)
        if len(ids) > limit:
            print("\n[warn] prompt longer than the context window; truncating from the left",
                  file=sys.stderr)
            ids = ids[-limit:]
        self.messages = msgs
        self._feed(ids)

    def generate(self, user_text: str, max_new_tokens: int = 256,
                 stream: bool = True, on_token=None) -> str:
        max_ctx = self.cfg.max_seq_len
        reserve = max(1, min(max_new_tokens, max_ctx // 2))
        msg = {"role": "user", "content": user_text}
        self.messages.append(msg)
        if self.max_history is not None:
            keep = 2 * max(0, self.max_history) + 1          # previous exchanges + this question
            if len(self.messages) > keep:
                self.messages = self.messages[-keep:]
                self._clear_cache()                          # forces a rebuild without old turns
        turn, _ = ChatTemplate.encode(self.tok, [msg], add_bos=False, add_generation_prompt=True)
        if self.n_cached == 0 or self.n_cached + len(turn) + reserve > max_ctx:
            self._rebuild(reserve)
        else:
            self._feed(turn)

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        def emit(piece: str) -> None:
            if not piece:
                return
            if on_token:
                on_token(piece)
            elif stream:
                sys.stdout.write(piece)
                sys.stdout.flush()

        out_ids: List[int] = []
        for _ in range(max_new_tokens):
            if self.n_cached >= max_ctx:
                break
            nxt = self._next_token(out_ids)
            if nxt in self.chat_stop_ids:
                break
            out_ids.append(nxt)
            emit(decoder.decode(self.tok.token_bytes(nxt)))
            self._feed([nxt])
        emit(decoder.decode(b"", final=True))
        if stream and not on_token:
            print()

        reply = self.tok.decode(out_ids).strip()
        self.messages.append({"role": "assistant", "content": reply})
        close = [self.eot_id] + self.newline_ids          # close the turn like in training
        if self.n_cached + len(close) <= max_ctx:
            self._feed(close)
        else:
            self._clear_cache()                           # rebuilt on the next turn
        return reply

    @torch.no_grad()
    def complete(self, prompt: str, max_new_tokens: int = 200, **overrides) -> str:
        """Raw text completion (no chat template), using the KV cache."""
        saved = dict(self.sampler)
        self.sampler.update({k: v for k, v in overrides.items()
                             if k in self.sampler and v is not None})
        try:
            max_ctx = self.cfg.max_seq_len
            ids = self.tok.encode(prompt, add_bos=True, allow_special=False)
            ids = ids[-max(1, max_ctx - min(max_new_tokens, max_ctx // 2)):]
            self._clear_cache()
            self._feed(ids)
            out: List[int] = []
            for _ in range(max_new_tokens):
                if self.n_cached >= max_ctx:
                    break
                nxt = self._next_token(out)
                if nxt in self.text_stop_ids:
                    break
                out.append(nxt)
                self._feed([nxt])
            return prompt + self.tok.decode(out)
        finally:
            self.sampler = saved
            self._clear_cache()
