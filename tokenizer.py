#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Byte-level BPE tokenizer, trained from scratch."""
from __future__ import annotations

import heapq
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from utils import human, log


try:                                    # `regex` supports \p{L}; stdlib `re` does not
    import regex as _re                # type: ignore
    # \p{M} (combining marks) keeps words in Bangla, Hindi, Arabic, etc. whole:
    # vowel signs / virama are marks, not letters. No effect on plain English.
    PRETOKENIZE_RE = _re.compile(
        r"'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+"
    )
except ImportError:                    # pragma: no cover
    PRETOKENIZE_RE = re.compile(
        r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
    )


def bytes_to_unicode() -> Tuple[Dict[int, str], Dict[str, int]]:
    """Map every byte (0-255) to a printable unicode char (GPT-2 style)."""
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {c: b for b, c in b2u.items()}
    return b2u, u2b


class BPETokenizer:
    """Byte-level BPE with special tokens. Trained from scratch, fully portable."""

    _CACHE_MAX = 200_000

    def __init__(self, vocab: Dict[str, int], merges: Sequence[Sequence[str]],
                 special_tokens: Optional[List[str]] = None, name: str = "bpe"):
        self.vocab = dict(vocab)
        self.inv_vocab = {i: t for t, i in self.vocab.items()}
        self.merges = [(m[0], m[1]) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.special_tokens = [t for t in (special_tokens or []) if t in self.vocab]
        self.special_to_id = {t: self.vocab[t] for t in self.special_tokens}
        self.name = name

        self.b2u, self.u2b = bytes_to_unicode()
        # raw bytes of every token id (used by decode and streaming)
        self._id_bytes: Dict[int, bytes] = {}
        for t, i in self.vocab.items():
            if t in self.special_to_id:
                self._id_bytes[i] = t.encode("utf-8")
            else:
                try:
                    self._id_bytes[i] = bytes(self.u2b[c] for c in t)
                except KeyError:
                    self._id_bytes[i] = t.encode("utf-8")
        if self.special_tokens:
            esc = sorted(self.special_tokens, key=len, reverse=True)
            self._special_re = re.compile("|".join(re.escape(s) for s in esc))
        else:
            self._special_re = None
        self._cache: Dict[str, List[int]] = {}

        self.unk_id = self.special_to_id.get("<|unk|>")
        self.pad_id = self.special_to_id.get("<|pad|>", 0)
        self.bos_id = self.special_to_id.get("<|bos|>", self.special_to_id.get("<|begin_of_text|>"))
        self.eos_id = self.special_to_id.get("<|eos|>", self.special_to_id.get("<|end_of_text|>"))

    # ------------------------------- training ---------------------------------
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 8000,
              special_tokens: Optional[List[str]] = None, max_chars: int = 200_000_000,
              verbose: bool = True) -> "BPETokenizer":
        """Incremental BPE: pair counts are updated only for words touched by a merge."""
        special_tokens = list(special_tokens or [])
        target = vocab_size - len(special_tokens)
        if target < 256:
            raise ValueError(f"vocab_size must be >= {256 + len(special_tokens)}")
        b2u, _ = bytes_to_unicode()

        # 1) count pre-tokenized words (raw text -> regex -> utf-8 bytes)
        word_counts: Counter = Counter()
        n_chars = 0
        for text in texts:
            n_chars += len(text)
            word_counts.update(PRETOKENIZE_RE.findall(text))
            if n_chars >= max_chars:
                break
        if verbose:
            log(f"BPE: {human(n_chars)} chars, {human(len(word_counts))} distinct words")

        # 2) base vocab = 256 bytes; symbol id == byte value
        id_to_str: List[str] = [b2u[b] for b in range(256)]
        str_to_id: Dict[str, int] = {s: i for i, s in enumerate(id_to_str)}
        words: List[List[int]] = [list(w.encode("utf-8")) for w in word_counts]
        freqs: List[int] = list(word_counts.values())
        del word_counts

        pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        where: Dict[Tuple[int, int], set] = defaultdict(set)
        for wi, w in enumerate(words):
            f = freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] += f
                where[p].add(wi)
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        # 3) greedy merge loop
        merges: List[Tuple[str, str]] = []
        t0 = time.time()
        while len(id_to_str) < target and heap:
            negc, pair = heapq.heappop(heap)
            cur = pair_counts.get(pair, 0)
            if cur <= 0 or -negc != cur:         # stale heap entry
                continue
            a, b = pair
            new_str = id_to_str[a] + id_to_str[b]
            new_id = str_to_id.get(new_str)
            if new_id is None:
                new_id = len(id_to_str)
                id_to_str.append(new_str)
                str_to_id[new_str] = new_id
            merges.append((id_to_str[a], id_to_str[b]))

            touched = set()
            for wi in where.pop(pair, ()):
                w, f = words[wi], freqs[wi]
                for p in zip(w, w[1:]):
                    pair_counts[p] -= f
                    touched.add(p)
                out, i, n = [], 0, len(w)
                while i < n:
                    if i < n - 1 and w[i] == a and w[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                words[wi] = out
                for p in zip(out, out[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
                    touched.add(p)
            pair_counts.pop(pair, None)
            for p in touched:
                c = pair_counts.get(p, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, p))
                else:
                    pair_counts.pop(p, None)
                    where.pop(p, None)
            if verbose and len(merges) % 500 == 0:
                log(f"  merges {len(merges)}  vocab {len(id_to_str)}  ({time.time()-t0:.0f}s)")

        # 4) special tokens last
        vocab = {s: i for i, s in enumerate(id_to_str)}
        for tok in special_tokens:
            if tok not in vocab:
                vocab[tok] = len(vocab)
        if verbose:
            log(f"BPE done: {len(vocab)} tokens, {len(merges)} merges, {time.time()-t0:.0f}s")
        return cls(vocab, merges, special_tokens)

    # ------------------------------- encoding ---------------------------------
    def _merge(self, word: List[str]) -> List[str]:
        while len(word) > 1:
            best_rank, best_i = None, -1
            for i in range(len(word) - 1):
                r = self.ranks.get((word[i], word[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_i < 0:
                break
            word[best_i:best_i + 2] = [word[best_i] + word[best_i + 1]]
        return word

    def _encode_word(self, word: str) -> List[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        symbols = self._merge([self.b2u[b] for b in word.encode("utf-8")])
        fallback = self.unk_id if self.unk_id is not None else 0
        ids = [self.vocab.get(s, fallback) for s in symbols]
        if len(self._cache) >= self._CACHE_MAX:
            self._cache.clear()
        self._cache[word] = ids
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False,
               allow_special: bool = True) -> List[int]:
        """Encode text. With allow_special=False, special-token strings are plain text."""
        ids: List[int] = []
        if add_bos and self.bos_id is not None:
            ids.append(self.bos_id)
        if allow_special and self._special_re is not None:
            pos = 0
            for m in self._special_re.finditer(text):
                if m.start() > pos:
                    for w in PRETOKENIZE_RE.findall(text[pos:m.start()]):
                        ids.extend(self._encode_word(w))
                ids.append(self.special_to_id[m.group()])
                pos = m.end()
            text = text[pos:]
        for w in PRETOKENIZE_RE.findall(text):
            ids.extend(self._encode_word(w))
        if add_eos and self.eos_id is not None:
            ids.append(self.eos_id)
        return ids

    def token_bytes(self, i: int) -> bytes:
        return self._id_bytes.get(int(i), b"")

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        special = set(self.special_to_id.values()) if skip_special else set()
        data = b"".join(self._id_bytes.get(int(i), b"") for i in ids if int(i) not in special)
        return data.decode("utf-8", errors="replace")

    # -------------------------------- io --------------------------------------
    def to_dict(self) -> Dict:
        return {"version": 2, "name": self.name, "vocab": self.vocab,
                "merges": [list(m) for m in self.merges],
                "special_tokens": self.special_tokens}

    @classmethod
    def from_dict(cls, d: Dict) -> "BPETokenizer":
        vocab = {k: int(v) for k, v in d["vocab"].items()}
        return cls(vocab, d["merges"], d.get("special_tokens", []), d.get("name", "bpe"))

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @property
    def vocab_size(self) -> int:
        return max(self.inv_vocab) + 1 if self.inv_vocab else 0
