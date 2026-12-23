#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data preparation: train the tokenizer and pack pretrain / SFT data.

 Usage:
   python data_prep.py --data corpus.txt --out data/pretrain
   python data_prep.py --mode sft --data chat.jsonl --out data/sft \\
                                 --tokenizer data/pretrain/tokenizer.json
"""
from __future__ import annotations

import argparse
import csv
import sys
import json
import random
import time
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

import numpy as np

from chat_template import ChatTemplate, load_conversations
from tokenizer import BPETokenizer
from utils import SPECIAL_TOKENS, _token_dtype, human, log


PRETRAIN_EXTS = ("*.txt", "*.md", "*.jsonl", "*.csv")
SFT_EXTS = ("*.jsonl", "*.json")


def _collect_files(p: Path, exts: Sequence[str]) -> List[Path]:
    if p.is_file():
        return [p]
    out: List[Path] = []
    for e in exts:
        out.extend(sorted(p.rglob(e)))
    return out


def _iter_pretrain_chunks(files: List[Path], chunk_chars: int = 1 << 20
                          ) -> Iterator[Tuple[str, bool]]:
    """Yield (text_chunk, starts_new_document). Text files are one document each and are
    read in ~1MB chunks split on line boundaries; .jsonl lines with a "text" field are one
    document each. .csv rows (a "text" column, optional "title") are one document each."""
    for fp in files:
        if fp.suffix == ".csv":                 # one document per row, "text" column
            csv.field_size_limit(sys.maxsize)
            skipped = 0
            with open(fp, "r", encoding="utf-8", errors="ignore", newline="") as f:
                for row in csv.DictReader(f):
                    text = (row.get("text") or "").strip()
                    if not text:
                        skipped += 1
                        continue
                    title = (row.get("title") or "").strip()
                    yield (f"{title}\n\n{text}" if title else text), True
            if skipped:
                log(f"  {fp}: skipped {skipped} rows without a 'text' column value")
            continue
        if fp.suffix == ".jsonl":
            skipped = 0
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        text = json.loads(line).get("text")
                    except (json.JSONDecodeError, AttributeError):
                        text = None
                    if isinstance(text, str) and text:
                        yield text, True
                    else:
                        skipped += 1
            if skipped:
                log(f"  {fp}: skipped {skipped} lines without a 'text' field")
            continue
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            buf, size, first = [], 0, True
            for line in f:
                buf.append(line)
                size += len(line)
                if size >= chunk_chars:
                    yield "".join(buf), first
                    buf, size, first = [], 0, False
            if buf:
                yield "".join(buf), first


def _write_meta(out: Path, mode: str, meta: Dict) -> None:
    (out / f"{mode}_meta.json").write_text(json.dumps(meta, indent=2))


def _read_meta(data_dir: Path, mode: str) -> Dict:
    for name in (f"{mode}_meta.json", "meta.json"):      # meta.json = legacy layout
        p = data_dir / name
        if p.exists():
            meta = json.loads(p.read_text())
            if meta.get("mode", mode) == mode:
                return meta
    raise SystemExit(f"No prepared {mode} data in {data_dir}. Run:\n"
                     f"  python main.py prepare --mode {mode} --data <path> --out {data_dir}")


def prepare(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    if not data.exists():
        raise SystemExit(f"--data path not found: {data}")
    tok_path = out / "tokenizer.json"

    if args.tokenizer:
        tok = BPETokenizer.load(args.tokenizer)
        if Path(args.tokenizer).resolve() != tok_path.resolve():
            tok.save(tok_path)
        log(f"Using tokenizer {args.tokenizer} (vocab={tok.vocab_size})")
    elif tok_path.exists() and not args.force:
        tok = BPETokenizer.load(tok_path)
        log(f"Tokenizer exists: {tok_path} (vocab={tok.vocab_size}); use --force to retrain")
    else:
        log("Training byte-level BPE tokenizer ...")
        if args.mode == "pretrain":
            files = _collect_files(data, PRETRAIN_EXTS)
            if not files:
                raise SystemExit(f"No text files found in {data}")
            texts: Iterable[str] = (chunk for chunk, _ in _iter_pretrain_chunks(files))
        else:
            log("  note: for SFT you normally want --tokenizer <pretrain tokenizer.json> so "
                "the vocabulary matches the pretrained model")
            files = _collect_files(data, SFT_EXTS)
            if not files:
                raise SystemExit(f"No .jsonl/.json files found in {data}")
            texts = (m["content"] for fp in files for conv in load_conversations(fp)
                     for m in conv if m.get("content"))
        tok = BPETokenizer.train(texts, vocab_size=args.vocab_size, special_tokens=SPECIAL_TOKENS)
        tok.save(tok_path)
        log(f"Saved tokenizer -> {tok_path} (vocab={tok.vocab_size})")

    if args.mode == "pretrain":
        _prepare_pretrain(tok, data, out)
    else:
        _prepare_sft(tok, data, out, args.seq_len)


def _prepare_pretrain(tok: BPETokenizer, data: Path, out: Path) -> None:
    files = _collect_files(data, PRETRAIN_EXTS)
    if not files:
        raise SystemExit(f"No text files found in {data}")
    dtype = _token_dtype(tok.vocab_size)
    bin_path = out / "tokens.bin"
    n, n_docs, in_doc = 0, 0, False
    t0 = time.time()
    with open(bin_path, "wb") as raw:
        buf: List[int] = []
        last_fp = None
        for fp in files:
            if fp != last_fp:
                log(f"Tokenizing {fp}")
                last_fp = fp
            for chunk, new_doc in _iter_pretrain_chunks([fp]):
                if new_doc:
                    if in_doc and tok.eos_id is not None:
                        buf.append(tok.eos_id)
                    if tok.bos_id is not None:
                        buf.append(tok.bos_id)
                    in_doc = True
                    n_docs += 1
                buf.extend(tok.encode(chunk, allow_special=False))
                if len(buf) >= 1 << 20:
                    raw.write(np.asarray(buf, dtype=dtype).tobytes())
                    n += len(buf)
                    buf = []
        if in_doc and tok.eos_id is not None:
            buf.append(tok.eos_id)
        if buf:
            raw.write(np.asarray(buf, dtype=dtype).tobytes())
            n += len(buf)
    meta = {"mode": "pretrain", "file": bin_path.name, "n_tokens": int(n),
            "dtype": dtype.name, "tokenizer": "tokenizer.json", "n_documents": n_docs}
    _write_meta(out, "pretrain", meta)
    log(f"Packed {human(n)} tokens from {n_docs} documents -> {bin_path} "
        f"({time.time()-t0:.0f}s)")


def _prepare_sft(tok: BPETokenizer, data: Path, out: Path, seq_len: int, seed: int = 0) -> None:
    files = _collect_files(data, SFT_EXTS)
    if not files:
        raise SystemExit(f"No .jsonl/.json files found in {data}")
    dtype = _token_dtype(tok.vocab_size)
    end_id = tok.special_to_id[ChatTemplate.EOT]
    convs: List[Tuple[List[int], List[int]]] = []
    n_skipped = 0
    for fp in files:
        log(f"Encoding {fp}")
        for conv in load_conversations(fp):
            if not any(m["role"] == "assistant" and m["content"].strip() for m in conv):
                n_skipped += 1
                continue
            ids, mask = ChatTemplate.encode(tok, conv, add_bos=True)
            convs.append((ids + [end_id], mask + [0]))
    if not convs:
        raise SystemExit("No usable conversations (each needs a non-empty assistant turn).")
    # Shuffle across files before packing: otherwise a small file listed last (e.g. identity
    # examples) lands entirely in the final blocks, which become the validation split.
    random.Random(seed).shuffle(convs)
    n_conv = len(convs)
    all_ids: List[int] = [t for ids, _ in convs for t in ids]
    all_mask: List[int] = [m for _, mask in convs for m in mask]
    del convs

    # pack conversations into fixed-length blocks; pad the final partial block
    rem = len(all_ids) % seq_len
    if rem:
        pad = seq_len - rem
        all_ids.extend([tok.pad_id] * pad)
        all_mask.extend([0] * pad)
    n_blocks = len(all_ids) // seq_len
    ids_arr = np.asarray(all_ids, dtype=dtype).reshape(n_blocks, seq_len)
    mask_arr = np.asarray(all_mask, dtype=np.uint8).reshape(n_blocks, seq_len)

    np.save(out / "sft_ids.npy", ids_arr)
    np.save(out / "sft_mask.npy", mask_arr)
    meta = {"mode": "sft", "ids_file": "sft_ids.npy", "mask_file": "sft_mask.npy",
            "n_tokens": int(ids_arr.size), "n_blocks": int(n_blocks), "seq_len": seq_len,
            "dtype": dtype.name, "tokenizer": "tokenizer.json", "n_conversations": n_conv,
            "n_trainable_tokens": int(mask_arr.sum())}
    _write_meta(out, "sft", meta)
    log(f"SFT data: {n_conv} conversations ({n_skipped} skipped), {human(ids_arr.size)} tokens, "
        f"{n_blocks} blocks of {seq_len}")


def add_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--data", required=True, help="file or directory")
    sp.add_argument("--out", default="data")
    sp.add_argument("--mode", choices=["pretrain", "sft"], default="pretrain")
    sp.add_argument("--tokenizer", default="", help="reuse an existing tokenizer.json")
    sp.add_argument("--vocab-size", type=int, default=8000)
    sp.add_argument("--seq-len", type=int, default=1025,
                    help="SFT block length (model context = seq_len - 1)")
    sp.add_argument("--force", action="store_true", help="retrain the tokenizer")
    sp.set_defaults(func=prepare)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train tokenizer + pack dataset")
    add_args(parser)
    prepare(parser.parse_args())
