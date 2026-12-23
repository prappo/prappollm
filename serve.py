#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local web chat in the browser (page lives in chat_ui.html).

 Usage:
   python serve.py --ckpt out/sft/best.pt
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Dict, List

from inference import ChatSession
from utils import count_params, human

WEB_CHAT_HTML = (Path(__file__).with_name("chat_ui.html")).read_text(encoding="utf-8")


class _StopGeneration(Exception):
    """Raised from the streaming callback when the browser disconnects (Stop button)."""


def cmd_serve(args) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    s = ChatSession(args.ckpt, args.device, args.system, temperature=args.temperature,
                    top_k=args.top_k, top_p=args.top_p,
                    repetition_penalty=args.repetition_penalty)
    s.max_history = args.memory if args.memory >= 0 else None
    lock = threading.Lock()                      # one model: generate one reply at a time
    histories: Dict[str, List[Dict[str, str]]] = {}
    active = {"sid": None}                       # whose conversation is in the KV cache
    max_new = max(1, min(args.max_new_tokens, s.cfg.max_seq_len // 2))
    page = (WEB_CHAT_HTML.replace("__TITLE__", html.escape(args.title))
            .replace("__TEMP__", f"{args.temperature:g}").encode("utf-8"))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"            # close after each reply => simple streaming

        def log_message(self, fmt, *a):          # keep the console quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> Dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 100_000:
                raise ValueError("request too large")
            data = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            return data

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")

        def do_POST(self):
            try:
                body = self._body()
            except (ValueError, json.JSONDecodeError):
                return self._send(400, "অনুরোধটি ঠিক নেই।".encode(), "text/plain; charset=utf-8")
            sid = str(body.get("session") or "default")[:64]

            if self.path == "/api/reset":
                with lock:
                    histories.pop(sid, None)
                    if active["sid"] == sid:
                        active["sid"] = None
                        s.reset()
                return self._send(200, b"{}", "application/json")
            if self.path != "/api/chat":
                return self._send(404, b"not found", "text/plain; charset=utf-8")

            msg = str(body.get("message") or "").strip()[:4000]
            if not msg:
                return self._send(400, "বার্তা খালি।".encode(), "text/plain; charset=utf-8")
            temp = body.get("temperature")

            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def on_token(piece: str) -> None:
                try:
                    self.wfile.write(piece.encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    raise _StopGeneration()

            with lock:
                if active["sid"] != sid:         # switch conversation: rebuild the cache
                    s.messages = list(histories.get(sid, []))
                    s._clear_cache()
                    active["sid"] = sid
                saved = dict(s.sampler)
                if isinstance(temp, (int, float)):
                    s.sampler["temperature"] = float(min(max(temp, 0.0), 2.0))
                try:
                    s.generate(msg, max_new_tokens=max_new, stream=False, on_token=on_token)
                except _StopGeneration:          # user pressed Stop: drop the unfinished turn
                    if s.messages and s.messages[-1]["role"] == "user":
                        s.messages.pop()
                    s._clear_cache()
                except Exception as e:           # keep the server alive on any model error
                    s.reset()
                    histories.pop(sid, None)
                    active["sid"] = None
                    try:
                        self.wfile.write(f"\n[ত্রুটি] {e}".encode("utf-8"))
                    except OSError:
                        pass
                finally:
                    s.sampler = saved
                if active["sid"] == sid:
                    histories[sid] = list(s.messages)
                    while len(histories) > 200:  # forget the oldest conversations
                        histories.pop(next(iter(histories)))

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    total, _ = count_params(s.model)
    print(f"  {args.title}  |  {human(total)} params  |  {s.device}", flush=True)
    print(f"  Open  http://{args.host}:{args.port}  in your browser   (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBye!")
    finally:
        server.server_close()


def add_args(sv: argparse.ArgumentParser) -> None:
    sv.add_argument("--ckpt", required=True)
    sv.add_argument("--device", default="auto")
    sv.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this computer")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--title", default="শাপলা")
    sv.add_argument("--system", default="", help="system prompt (empty matches SFT data)")
    sv.add_argument("--temperature", type=float, default=0.7)
    sv.add_argument("--top-k", type=int, default=50)
    sv.add_argument("--top-p", type=float, default=0.95)
    sv.add_argument("--repetition-penalty", type=float, default=1.1)
    sv.add_argument("--max-new-tokens", type=int, default=256)
    sv.add_argument("--memory", type=int, default=1,
                    help="previous exchanges kept as context (-1 = all that fit)")
    sv.set_defaults(func=cmd_serve)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="local web chat in the browser")
    add_args(parser)
    cmd_serve(parser.parse_args())
