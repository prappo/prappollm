# PrappoLLM

A complete small LLM — tokenizer, model, pretraining, chat fine-tuning (SFT) and chat UI — in pure PyTorch.

Model: decoder-only transformer with RMSNorm, rotary embeddings (RoPE), grouped-query attention, SwiGLU MLP and a KV cache for fast generation. Tokenizer: byte-level BPE trained from scratch.

## Setup

```bash
pip install -r requirements.txt
```

## Pipeline

```bash
# 1) train a tokenizer + pack the pretraining corpus (.txt / .md / .jsonl / .csv with a "text" column)
python main.py prepare --data corpus.txt --out data/pretrain

# 2) pretrain
python main.py train --mode pretrain --data data/pretrain --out out/pretrain --preset small

# 3) pack chat data with the same tokenizer
python main.py prepare --mode sft --data chat.jsonl --out data/sft \
                       --tokenizer data/pretrain/tokenizer.json

# 4) fine-tune for chat
python main.py train --mode sft --data data/sft --out out/sft --init out/pretrain/best.pt

# 5) chat in the terminal, or in the browser
python main.py chat  --ckpt out/sft/best.pt
python main.py serve --ckpt out/sft/best.pt      # http://127.0.0.1:8000
```

SFT data: JSONL / JSON with `{"messages": [...]}`, ShareGPT `{"conversations": [...]}` or Alpaca `{"instruction", "input", "output"}`.

Every step can also be run from its own file, e.g. `python train.py --mode pretrain ...`. Use `python main.py <command> --help` for all options.

## Files

| File | Purpose |
|---|---|
| `main.py` | single CLI entry point |
| `data_prep.py` | tokenizer training + data packing (`prepare`) |
| `train.py` | training loop (`train`) |
| `tokenizer.py` | byte-level BPE tokenizer |
| `config.py` | model config + size presets (tiny … xl) |
| `model.py` | the transformer |
| `chat_template.py` | chat format + chat-data loaders |
| `dataset.py` | training batch loaders |
| `sampling.py` | temperature / top-k / top-p / min-p sampling |
| `inference.py` | `ChatSession` with KV cache |
| `chat.py` | `chat`, `talk`, `generate`, `info` commands |
| `serve.py`, `chat_ui.html` | local web chat |
| `utils.py` | shared constants + helpers |
