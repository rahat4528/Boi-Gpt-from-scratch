# BoiGPT Model Card

## Overview
BoiGPT is an educational, pure-PyTorch implementation of the GPT-2 decoder-only Transformer architecture. It spans three model variants built around the same custom `GPTModel` class (`LayerNorm`, `GELU`, `FeedForward`, causal `MultiHeadAttention`, and tied token/output embeddings):

1. **From scratch (Gutenberg)** — Trained from random initialization on 20 public-domain English books from Project Gutenberg (`~3.17M` GPT-2 BPE tokens), 256-token context window by default (`124M` or `30M` fast preset).
2. **Pretrained GPT-2 (OpenAI weights)** — OpenAI's GPT-2 Small (`124M`) or Medium (`355M`) weights converted from Conv1D `safetensors` into our pure-PyTorch `GPTModel` (`qkv_bias=True`, 1,024-token context).
3. **Instruction-tuned** — Pretrained (or from-scratch) `GPTModel` fine-tuned in Alpaca prompt format with prompt-masked cross-entropy loss (`ignore_index=-100`).

## Intended Use
- Learning and inspecting every layer of a GPT-2 Transformer from scratch in pure PyTorch.
- Comparing from-scratch pretraining on a small domain corpus against large-scale WebText pretraining and supervised instruction fine-tuning.
- Lightweight local or notebook experimentation and interactive demos via `app.py`.

Not intended for production deployment, factual lookup, medical/legal/financial advice, or safety-critical applications.

## Training Data & Licensing Caveats
- **Gutenberg Books (`data/fetch_books.py`)**: The 20 English novels are in the public domain in the United States. Readers outside the US should verify copyright status in their jurisdiction before redistribution.
- **OpenAI Pretrained GPT-2 (`src/pretrained.py`)**: Originally released by OpenAI under the MIT License (trained on WebText).
- **Instruction Data (`src/instruct.py`)**:
  - `raschka`: Educational instruction dataset from Sebastian Raschka's *Build a Large Language Model (From Scratch)* repository.
  - `alpaca-cleaned`: Cleaned Stanford Alpaca dataset (CC BY-NC 4.0 / non-commercial research caveats apply to upstream Alpaca data).

## Limitations, Bias & Safety
- **Small-corpus overfitting**: From-scratch training on ~3M tokens with 124M parameters memorizes training passages rapidly and has limited world knowledge or modern vocabulary.
- **Historical & Web biases**: Both 19th/early-20th-century Project Gutenberg literature and WebText reflect societal biases present in those texts and may generate biased, outdated, or inaccurate statements.
- **Hallucinations**: Small GPT-2 models (124M–355M) frequently fabricate facts, citations, or calculations even after instruction fine-tuning.

## How to Load Weights with This Repo
```python
from src.pretrained import build_pretrained_model

model = build_pretrained_model(size="small", context_length=1024)
```
Or load a saved Phase-1 / Phase-2 checkpoint:
```python
import torch
from src.model import GPTModel

ckpt = torch.load("checkpoints/instruct_gpt2.pth", map_location="cpu", weights_only=False)
model = GPTModel(ckpt["config"])
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

## Evaluation Metrics
All measured validation losses, perplexities, and qualitative comparisons are automatically recorded in [`reports/RESULTS.md`](reports/RESULTS.md) and [`reports/results.json`](reports/results.json) by running:
```bash
python -m src.evaluate --skip_missing
```
