# Boi-GPT Studio — Anticipated Judge Q&A

**Q1: Why implement GPT-2 from scratch instead of calling Hugging Face `transformers`?**
A: Our goal is full glass-box transparency and educational mastery. Every operation—from `LayerNorm` biased variance and `tanh`-GELU to `Q @ K^T / sqrt(d_k)` causal masking and `Conv1D` weight transposition—is implemented explicitly in pure PyTorch primitives (`nn.Linear`, `nn.Embedding`, `nn.Parameter`), making every tensor shape and intermediate attention matrix directly inspectable.

**Q2: How do you hit ~123.8M parameters for GPT-2 Small instead of ~163M?**
A: Weight tying (`out_head.weight = tok_emb.weight`) shares the `50,257 × 768` (`38.6M` parameter) matrix between the input token embedding and output language-model head, reducing trainable parameters from ~162.4M down to `123,822,336` (`123.82M` at `context_length=256`, or `124,439,808` at `context_length=1024`).

**Q3: Are the attention heatmaps and Top-10 probability bars real or mocked?**
A: 100% live PyTorch tensor outputs. `GPTModel.forward_with_telemetry` captures the post-softmax causal attention matrices `(B, n_heads, T, T)` from every layer, and `/api/stream` computes exact Top-K + Temperature softmax probabilities at every decoding step before streaming via SSE.

**Q4: How does the Offline Domain Lab work without external APIs or GPUs?**
A: `/api/micro-train` tokenizes the uploaded `.txt` locally with `tiktoken` (`gpt2`), runs AdamW + gradient clipping over sliding token windows on local CPU or GPU, streams per-step cross-entropy loss and sample outputs via SSE, and saves the adapted `.pth` checkpoint directly into `checkpoints/`.

**Q5: What differentiates the Modern Transformer variant in Architecture Lab?**
A: `src/modern.py` implements `RMSNorm` (removing mean-centering and bias parameters), `RoPE` (Rotary Positional Embeddings rotating `Q` and `K` pairs instead of learned absolute position embeddings), and `SwiGLU` gated feed-forward layers—allowing side-by-side latency and parameter comparison against Classic GPT-2.

**Q6: How do you prevent overfitting when training 124M parameters on 20 books (~3.17M tokens)?**
A: We shuffle book order deterministically (`seed=123`) before splitting 90/10 train/val, apply `0.15` dropout + `0.1` AdamW weight decay (excluding biases and LayerNorm scales), use 5% linear warmup + cosine LR decay, and save `checkpoints/best_gpt2.pth` strictly when validation loss improves.
