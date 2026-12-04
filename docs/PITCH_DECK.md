# Boi-GPT Studio — Hackathon Pitch Deck

## 1. The Problem
Most LLM demos are opaque API wrappers over black-box cloud weights. Students, engineers, and domain teams cannot inspect how BPE tokens attend to earlier context, why temperature/top-k changes token probabilities, or how a language model adapts to local offline notes without sending data to third-party APIs.

## 2. Our Solution: Boi-GPT + Glass-Box Studio
**Boi-GPT** builds a complete GPT-2 Small (~123.8M parameter) Transformer **from scratch in pure PyTorch**—zero `transformers`, `nn.Transformer`, `nn.MultiheadAttention`, `nn.LayerNorm`, or `nn.GELU`—and wraps it in **Boi-GPT Studio**, a real-time interpretability and offline adaptation workbench.

## 3. Core Architecture
- **Pure-PyTorch Transformer Core**: Custom `LayerNorm` (biased variance), `GELU` (tanh approximation), explicit `W_query`/`W_key`/`W_value` causal `MultiHeadAttention`, Pre-LN `TransformerBlock`s, weight tying (`out_head.weight = tok_emb.weight`), and a modern `ModernGPTModel` variant (`RMSNorm + RoPE + SwiGLU`) for side-by-side comparison.
- **FastAPI Telemetry & SSE Engine (`backend/`)**: Streams tokens live via Server-Sent Events alongside exact Top-10 softmax probabilities and full `(Layer × Head × T × T)` causal attention matrices—with automatic `<5s` CPU bootstrap checkpointing when `checkpoints/` is empty.
- **Next.js Dark-Mode Studio (`frontend/`)**:
  1. **Glass-Box Playground**: Watch live SSE generation, inspect BPE token chips, hover causal attention heatmaps, and see Top-10 probability bars shift live.
  2. **Epoch Comparator**: Compare any two checkpoints side-by-side on generation quality, latency, and validation perplexity.
  3. **Offline Domain Lab**: Upload `.txt` notes locally and micro-train a custom checkpoint with live streamed loss curves—100% offline.
  4. **Architecture Lab**: Benchmark Classic GPT-2 against Modern (`RMSNorm + RoPE + SwiGLU`) and review real training metrics.

## 4. Demo Flow (2 Minutes)
1. Run `.\start_demo.ps1` and open `http://localhost:3000`.
2. In **Glass-Box Playground**, enter `"I am hungry "` and click **Stream Generation** to show real-time SSE token chips, Top-10 probability bars, and causal lower-triangular attention weights.
3. Switch to **Epoch Comparator** to contrast an early checkpoint against a trained checkpoint.
4. Open **Offline Domain Lab**, paste/upload a custom `.txt` paragraph, click **Start Offline Micro-Training**, watch live loss drop, then immediately sample the newly created domain checkpoint.
5. Finish in **Architecture Lab** showing Classic GPT-2 vs. Modern (`RMSNorm + RoPE + SwiGLU`) parameter/latency comparisons.
