# Boi-GPT Studio — Hackathon Pitch Deck (7 Slides + 3-Min Live Script)

## Slide 1: Hook & Problem
- Modern LLMs feel like magic black boxes behind metered cloud APIs.
- Engineers, students, and privacy-sensitive teams cannot inspect causal attention, observe why temperature changes token odds, or adapt weights locally without sending data to third-party servers.

## Slide 2: Solution — Boi-GPT + Glass-Box Studio
- **Boi-GPT**: A 124M-parameter GPT-2 Small Transformer built **100% from scratch in pure PyTorch**—zero Hugging Face `transformers`, `nn.Transformer`, `nn.MultiheadAttention`, `nn.LayerNorm`, or `nn.GELU`.
- **Boi-GPT Studio**: A full-stack Next.js + FastAPI interpretability & local fine-tuning workbench running completely offline.

## Slide 3: Pure-PyTorch Architecture & Telemetry
- Explicit `LayerNorm` (biased variance), `GELU` (tanh approximation), `MultiHeadAttention` (`W_query`/`W_key`/`W_value`, upper-triangular causal mask), Pre-LN `TransformerBlock`s, and tied embeddings (`123,822,336` parameters at `context_length=256`).
- `GPTModel.forward_with_telemetry()` exports live `(n_layers × n_heads × T × T)` post-softmax attention weights and per-layer activation norms.
- Also includes `ModernGPTModel` (`RMSNorm + RoPE + SwiGLU`) implemented from pure PyTorch primitives.

## Slide 4: Training Pipeline & Engineering Rigor
- Trained on **20 Project Gutenberg novels** (`3,168,971` GPT-2 BPE tokens, shuffled with `seed=123` for balanced 90/10 train/val splits).
- 5% linear warmup + cosine LR decay, AdamW (`weight_decay=0.1` on 2D+ weights only), gradient clipping (`1.0`), FP16 AMP (`GradScaler`), multi-GPU `nn.DataParallel`, and best-val-loss checkpointing.
- Automated verification across `tests/sanity_check.py`, `tests/test_phase2.py`, and `tests/test_studio.py`.

## Slide 5: Glass-Box Studio Features (4 Tabs)
1. **Glass-Box Playground**: Live SSE token streaming, BPE token chips, interactive Layer × Head causal attention heatmap, and live Top-10 probability bars reacting to Temperature & Top-K sliders.
2. **Epoch Comparator**: Side-by-side Checkpoint A vs. B generation & validation perplexity.
3. **Offline Domain Lab**: Upload `.txt` notes for local micro-training with live SVG loss curves.
4. **Architecture Lab**: Classic GPT-2 vs. Modern Transformer (`RMSNorm + RoPE + SwiGLU`) benchmarks.

## Slide 6: Real-World Impact & Privacy
- 100% offline inference and domain adaptation—sensitive legal, medical, or academic notes never leave the user's machine.
- Turns opaque LLM math (`Q@K^T/sqrt(d_k)`, causal masking, softmax temperature) into a tactile, visual debugging tool.

## Slide 7: Roadmap
- Multi-GPU Kaggle `T4 x2` full 10-epoch checkpoint publication + loss curves.
- KV-cache decoding for sub-10ms CPU token latency and GGUF/safetensors export.

---

## Timed 3-Minute Live Demo Script

- **0:00 – 0:25 | Intro & Architecture (`README` / Header)**
  - Run `.\start_demo.ps1` and open `http://localhost:3000`.
  - Highlight the live device badge (`CPU` / `CUDA`), active checkpoints, and zero-external-API architecture.
- **0:25 – 1:25 | Tab 1: `PlaygroundTab` (Live SSE + Temperature + Attention Heatmap)**
  - Select `best_gpt2.pth`, type `"I am hungry "`, set **Temperature = `0.20`**, and click **Inspect Attention** to show sharp Top-10 next-token probability bars.
  - Drag **Temperature** up to **`1.20`** and show the Top-10 probability bars flatten in real time.
  - Hover over cells in the **Layer × Head Causal Attention Heatmap** to verify future tokens (`j > i`) are strictly masked (`0%`).
  - Click **Stream Generation** to watch live SSE tokens and BPE token chips stream in real time.
- **1:25 – 2:00 | Tab 2: `ComparatorTab` (Epoch / Checkpoint Comparison)**
  - Compare an early/bootstrap checkpoint (`demo_bootstrap.pth` or `best_gpt2.pth`) against `best_modern_gpt2.pth` or `instruct_gpt2.pth` on `"I am hungry "`, pointing out latency, parameter count, and validation perplexity side by side.
- **2:00 – 2:40 | Tab 3: `DomainLabTab` (Live Offline Micro-Training)**
  - Paste a paragraph of custom domain notes (or upload a `.txt` file), set **10 steps**, and click **Start Offline Micro-Training**.
  - Watch the live SSE loss curve drop and sample output appear, then note the new checkpoint is immediately available in Playground & Comparator.
- **2:40 – 3:00 | Tab 4: `ArchitectureLabTab` & Wrap-Up**
  - Switch to **Architecture Lab** to show Classic GPT-2 (`LayerNorm + Learned PosEmb + GELU`) vs. Modern Transformer (`RMSNorm + RoPE + SwiGLU`) live latency, parameter counts, and saved `*_metrics.json` runs.
