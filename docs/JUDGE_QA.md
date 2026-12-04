# Boi-GPT Studio — Whiteboard-Ready Judge Q&A (15 Questions)

**1. Why scale attention scores by $1/\sqrt{d_k}$?**
As head dimension $d_k$ grows, the variance of dot products $q \cdot k$ grows linearly with $d_k$. Without dividing by $\sqrt{d_k}$, large dot products push `softmax` into saturated regions with vanishing gradients.

**2. Why use Pre-LayerNorm (`x + Att(LN(x))`) instead of Post-LayerNorm (`LN(x + Att(x))`)?**
Pre-LN places normalization inside the residual branch rather than on the main identity path. Gradients flow unimpeded straight from the output head back to the input embeddings, enabling stable training without aggressive warmup hacks.

**3. How is causal masking enforced mathematically in `MultiHeadAttention`?**
We register a non-persistent upper-triangular buffer `torch.triu(ones(T, T), diagonal=1)` and apply `masked_fill(mask.bool()[:T, :T], -inf)` to raw attention scores before `softmax`. Since $e^{-\infty} = 0$, future tokens (`j > i`) receive strictly `0.0` weight.

**4. Why does weight tying cut GPT-2 Small from ~162.4M down to ~123.8M parameters?**
Setting `out_head.weight = tok_emb.weight` shares the `50,257 × 768` (`38,597,376` parameter) projection matrix between input token lookup and output vocabulary logits, eliminating `38.6M` duplicate parameters and regularizing rare tokens.

**5. Why did you implement biased variance (`unbiased=False`) in custom `LayerNorm`?**
PyTorch's `nn.LayerNorm` and standard Transformer papers normalize over the hidden dimension using population variance ($\frac{1}{d}\sum (x_i - \mu)^2$, i.e. `unbiased=False`) rather than Bessel-corrected sample variance (`unbiased=True`), ensuring numerical parity within `1e-5`.

**6. How does RoPE (`ModernGPTModel`) improve on GPT-2's learned absolute `pos_emb`?**
Absolute positional embeddings are fixed lookup vectors capped at `context_length`. RoPE rotates pairs of `(Q, K)` dimensions by position-dependent angles $\theta_i \cdot t$, injecting relative offset $t_q - t_k$ directly into the inner product $Q K^\top$ with zero extra parameters.

**7. What is `RMSNorm` and why do modern LLMs prefer it over `LayerNorm`?**
`RMSNorm` drops mean-centering and bias parameters, computing $x / \sqrt{\text{mean}(x^2) + \epsilon} \cdot \gamma$. It reduces memory bandwidth and compute overhead while preserving re-scaling invariance.

**8. Why does `SwiGLU` outperform standard `GELU` feed-forward blocks?**
`SwiGLU` replaces the single nonlinearity with a multiplicative gate: $(\text{SiLU}(x W_{\text{gate}}) \odot x W_{\text{up}}) W_{\text{down}}$. The input-dependent gating improves gradient flow and representational capacity per FLOP.

**9. How does FP16 AMP `GradScaler` prevent gradient underflow?**
FP16 has limited exponent range and can underflow small gradients to zero. `GradScaler` multiplies the loss by a dynamic scale factor before `.backward()`, unscales gradients via `scaler.unscale_(optimizer)` before `clip_grad_norm_(max_norm=1.0)`, and skips optimizer steps if `inf`/`NaN` overflows occur.

**10. How do you prevent overfitting when training 124M parameters on 20 books (~3.17M tokens)?**
We shuffle the 20 books (`seed=123`) before splitting 90/10 train/val so validation spans all authors, apply `0.15` dropout + `0.1` AdamW weight decay (excluding biases and LayerNorm scales), use 5% warmup + cosine LR decay, and save `best_gpt2.pth` strictly when validation loss improves.

**11. Why exclude 1D biases and LayerNorm scale/shift from AdamW weight decay?**
Weight decay shrinks weights toward zero to limit model capacity. Shrinking LayerNorm `scale`/`shift` or linear biases distorts activation normalization and baseline offsets without reducing overfitting, so only `dim >= 2` matrices receive `weight_decay=0.1`.

**12. How do you load OpenAI / Hugging Face GPT-2 weights without `transformers`?**
`src/pretrained.py` downloads `model.safetensors`, splits fused `attn.c_attn` tensors `(emb, 3*emb)` along `dim=1` into separate `W_query`, `W_key`, `W_value` matrices, transposes `Conv1D` weights from `(in, out)` to PyTorch `nn.Linear` `(out, in)`, and verifies tensor shapes and weight tying.

**13. Are the Playground's attention heatmaps and Top-10 probability bars real?**
Yes—zero mocks. `GPTModel.forward_with_telemetry` captures live post-softmax attention matrices `(B, n_heads, T, T)`, and `/api/inspect` + `/api/stream` run live softmax with your chosen `temperature` and `top_k` over `50,257` logits.

**14. How does the Offline Domain Lab adapt the model in seconds without GPU or cloud APIs?**
`/api/micro-train` tokenizes uploaded `.txt` locally with `tiktoken`, slices sliding windows (`seq_len <= 64`), runs AdamW + gradient clipping over a few mini-batches on CPU or GPU, streams loss per step via SSE, and saves a standalone `.pth` checkpoint locally.

**15. What is your 100% offline CPU inference latency and memory footprint?**
For `fast` (`16.1M` params), a 32-token forward pass takes tens of milliseconds on CPU (`~61 MB` FP32 weights). For `124m` (`123.82M` params), FP32 weights occupy `472.34 MB` (`236.17 MB` FP16), allowing local CPU execution and interactive streaming with zero cloud latency or cost.
