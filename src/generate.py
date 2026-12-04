"""Autoregressive text generation utilities for GPT-2."""

from __future__ import annotations

import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F


def text_to_token_ids(text: str, tokenizer: tiktoken.Encoding) -> torch.Tensor:
    """Encode a string into a (1, T) LongTensor of token IDs."""
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded, dtype=torch.long).unsqueeze(0)


def token_ids_to_text(token_ids: torch.Tensor, tokenizer: tiktoken.Encoding) -> str:
    """Decode a (1, T) or (T,) tensor of token IDs back into text."""
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


@torch.no_grad()
def generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    temperature: float = 0.8,
    top_k: int | None = 40,
    eos_id: int | None = 50256,
) -> torch.Tensor:
    """Generate up to max_new_tokens autoregressively using top-k and temperature."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits = model(idx_cond)
        logits = logits[:, -1, :]  # (B, vocab_size)

        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            top_logits, _ = torch.topk(logits, k)
            min_val = top_logits[:, -1].unsqueeze(-1)
            logits = torch.where(
                logits < min_val,
                torch.tensor(float("-inf"), device=logits.device, dtype=logits.dtype),
                logits,
            )

        if temperature > 0.0:
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        idx = torch.cat((idx, idx_next), dim=1)

        if eos_id is not None and (idx_next == eos_id).all():
            break

    return idx


def generate_and_print_sample(
    model: nn.Module,
    tokenizer: tiktoken.Encoding,
    device: torch.device,
    start_context: str,
    max_new_tokens: int = 50,
    temperature: float = 0.8,
    top_k: int | None = 40,
) -> str:
    """Print prompt, encoded tensor, and generated continuation, then restore train mode."""
    model.eval()
    if hasattr(model, "cfg") and "context_length" in model.cfg:
        context_size = int(model.cfg["context_length"])
    else:
        context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    token_ids = generate(
        model=model,
        idx=encoded,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
        temperature=temperature,
        top_k=top_k,
    )
    decoded_text = token_ids_to_text(token_ids, tokenizer)
    compact_text = decoded_text.replace("\n", " ")

    print(f"Prompt: {start_context!r}")
    print(f"Encoded prompt tensor: {encoded.cpu()}")
    print(f"Sample: {compact_text}")

    model.train()
    return decoded_text
