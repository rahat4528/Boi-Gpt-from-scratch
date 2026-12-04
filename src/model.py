"""GPT-2 decoder-only Transformer model and parameter accounting."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from src.layers import FeedForward, LayerNorm, MultiHeadAttention


class TransformerBlock(nn.Module):
    """Pre-LayerNorm Transformer decoder block with residual connections."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        """Initialize attention, feed-forward, normalizations, and shortcut dropout."""
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            dropout=cfg["drop_rate"],
            num_heads=cfg["n_heads"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(
        self,
        x: torch.Tensor,
        return_telemetry: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Apply Pre-LN attention and feed-forward blocks with residual skips."""
        shortcut = x  # (B, T, C)
        x_norm = self.norm1(x)  # (B, T, C) -> (B, T, C)
        if return_telemetry:
            att_out, attn_weights = self.att(x_norm, return_attn=True)
        else:
            att_out = self.att(x_norm)
            attn_weights = None
        x = self.drop_shortcut(att_out) + shortcut  # (B, T, C)

        shortcut = x  # (B, T, C)
        x = self.norm2(x)  # (B, T, C) -> (B, T, C)
        x = self.ff(x)  # (B, T, C) -> (B, T, C)
        x = self.drop_shortcut(x)  # (B, T, C)
        x = x + shortcut  # (B, T, C)

        if return_telemetry:
            telemetry = {
                "attn_weights": attn_weights,
                "activation_norm": float(x.detach().norm(dim=-1).mean().item()),
                "activation_std": float(x.detach().std().item()),
            }
            return x, telemetry
        return x


class GPTModel(nn.Module):
    """GPT-2 decoder-only autoregressive language model."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        """Initialize embeddings, Transformer stack, final norm, and LM head."""
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layers) per GPT-2 paper.
        residual_std = 0.02 / math.sqrt(2 * cfg["n_layers"])
        for block in self.trf_blocks:
            nn.init.normal_(block.att.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ff.layers[2].weight, mean=0.0, std=residual_std)

        # Tie token embedding and LM head weights after init so std remains 0.02.
        if cfg.get("tie_weights", True):
            self.out_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initialize Linear and Embedding weights with N(0, 0.02) and zero biases."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        """Compute next-token logits of shape (B, T, vocab_size)."""
        _, seq_len = in_idx.shape  # (B, T)
        context_length = self.pos_emb.weight.shape[0]
        assert seq_len <= context_length, (
            f"Sequence length {seq_len} exceeds context_length {context_length}"
        )

        tok_embeds = self.tok_emb(in_idx)  # (B, T) -> (B, T, C)
        positions = torch.arange(seq_len, device=in_idx.device)  # (T,)
        pos_embeds = self.pos_emb(positions)  # (T,) -> (T, C)

        x = tok_embeds + pos_embeds  # (B, T, C) + (T, C) -> (B, T, C)
        x = self.drop_emb(x)  # (B, T, C)
        x = self.trf_blocks(x)  # (B, T, C) -> (B, T, C)
        x = self.final_norm(x)  # (B, T, C) -> (B, T, C)
        logits = self.out_head(x)  # (B, T, C) -> (B, T, vocab_size)
        return logits

    def forward_with_telemetry(
        self, in_idx: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run forward pass while collecting attention weights and layer activation stats."""
        _, seq_len = in_idx.shape  # (B, T)
        context_length = self.pos_emb.weight.shape[0]
        assert seq_len <= context_length, (
            f"Sequence length {seq_len} exceeds context_length {context_length}"
        )

        tok_embeds = self.tok_emb(in_idx)  # (B, T) -> (B, T, C)
        positions = torch.arange(seq_len, device=in_idx.device)  # (T,)
        pos_embeds = self.pos_emb(positions)  # (T,) -> (T, C)

        x = self.drop_emb(tok_embeds + pos_embeds)  # (B, T, C)
        attentions: list[torch.Tensor] = []
        layer_activations: list[dict[str, float | int]] = []

        for idx, block in enumerate(self.trf_blocks):
            x, info = block(x, return_telemetry=True)
            attentions.append(info["attn_weights"].detach())
            layer_activations.append(
                {
                    "layer": idx,
                    "norm": info["activation_norm"],
                    "std": info["activation_std"],
                }
            )

        x = self.final_norm(x)  # (B, T, C) -> (B, T, C)
        logits = self.out_head(x)  # (B, T, C) -> (B, T, vocab_size)
        return logits, {
            "attentions": attentions,
            "layer_activations": layer_activations,
        }


def count_parameters(model: nn.Module) -> int:
    """Count unique trainable parameters and print memory estimates."""
    seen: set[int] = set()
    total_params = 0
    for param in model.parameters():
        if param.requires_grad and id(param) not in seen:
            seen.add(id(param))
            total_params += param.numel()

    fp32_mb = total_params * 4 / (1024**2)
    fp16_mb = total_params * 2 / (1024**2)
    # Weights (4B or 2B) + Gradients (4B) + AdamW m & v states (8B) ~ 16 bytes/param
    train_mb = total_params * 16 / (1024**2)

    print(f"Trainable parameters: {total_params:,} ({total_params / 1e6:.2f}M)")
    print(
        f"Estimated weight memory: {fp32_mb:.2f} MB (FP32) | {fp16_mb:.2f} MB (FP16)"
    )
    print(f"Estimated training memory (~16 B/param): {train_mb:.2f} MB")
    return total_params
