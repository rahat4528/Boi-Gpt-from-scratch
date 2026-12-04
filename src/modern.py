"""Pure-PyTorch Modern Transformer variant (RMSNorm + RoPE + SwiGLU)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean centering, no bias)."""

    def __init__(self, emb_dim: int, eps: float = 1e-6) -> None:
        """Initialize learnable scale weights."""
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale inputs by inverse RMS across the last dimension."""
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)  # (B, T, 1)
        return x * rms * self.weight  # (B, T, C)


def precompute_rope_freqs(
    head_dim: int,
    context_length: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Positional Embeddings."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half_dim, dtype=torch.float32) / half_dim)
    )
    positions = torch.arange(context_length, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)  # (T, head_dim/2)
    cos = torch.cos(angles)  # (T, head_dim/2)
    sin = torch.sin(angles)  # (T, head_dim/2)
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary position embeddings to Q or K of shape (B, n_heads, T, head_dim)."""
    seq_len = x.shape[2]
    cos_t = cos[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim/2)
    sin_t = sin[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim/2)
    x1 = x[..., 0::2]  # (B, n_heads, T, head_dim/2)
    x2 = x[..., 1::2]  # (B, n_heads, T, head_dim/2)
    rot_even = x1 * cos_t - x2 * sin_t
    rot_odd = x1 * sin_t + x2 * cos_t
    return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)  # (B, n_heads, T, head_dim)


class SwiGLU(nn.Module):
    """SwiGLU gated feed-forward block using pure PyTorch Linear + sigmoid ops."""

    def __init__(self, emb_dim: int, hidden_dim: int | None = None) -> None:
        """Initialize gate, up, and down projections."""
        super().__init__()
        if hidden_dim is None:
            # Standard ~8/3 * emb_dim rounded up to multiple of 64 for efficiency.
            raw = int((8 * emb_dim) / 3)
            hidden_dim = ((raw + 63) // 64) * 64
        self.w_gate = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, emb_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute (SiLU(x W_gate) * (x W_up)) W_down."""
        gate = self.w_gate(x)  # (B, T, C) -> (B, T, H)
        silu_gate = gate * torch.sigmoid(gate)  # (B, T, H)
        up = self.w_up(x)  # (B, T, C) -> (B, T, H)
        return self.w_down(silu_gate * up)  # (B, T, H) -> (B, T, C)


class ModernAttention(nn.Module):
    """Causal multi-head self-attention with Rotary Positional Embeddings."""

    def __init__(
        self,
        emb_dim: int,
        context_length: int,
        dropout: float,
        num_heads: int,
    ) -> None:
        """Initialize Q/K/V/O projections, causal mask, and RoPE buffers."""
        super().__init__()
        assert emb_dim % num_heads == 0, "emb_dim must be divisible by num_heads"
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.head_dim = emb_dim // num_heads

        self.W_query = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_key = nn.Linear(emb_dim, emb_dim, bias=False)
        self.W_value = nn.Linear(emb_dim, emb_dim, bias=False)
        self.out_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        cos, sin = precompute_rope_freqs(self.head_dim, context_length)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute causal self-attention with RoPE."""
        b, num_tokens, _ = x.shape
        q = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, self.rope_cos.to(x.dtype), self.rope_sin.to(x.dtype))
        k = apply_rope(k, self.rope_cos.to(x.dtype), self.rope_sin.to(x.dtype))

        scores = (q @ k.transpose(2, 3)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_probs = self.dropout(attn_weights)

        ctx = (attn_probs @ v).transpose(1, 2).contiguous().view(b, num_tokens, self.emb_dim)
        out = self.out_proj(ctx)
        if return_attn:
            return out, attn_weights
        return out


class ModernTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with RoPE attention and SwiGLU FFN."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        """Initialize norms, RoPE attention, SwiGLU MLP, and residual dropout."""
        super().__init__()
        self.norm1 = RMSNorm(cfg["emb_dim"])
        self.att = ModernAttention(
            emb_dim=cfg["emb_dim"],
            context_length=cfg["context_length"],
            dropout=cfg["drop_rate"],
            num_heads=cfg["n_heads"],
        )
        self.norm2 = RMSNorm(cfg["emb_dim"])
        self.ff = SwiGLU(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(
        self,
        x: torch.Tensor,
        return_telemetry: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        """Apply Pre-RMSNorm attention and SwiGLU residual branches."""
        shortcut = x
        x_norm = self.norm1(x)
        if return_telemetry:
            att_out, attn_weights = self.att(x_norm, return_attn=True)
        else:
            att_out = self.att(x_norm)
            attn_weights = None
        x = shortcut + self.drop_shortcut(att_out)

        shortcut = x
        x = shortcut + self.drop_shortcut(self.ff(self.norm2(x)))

        if return_telemetry:
            return x, {
                "attn_weights": attn_weights,
                "activation_norm": float(x.detach().norm(dim=-1).mean().item()),
                "activation_std": float(x.detach().std().item()),
            }
        return x


class ModernGPTModel(nn.Module):
    """Modern decoder-only Transformer (RMSNorm + RoPE + SwiGLU, no absolute pos_emb)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        """Initialize token embedding, modern block stack, final RMSNorm, and LM head."""
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(
            *[ModernTransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

        self.apply(self._init_weights)
        if cfg.get("tie_weights", True):
            self.out_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initialize weights with N(0, 0.02)."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, in_idx: torch.Tensor) -> torch.Tensor:
        """Compute next-token logits of shape (B, T, vocab_size)."""
        _, seq_len = in_idx.shape
        assert seq_len <= self.cfg["context_length"], (
            f"Sequence length {seq_len} exceeds context_length {self.cfg['context_length']}"
        )
        x = self.drop_emb(self.tok_emb(in_idx))  # (B, T, C)
        x = self.trf_blocks(x)  # (B, T, C)
        x = self.final_norm(x)  # (B, T, C)
        return self.out_head(x)  # (B, T, vocab_size)

    def forward_with_telemetry(
        self, in_idx: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run forward pass and capture attention matrices + layer norms."""
        _, seq_len = in_idx.shape
        assert seq_len <= self.cfg["context_length"], (
            f"Sequence length {seq_len} exceeds context_length {self.cfg['context_length']}"
        )
        x = self.drop_emb(self.tok_emb(in_idx))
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
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits, {
            "attentions": attentions,
            "layer_activations": layer_activations,
        }
