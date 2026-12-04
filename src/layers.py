"""From-scratch Transformer primitive layers built only with basic PyTorch ops."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """Layer normalization over the last (embedding) dimension."""

    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        """Initialize learnable scale and shift parameters."""
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize per token using biased variance (unbiased=False)."""
        mean = x.mean(dim=-1, keepdim=True)  # (B, T, C) -> (B, T, 1)
        var = x.var(dim=-1, keepdim=True, unbiased=False)  # (B, T, C) -> (B, T, 1)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)  # (B, T, C)
        return self.scale * norm_x + self.shift  # (B, T, C)


class GELU(nn.Module):
    """Gaussian Error Linear Unit using the GPT-2 tanh approximation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))."""
        coeff = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + torch.tanh(coeff * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    """Position-wise two-layer MLP expanding embedding size by 4x."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        """Build Linear(emb_dim, 4*emb_dim) -> GELU -> Linear(4*emb_dim, emb_dim)."""
        super().__init__()
        emb_dim = cfg["emb_dim"]
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            GELU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project through the 4x hidden layer and back to emb_dim."""
        return self.layers(x)  # (B, T, C) -> (B, T, 4*C) -> (B, T, C)


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention implemented from scratch."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
    ) -> None:
        """Initialize Q, K, V projections, output projection, and causal mask."""
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        # Upper-triangular mask of 1s above the main diagonal; excluded from checkpoints.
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
        """Compute causal masked multi-head self-attention."""
        b, num_tokens, _ = x.shape  # (B, T, d_in)

        queries = self.W_query(x)  # (B, T, d_in) -> (B, T, d_out)
        keys = self.W_key(x)  # (B, T, d_in) -> (B, T, d_out)
        values = self.W_value(x)  # (B, T, d_in) -> (B, T, d_out)

        # Split d_out into (num_heads, head_dim) and move num_heads before T.
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)  # (B, T, d_out) -> (B, T, n_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)  # (B, T, d_out) -> (B, T, n_heads, head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)  # (B, T, d_out) -> (B, T, n_heads, head_dim)

        queries = queries.transpose(1, 2)  # (B, T, n_heads, head_dim) -> (B, n_heads, T, head_dim)
        keys = keys.transpose(1, 2)  # (B, T, n_heads, head_dim) -> (B, n_heads, T, head_dim)
        values = values.transpose(1, 2)  # (B, T, n_heads, head_dim) -> (B, n_heads, T, head_dim)

        attn_scores = (queries @ keys.transpose(2, 3)) / math.sqrt(self.head_dim)  # (B, n_heads, T, head_dim) @ (B, n_heads, head_dim, T) -> (B, n_heads, T, T)
        causal_mask = self.mask.bool()[:num_tokens, :num_tokens]  # (T, T)
        attn_scores = attn_scores.masked_fill(causal_mask, -torch.inf)  # (B, n_heads, T, T)

        attn_weights = torch.softmax(attn_scores, dim=-1)  # (B, n_heads, T, T)
        attn_probs = self.dropout(attn_weights)  # (B, n_heads, T, T)

        context_vec = attn_probs @ values  # (B, n_heads, T, T) @ (B, n_heads, T, head_dim) -> (B, n_heads, T, head_dim)
        context_vec = context_vec.transpose(1, 2)  # (B, n_heads, T, head_dim) -> (B, T, n_heads, head_dim)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)  # (B, T, n_heads, head_dim) -> (B, T, d_out)

        out = self.out_proj(context_vec)  # (B, T, d_out) -> (B, T, d_out)
        if return_attn:
            return out, attn_weights
        return out
