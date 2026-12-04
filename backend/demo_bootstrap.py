"""Automatic <15s CPU bootstrap checkpoint creation when checkpoints/ is empty."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import tiktoken
import torch
import torch.nn.functional as F

from src.config import get_config
from src.model import GPTModel

_FALLBACK_TEXT = (
    "It is a truth universally acknowledged, that a single man in possession of a good "
    "fortune, must be in want of a wife. However little known the feelings or views of "
    "such a man may be on his first entering a neighbourhood, this truth is so well fixed "
    "in the minds of the surrounding families, that he is considered the rightful property "
    "of some one or other of their daughters. I am hungry for knowledge and quiet hours "
    "spent beside the hearth reading old volumes of English prose and philosophy.\n"
    "<|endoftext|>\n"
) * 16


def _count_unique_params(model: torch.nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def ensure_bootstrap_checkpoint(
    root: Path,
    steps: int = 8,
) -> Path | None:
    """Create a lightweight fast-config fallback checkpoint in <15s if none exist."""
    ckpt_dir = root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(ckpt_dir.glob("*.pth"))
    if existing:
        return existing[0]

    t0 = time.time()
    torch.manual_seed(123)
    cfg = get_config("fast")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GPTModel(cfg).to(device)
    model.train()

    corpus_path = root / "data" / "corpus.txt"
    if corpus_path.exists():
        raw_text = corpus_path.read_text(encoding="utf-8")[:40_000]
    else:
        raw_text = _FALLBACK_TEXT

    tokenizer = tiktoken.get_encoding("gpt2")
    token_ids = tokenizer.encode(raw_text, allowed_special={"<|endoftext|>"})
    seq_len = min(64, cfg["context_length"])
    if len(token_ids) <= seq_len + 1:
        token_ids = tokenizer.encode(_FALLBACK_TEXT, allowed_special={"<|endoftext|>"})

    x = torch.tensor(token_ids[: seq_len * 2], dtype=torch.long, device=device)
    inputs = torch.stack([x[:seq_len], x[seq_len : seq_len * 2]])
    y = torch.tensor(token_ids[1 : seq_len * 2 + 1], dtype=torch.long, device=device)
    targets = torch.stack([y[:seq_len], y[seq_len : seq_len * 2]])

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
    final_loss = 0.0
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    out_path = ckpt_dir / "demo_bootstrap.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "epoch": 1,
            "step": steps,
            "val_loss": final_loss,
            "bootstrap": True,
        },
        out_path,
    )
    print(
        f"Created bootstrap checkpoint {out_path} in {time.time() - t0:.2f}s "
        f"(loss={final_loss:.3f}, params={_count_unique_params(model):,})"
    )
    return out_path


def measure_architecture_comparison(device: torch.device) -> dict[str, Any]:
    """Benchmark Classic GPTModel vs ModernGPTModel (RMSNorm + RoPE + SwiGLU)."""
    from src.modern import ModernGPTModel

    cfg_fast = get_config("fast")
    cfg_fast["drop_rate"] = 0.0

    classic = GPTModel(cfg_fast).to(device).eval()
    modern = ModernGPTModel(cfg_fast).to(device).eval()

    x = torch.randint(0, cfg_fast["vocab_size"], (1, 32), device=device)
    with torch.no_grad():
        # Warmup
        _ = classic(x)
        _ = modern(x)

        t0 = time.perf_counter()
        for _ in range(3):
            _ = classic(x)
        classic_ms = ((time.perf_counter() - t0) / 3.0) * 1000.0

        t1 = time.perf_counter()
        for _ in range(3):
            _ = modern(x)
        modern_ms = ((time.perf_counter() - t1) / 3.0) * 1000.0

    return {
        "classic": {
            "name": "Classic GPT-2",
            "norm": "LayerNorm (biased var)",
            "position": "Learned Absolute PosEmb",
            "ffn": "GELU (tanh approx)",
            "params": _count_unique_params(classic),
            "latency_ms_32tok": round(classic_ms, 2),
        },
        "modern": {
            "name": "Modern Transformer",
            "norm": "RMSNorm",
            "position": "RoPE (Rotary Embeddings)",
            "ffn": "SwiGLU",
            "params": _count_unique_params(modern),
            "latency_ms_32tok": round(modern_ms, 2),
        },
    }
