"""Fast unit and sanity checks for the from-scratch GPT-2 implementation."""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Allow running directly as `python tests/sanity_check.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import get_config
from src.generate import generate
from src.layers import GELU, LayerNorm
from src.model import GPTModel, count_parameters


def check_shapes() -> None:
    """Verify output logits have shape (B, T, vocab_size)."""
    cfg = get_config("fast")
    model = GPTModel(cfg)
    model.eval()
    batch_size, seq_len = 2, 16
    x = torch.randint(0, cfg["vocab_size"], (batch_size, seq_len))
    with torch.no_grad():
        logits = model(x)
    expected = (batch_size, seq_len, cfg["vocab_size"])
    assert logits.shape == expected, f"Expected {expected}, got {logits.shape}"


def check_custom_layers() -> None:
    """Compare custom LayerNorm and GELU against PyTorch reference implementations."""
    torch.manual_seed(123)
    x = torch.randn(2, 8, 64)

    custom_ln = LayerNorm(64)
    ref_ln = nn.LayerNorm(64)
    assert torch.allclose(custom_ln(x), ref_ln(x), atol=1e-5), "LayerNorm mismatch"

    custom_gelu = GELU()
    ref_gelu = F.gelu(x, approximate="tanh")
    assert torch.allclose(custom_gelu(x), ref_gelu, atol=1e-5), "GELU mismatch"


def check_causal_mask() -> None:
    """Confirm future tokens do not affect past token logits in eval mode."""
    cfg = get_config("fast")
    model = GPTModel(cfg)
    model.eval()

    torch.manual_seed(123)
    x1 = torch.randint(0, cfg["vocab_size"], (1, 16))
    x2 = x1.clone()
    x2[:, 8:] = torch.randint(0, cfg["vocab_size"], (1, 8))

    with torch.no_grad():
        logits1 = model(x1)
        logits2 = model(x2)

    assert torch.allclose(
        logits1[:, :8, :], logits2[:, :8, :], atol=1e-5
    ), "Causal mask leaked future token information"


def check_initial_loss() -> None:
    """Check initial cross-entropy loss on random tokens is near ln(vocab_size)."""
    cfg = get_config("fast")
    torch.manual_seed(123)
    model = GPTModel(cfg)
    model.eval()

    x = torch.randint(0, cfg["vocab_size"], (2, 32))
    y = torch.randint(0, cfg["vocab_size"], (2, 32))
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()

    expected = math.log(cfg["vocab_size"])
    diff = abs(loss - expected)
    assert diff < 1.5, f"Initial loss {loss:.3f} too far from ln(V)={expected:.3f}"


def check_single_batch_overfit() -> None:
    """Overfit one tiny fixed batch below loss 0.1 within 300 steps."""
    cfg = get_config("fast")
    cfg["drop_rate"] = 0.0
    torch.manual_seed(123)
    model = GPTModel(cfg)
    model.train()

    x = torch.randint(0, cfg["vocab_size"], (2, 32))
    y = torch.randint(0, cfg["vocab_size"], (2, 32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    final_loss = float("inf")
    for _ in range(300):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        optimizer.step()
        final_loss = loss.item()
        if final_loss < 0.1:
            break

    assert final_loss < 0.1, f"Failed to overfit single batch (loss={final_loss:.4f})"


def check_124m_params_and_tying() -> None:
    """Verify GPT-2 124M parameter count (~123.8M) and exact weight tying."""
    cfg = get_config("124m")
    model = GPTModel(cfg)
    assert (
        model.out_head.weight is model.tok_emb.weight
    ), "out_head.weight must share storage with tok_emb.weight"
    n_params = count_parameters(model)
    assert (
        123_000_000 <= n_params <= 125_000_000
    ), f"Expected 123M-125M params, got {n_params:,}"


def check_generation() -> None:
    """Verify generated length, greedy determinism, and top_k=1 == greedy."""
    cfg = get_config("fast")
    torch.manual_seed(123)
    model = GPTModel(cfg)
    model.eval()

    prompt = torch.randint(0, 1000, (1, 6))
    max_new = 10

    out_greedy_1 = generate(
        model,
        prompt.clone(),
        max_new_tokens=max_new,
        context_size=cfg["context_length"],
        temperature=0.0,
        top_k=None,
        eos_id=None,
    )
    out_greedy_2 = generate(
        model,
        prompt.clone(),
        max_new_tokens=max_new,
        context_size=cfg["context_length"],
        temperature=0.0,
        top_k=None,
        eos_id=None,
    )
    out_topk1 = generate(
        model,
        prompt.clone(),
        max_new_tokens=max_new,
        context_size=cfg["context_length"],
        temperature=1.0,
        top_k=1,
        eos_id=None,
    )

    assert out_greedy_1.shape == (1, prompt.shape[1] + max_new)
    assert torch.equal(out_greedy_1, out_greedy_2), "Greedy decoding is not deterministic"
    assert torch.equal(out_greedy_1, out_topk1), "top_k=1 did not match greedy decoding"


def check_cuda_amp() -> None:
    """Verify fp16 autocast + GradScaler backward pass on CUDA if available."""
    if not torch.cuda.is_available():
        print("INFO: CUDA unavailable; skipping AMP CUDA check.")
        return

    cfg = get_config("fast")
    device = torch.device("cuda")
    model = GPTModel(cfg).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda")

    x = torch.randint(0, cfg["vocab_size"], (2, 16), device=device)
    y = torch.randint(0, cfg["vocab_size"], (2, 16), device=device)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()

    assert torch.isfinite(loss), f"Non-finite CUDA AMP loss: {loss.item()}"


def main() -> int:
    """Run all sanity checks and report PASS/FAIL per check."""
    checks = [
        ("a) Output tensor shapes", check_shapes),
        ("b) Custom LayerNorm and GELU", check_custom_layers),
        ("c) Causal mask isolation", check_causal_mask),
        ("d) Initial random loss ~ ln(V)", check_initial_loss),
        ("e) Single-batch overfit (<0.1)", check_single_batch_overfit),
        ("f) 124M param count & weight tying", check_124m_params_and_tying),
        ("g) Autoregressive generation", check_generation),
        ("h) CUDA fp16 AMP step", check_cuda_amp),
    ]

    failures = 0
    for name, fn in checks:
        try:
            fn()
            print(f"PASS: {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL: {name} -> {exc}")

    if failures > 0:
        print(f"\nSanity check failed ({failures}/{len(checks)} checks failed).")
        return 1
    print(f"\nAll {len(checks)} sanity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
