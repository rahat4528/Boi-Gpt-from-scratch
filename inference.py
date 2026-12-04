"""CLI and interactive text generation from a trained GPT-2 checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tiktoken
import torch

from src.config import get_config
from src.generate import generate, text_to_token_ids, token_ids_to_text
from src.model import GPTModel
from src.modern import ModernGPTModel


def resolve_checkpoint_path(raw_path: str) -> Path:
    """Resolve checkpoint path relative to CWD or project root."""
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate
    root = Path(__file__).resolve().parent
    return candidate if candidate.is_absolute() else root / candidate


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    fallback_config: str,
) -> GPTModel:
    """Load GPTModel weights and architecture config from a saved checkpoint."""
    if not checkpoint_path.exists():
        print(
            f"Error: Checkpoint not found at '{checkpoint_path}'.\n"
            "Train a model first with `python -m src.train` or pass --checkpoint.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        cfg = checkpoint.get("config") or get_config(fallback_config)
        arch = checkpoint.get("arch", "classic")
        state_dict = checkpoint["model_state_dict"]
    else:
        cfg = get_config(fallback_config)
        arch = "classic"
        state_dict = checkpoint

    model = (
        ModernGPTModel(cfg).to(device)
        if arch == "modern"
        else GPTModel(cfg).to(device)
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def run_generation(
    model: GPTModel,
    tokenizer: tiktoken.Encoding,
    device: torch.device,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_k: int,
) -> str:
    """Generate and decode text continuation for a prompt."""
    encoded = text_to_token_ids(prompt, tokenizer).to(device)
    context_size = (
        model.cfg["context_length"]
        if hasattr(model, "cfg") and "context_length" in model.cfg
        else model.pos_emb.weight.shape[0]
    )
    effective_top_k = top_k if (top_k > 0 and temperature > 0.0) else None
    output_ids = generate(
        model=model,
        idx=encoded,
        max_new_tokens=max_tokens,
        context_size=context_size,
        temperature=temperature,
        top_k=effective_top_k,
    )
    return token_ids_to_text(output_ids, tokenizer)


def parse_args() -> argparse.Namespace:
    """Parse inference CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate text with trained GPT-2.")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/best_gpt2.pth"
    )
    parser.add_argument("--max_tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--config", choices=["124m", "fast"], default="124m")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start interactive chat/prompt loop.",
    )
    return parser.parse_args()


def main() -> None:
    """Run single-prompt or interactive GPT-2 inference."""
    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt_path = resolve_checkpoint_path(args.checkpoint)
    model = load_model_from_checkpoint(ckpt_path, device, args.config)
    tokenizer = tiktoken.get_encoding("gpt2")

    if args.prompt is not None and not args.interactive:
        output = run_generation(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(output)
        return

    print("Interactive GPT-2 Inference (enter an empty line or 'quit' to exit)")
    while True:
        try:
            prompt = input("\nPrompt> ")
        except EOFError:
            break
        if not prompt.strip() or prompt.strip().lower() == "quit":
            break
        output = run_generation(
            model=model,
            tokenizer=tokenizer,
            device=device,
            prompt=prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"\n{output}")


if __name__ == "__main__":
    main()
