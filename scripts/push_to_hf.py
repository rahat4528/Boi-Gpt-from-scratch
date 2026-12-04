"""Optional script to upload a trained BoiGPT checkpoint to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file


def push_checkpoint_to_hf(
    repo_id: str,
    checkpoint_path: Path,
    model_card_path: Path,
    private: bool = False,
) -> None:
    """Convert checkpoint to safetensors (dropping tied out_head.weight) and upload."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        print(
            "Error: HF_TOKEN environment variable is not set. "
            "Export HF_TOKEN before running this script.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}", file=sys.stderr)
        raise SystemExit(1)

    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    state_dict = dict(ckpt["model_state_dict"])
    cfg = dict(ckpt["config"])

    # safetensors rejects shared tensor storage; drop out_head.weight when weights are tied.
    # The loader re-ties out_head.weight = tok_emb.weight via GPTModel(cfg) when tie_weights=True.
    if cfg.get("tie_weights", True) and "out_head.weight" in state_dict:
        del state_dict["out_head.weight"]

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        weights_file = tmp / "model.safetensors"
        config_file = tmp / "config.json"

        save_file({k: v.contiguous() for k, v in state_dict.items()}, str(weights_file))
        config_file.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        api.upload_file(
            path_or_fileobj=str(weights_file),
            path_in_repo="model.safetensors",
            repo_id=repo_id,
        )
        api.upload_file(
            path_or_fileobj=str(config_file),
            path_in_repo="config.json",
            repo_id=repo_id,
        )
        if model_card_path.exists():
            api.upload_file(
                path_or_fileobj=str(model_card_path),
                path_in_repo="README.md",
                repo_id=repo_id,
            )

    print(f"Uploaded {checkpoint_path} to https://huggingface.co/{repo_id}")


def parse_args() -> argparse.Namespace:
    """Parse Hugging Face upload CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Upload a BoiGPT checkpoint to Hugging Face Hub."
    )
    parser.add_argument("--repo-id", required=True, help="Target HF repo, e.g. user/boigpt")
    parser.add_argument("--checkpoint", default="checkpoints/instruct_gpt2.pth")
    parser.add_argument("--model-card", default="MODEL_CARD.md")
    parser.add_argument("--private", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    args = parse_args()
    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = root / ckpt
    card = Path(args.model_card)
    if not card.is_absolute():
        card = root / card
    push_checkpoint_to_hf(
        repo_id=args.repo_id,
        checkpoint_path=ckpt,
        model_card_path=card,
        private=args.private,
    )
