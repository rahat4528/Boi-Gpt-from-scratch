"""Instruction fine-tuning CLI and training loop for GPT-2."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FINETUNE_CONFIG, default_num_workers
from src.generate import generate, text_to_token_ids, token_ids_to_text
from src.instruct import (
    InstructionDataset,
    download_instruction_data,
    extract_response,
    format_prompt,
    make_collate_fn,
    split_data,
)
from src.model import GPTModel, count_parameters
from src.pretrained import build_pretrained_model
from src.train import build_optimizer, compute_lr, get_project_root


def calc_instruct_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: nn.Module,
    device: torch.device,
    amp_enabled: bool = False,
) -> torch.Tensor | None:
    """Compute masked cross-entropy loss; return None if every target is -100."""
    if (target_batch != -100).sum().item() == 0:
        return None
    input_batch = input_batch.to(device, non_blocking=True)
    target_batch = target_batch.to(device, non_blocking=True)
    ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if amp_enabled
        else nullcontext()
    )
    with ctx:
        logits = model(input_batch)  # (B, T, V)
        loss = F.cross_entropy(
            logits.flatten(0, 1), target_batch.flatten(), ignore_index=-100
        )
    if torch.isnan(loss):
        return None
    return loss


@torch.no_grad()
def calc_instruct_loss_loader(
    data_loader: DataLoader,
    model: nn.Module,
    device: torch.device,
    num_batches: int | None = None,
    amp_enabled: bool = False,
) -> float:
    """Compute mean masked cross-entropy loss across up to num_batches."""
    if len(data_loader) == 0:
        return float("nan")
    batches_to_eval = (
        len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    )
    total_loss = 0.0
    valid_batches = 0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= batches_to_eval:
            break
        loss = calc_instruct_loss_batch(
            input_batch, target_batch, model, device, amp_enabled=amp_enabled
        )
        if loss is not None:
            total_loss += loss.item()
            valid_batches += 1
    return total_loss / valid_batches if valid_batches > 0 else float("nan")


@torch.no_grad()
def evaluate_instruct(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    eval_iter: int,
    amp_enabled: bool = False,
) -> tuple[float, float]:
    """Evaluate instruction train/val loss in eval mode and restore train mode."""
    model.eval()
    train_loss = calc_instruct_loss_loader(
        train_loader, model, device, num_batches=eval_iter, amp_enabled=amp_enabled
    )
    val_loss = calc_instruct_loss_loader(
        val_loader, model, device, num_batches=eval_iter, amp_enabled=amp_enabled
    )
    model.train()
    return train_loss, val_loss


def plot_finetune_loss(
    history: dict[str, list[float | int]],
    output_path: Path,
) -> None:
    """Plot instruction fine-tuning train/val loss against optimizer steps."""
    if not history["steps"]:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["steps"], history["train_losses"], label="Train loss")
    ax.plot(history["steps"], history["val_losses"], label="Validation loss")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Instruction Fine-Tuning Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def generate_instruction_answer(
    model: GPTModel,
    tokenizer: tiktoken.Encoding,
    device: torch.device,
    entry: dict[str, str],
    max_new_tokens: int = 256,
) -> str:
    """Generate a greedy response for one Alpaca instruction entry."""
    was_training = model.training
    model.eval()
    prompt_text = format_prompt(entry)
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(prompt_text, tokenizer).to(device)
    if encoded.shape[1] > context_size:
        encoded = encoded[:, -context_size:]
    out_ids = generate(
        model=model,
        idx=encoded,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
        temperature=0.0,
        top_k=None,
        eos_id=50256,
    )
    generated_text = token_ids_to_text(out_ids, tokenizer)
    if was_training:
        model.train()
    return extract_response(generated_text, prompt_text)


def finetune_model(
    size: str = "small",
    init_mode: str = "pretrained",
    ckpt_path: str | Path | None = None,
    dataset: str = "raschka",
    data_path: str | Path | None = None,
    max_examples: int | None = None,
    epochs: int = FINETUNE_CONFIG["epochs"],
    batch_size: int = FINETUNE_CONFIG["batch_size"],
    grad_accum: int = FINETUNE_CONFIG["grad_accum"],
    lr: float = FINETUNE_CONFIG["lr"],
    min_lr: float = FINETUNE_CONFIG["min_lr"],
    weight_decay: float = FINETUNE_CONFIG["weight_decay"],
    max_length: int = FINETUNE_CONFIG["max_length"],
    mask_instruction: bool = FINETUNE_CONFIG["mask_instruction"],
    eval_freq: int = FINETUNE_CONFIG["eval_freq"],
    eval_iter: int = FINETUNE_CONFIG["eval_iter"],
    max_steps: int = 0,
    no_amp: bool = False,
    seed: int = FINETUNE_CONFIG["seed"],
    out_path: str | Path = "checkpoints/instruct_gpt2.pth",
    device_str: str | None = None,
) -> dict[str, Any]:
    """Run Alpaca-style instruction fine-tuning on GPTModel."""
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    root = get_project_root()
    device = (
        torch.device(device_str)
        if device_str
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp_enabled = device.type == "cuda" and (not no_amp)
    workers = default_num_workers()

    if init_mode == "pretrained":
        model = build_pretrained_model(size=size, context_length=1024, device=device)
        model_cfg = model.cfg
    elif init_mode == "scratch_ckpt":
        resolved_ckpt = Path(ckpt_path) if ckpt_path else root / "checkpoints" / "best_gpt2.pth"
        if not resolved_ckpt.is_absolute():
            resolved_ckpt = root / resolved_ckpt
        if not resolved_ckpt.exists():
            raise FileNotFoundError(
                f"Scratch checkpoint not found at {resolved_ckpt}. Pass --ckpt or train Phase 1 first."
            )
        try:
            ckpt = torch.load(resolved_ckpt, map_location=device, weights_only=True)
        except Exception:
            ckpt = torch.load(resolved_ckpt, map_location=device, weights_only=False)
        model_cfg = ckpt["config"]
        model = GPTModel(model_cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        count_parameters(model)
    else:
        raise ValueError(f"Unknown init_mode '{init_mode}'. Expected 'pretrained' or 'scratch_ckpt'.")

    effective_max_len = min(max_length, model_cfg["context_length"])
    if effective_max_len < max_length:
        print(
            f"Note: Clamping max_length from {max_length} to model context_length={effective_max_len}."
        )

    raw_data = download_instruction_data(
        path=data_path, which=dataset, max_examples=max_examples
    )
    train_data, test_data, val_data = split_data(
        raw_data, seed=seed, ratios=FINETUNE_CONFIG["split"]
    )
    print(
        f"Instruction dataset '{dataset}': {len(raw_data)} total -> "
        f"train={len(train_data)}, test={len(test_data)}, val={len(val_data)}"
    )

    tokenizer = tiktoken.get_encoding("gpt2")
    train_ds = InstructionDataset(train_data, tokenizer, max_length=effective_max_len)
    val_ds = InstructionDataset(val_data, tokenizer, max_length=effective_max_len)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Train or validation InstructionDataset is empty after filtering.")

    collate_fn = make_collate_fn(
        pad_id=50256,
        max_length=effective_max_len,
        ignore_index=-100,
        mask_instruction=mask_instruction,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=workers,
        collate_fn=collate_fn,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    print(
        f"Device: {device} | AMP fp16: {amp_enabled} | batch_size={batch_size} | "
        f"grad_accum={grad_accum} | mask_instruction={mask_instruction}"
    )

    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = max_steps if max_steps > 0 else epochs * steps_per_epoch

    resolved_out = Path(out_path)
    if not resolved_out.is_absolute():
        resolved_out = root / resolved_out
    resolved_out.parent.mkdir(parents=True, exist_ok=True)

    history: dict[str, list[float | int]] = {
        "steps": [],
        "train_losses": [],
        "val_losses": [],
        "lrs": [],
    }
    best_val_loss = float("inf")
    global_step = 0
    start_time = time.time()
    stop_training = False

    hyperparameters = {
        "size": size,
        "init_mode": init_mode,
        "dataset": dataset,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "min_lr": min_lr,
        "weight_decay": weight_decay,
        "max_length": effective_max_len,
        "mask_instruction": mask_instruction,
        "seed": seed,
    }

    def _optimizer_step(micro_count: int) -> None:
        nonlocal global_step
        current_lr = compute_lr(
            step=global_step,
            total_steps=total_steps,
            initial_lr=lr * 0.1,
            peak_lr=lr,
            min_lr=min_lr,
            warmup_frac=FINETUNE_CONFIG["warmup_frac"],
        )
        for pg in optimizer.param_groups:
            pg["lr"] = current_lr

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=FINETUNE_CONFIG["grad_clip"]
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=FINETUNE_CONFIG["grad_clip"]
            )
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, epochs + 1):
        accum_count = 0
        for batch_idx, (input_batch, target_batch) in enumerate(train_loader):
            loss = calc_instruct_loss_batch(
                input_batch, target_batch, model, device, amp_enabled=amp_enabled
            )
            if loss is None:
                continue

            scaled_loss = loss / grad_accum
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            accum_count += 1

            is_last_batch = batch_idx == len(train_loader) - 1
            if accum_count == grad_accum or is_last_batch:
                _optimizer_step(accum_count)
                accum_count = 0

                if global_step % eval_freq == 0 or (
                    max_steps > 0 and global_step >= max_steps
                ):
                    train_loss, val_loss = evaluate_instruct(
                        model,
                        train_loader,
                        val_loader,
                        device,
                        eval_iter=eval_iter,
                        amp_enabled=amp_enabled,
                    )
                    history["steps"].append(global_step)
                    history["train_losses"].append(train_loss)
                    history["val_losses"].append(val_loss)
                    history["lrs"].append(optimizer.param_groups[0]["lr"])
                    print(
                        f"Ep{epoch} (Step{global_step:06d}): "
                        f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
                    )

                if max_steps > 0 and global_step >= max_steps:
                    stop_training = True
                    break

        model.eval()
        epoch_val_loss = calc_instruct_loss_loader(
            val_loader, model, device, num_batches=None, amp_enabled=amp_enabled
        )
        epoch_train_loss = calc_instruct_loss_loader(
            train_loader, model, device, num_batches=eval_iter, amp_enabled=amp_enabled
        )
        model.train()

        if not history["steps"] or history["steps"][-1] != global_step:
            history["steps"].append(global_step)
            history["train_losses"].append(epoch_train_loss)
            history["val_losses"].append(epoch_val_loss)
            history["lrs"].append(optimizer.param_groups[0]["lr"])

        print(
            f"End of Epoch {epoch}/{epochs} | "
            f"Train loss {epoch_train_loss:.3f}, Val loss {epoch_val_loss:.3f}"
        )

        if val_data:
            sample_entry = val_data[0]
            sample_ans = generate_instruction_answer(
                model, tokenizer, device, sample_entry, max_new_tokens=128
            )
            print(f"Val[0] Instruction: {sample_entry['instruction']}")
            print(f"Val[0] Model Response: {sample_ans}")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": model_cfg,
                    "epoch": epoch,
                    "step": global_step,
                    "val_loss": epoch_val_loss,
                    "dataset": dataset,
                    "hyperparameters": hyperparameters,
                },
                resolved_out,
            )
            print(
                f"Saved best instruct checkpoint to {resolved_out} (val_loss={best_val_loss:.3f})"
            )

        if stop_training:
            break

    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_finetune_loss(history, reports_dir / "finetune_loss.png")

    # Reload best weights for test-set response generation if available.
    if resolved_out.exists():
        best_ckpt = torch.load(resolved_out, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])

    test_records: list[dict[str, str]] = []
    for entry in test_data:
        model_resp = generate_instruction_answer(
            model, tokenizer, device, entry, max_new_tokens=256
        )
        test_records.append(
            {
                "instruction": entry["instruction"],
                "input": entry["input"],
                "output": entry["output"],
                "model_response": model_resp,
            }
        )

    test_out_path = root / "data" / "instruct" / "test_responses.json"
    test_out_path.parent.mkdir(parents=True, exist_ok=True)
    test_out_path.write_text(json.dumps(test_records, indent=2), encoding="utf-8")

    elapsed = time.time() - start_time
    print(
        f"Fine-tuning complete in {elapsed:.1f}s | Best val loss: {best_val_loss:.3f} | "
        f"Saved {len(test_records)} test responses to {test_out_path}"
    )
    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "elapsed_seconds": elapsed,
        "checkpoint": str(resolved_out),
        "test_responses_path": str(test_out_path),
    }


def parse_finetune_args() -> argparse.Namespace:
    """Parse instruction fine-tuning CLI arguments."""
    parser = argparse.ArgumentParser(description="Instruction fine-tune GPT-2 (Alpaca).")
    parser.add_argument("--size", choices=["small", "medium"], default="small")
    parser.add_argument(
        "--init", choices=["pretrained", "scratch_ckpt"], default="pretrained"
    )
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument(
        "--dataset", choices=["raschka", "alpaca-cleaned"], default="raschka"
    )
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=FINETUNE_CONFIG["epochs"])
    parser.add_argument("--batch_size", type=int, default=FINETUNE_CONFIG["batch_size"])
    parser.add_argument("--grad_accum", type=int, default=FINETUNE_CONFIG["grad_accum"])
    parser.add_argument("--lr", type=float, default=FINETUNE_CONFIG["lr"])
    parser.add_argument("--min_lr", type=float, default=FINETUNE_CONFIG["min_lr"])
    parser.add_argument(
        "--weight_decay", type=float, default=FINETUNE_CONFIG["weight_decay"]
    )
    parser.add_argument("--max_length", type=int, default=FINETUNE_CONFIG["max_length"])
    parser.add_argument("--no_mask_instruction", action="store_true")
    parser.add_argument("--eval_freq", type=int, default=FINETUNE_CONFIG["eval_freq"])
    parser.add_argument("--eval_iter", type=int, default=FINETUNE_CONFIG["eval_iter"])
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--seed", type=int, default=FINETUNE_CONFIG["seed"])
    parser.add_argument("--out", type=str, default="checkpoints/instruct_gpt2.pth")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_finetune_args()
    finetune_model(
        size=args.size,
        init_mode=args.init,
        ckpt_path=args.ckpt,
        dataset=args.dataset,
        data_path=args.data_path,
        max_examples=args.max_examples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        max_length=args.max_length,
        mask_instruction=not args.no_mask_instruction,
        eval_freq=args.eval_freq,
        eval_iter=args.eval_iter,
        max_steps=args.max_steps,
        no_amp=args.no_amp,
        seed=args.seed,
        out_path=args.out,
        device_str=args.device,
    )
