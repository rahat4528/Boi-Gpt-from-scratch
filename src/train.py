"""Training pipeline for GPT-2 from scratch with AMP, cosine LR, and checkpointing."""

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

# Allow running directly as `python src/train.py` as well as `python -m src.train`.
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TRAIN_CONFIG, default_num_workers, get_config
from src.dataset import create_dataloader, split_text
from src.generate import generate_and_print_sample
from src.model import GPTModel, count_parameters
from src.modern import ModernGPTModel


def get_project_root() -> Path:
    """Resolve the repository root both from script files and notebook sessions."""
    if "__file__" in globals():
        return Path(__file__).resolve().parents[1]
    return Path.cwd()


def calc_loss_batch(
    input_batch: torch.Tensor,
    target_batch: torch.Tensor,
    model: nn.Module,
    device: torch.device,
    amp_enabled: bool = False,
) -> torch.Tensor:
    """Compute cross-entropy loss for one batch under optional fp16 autocast."""
    input_batch = input_batch.to(device, non_blocking=True)
    target_batch = target_batch.to(device, non_blocking=True)
    ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        if amp_enabled
        else nullcontext()
    )
    with ctx:
        logits = model(input_batch)
        loss = F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss


@torch.no_grad()
def calc_loss_loader(
    data_loader: DataLoader,
    model: nn.Module,
    device: torch.device,
    num_batches: int | None = None,
    amp_enabled: bool = False,
) -> float:
    """Compute average cross-entropy loss across num_batches of a DataLoader."""
    if len(data_loader) == 0:
        return float("nan")
    batches_to_eval = (
        len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    )
    total_loss = 0.0
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= batches_to_eval:
            break
        loss = calc_loss_batch(
            input_batch, target_batch, model, device, amp_enabled=amp_enabled
        )
        total_loss += loss.item()
    return total_loss / batches_to_eval


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    eval_iter: int,
    amp_enabled: bool = False,
) -> tuple[float, float]:
    """Evaluate mean train and validation loss in eval mode, then restore train mode."""
    model.eval()
    train_loss = calc_loss_loader(
        train_loader, model, device, num_batches=eval_iter, amp_enabled=amp_enabled
    )
    val_loss = calc_loss_loader(
        val_loader, model, device, num_batches=eval_iter, amp_enabled=amp_enabled
    )
    model.train()
    return train_loss, val_loss


def compute_lr(
    step: int,
    total_steps: int,
    initial_lr: float,
    peak_lr: float,
    min_lr: float,
    warmup_frac: float,
) -> float:
    """Compute linear warmup followed by cosine decay learning rate."""
    warmup_steps = int(warmup_frac * total_steps)
    if warmup_steps > 0 and step < warmup_steps:
        return initial_lr + (peak_lr - initial_lr) * ((step + 1) / warmup_steps)
    if total_steps <= warmup_steps:
        return peak_lr
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine_decay


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Create AdamW with weight decay only on 2D+ weight tensors."""
    decay_params = [
        p for p in model.parameters() if p.requires_grad and p.dim() >= 2
    ]
    nodecay_params = [
        p for p in model.parameters() if p.requires_grad and p.dim() < 2
    ]
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


def plot_loss_curve(history: dict[str, list[float | int]], output_path: Path) -> None:
    """Plot train and validation losses against optimizer steps and save to disk."""
    if not history["steps"]:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["steps"], history["train_losses"], label="Train loss")
    ax.plot(history["steps"], history["val_losses"], label="Validation loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("GPT-2 Training and Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_model(
    config_name: str = "124m",
    arch: str = "classic",
    epochs: int = TRAIN_CONFIG["num_epochs"],
    batch_size: int = TRAIN_CONFIG["batch_size"],
    context_length: int | None = None,
    stride: int | None = None,
    lr: float = TRAIN_CONFIG["peak_lr"],
    min_lr: float = TRAIN_CONFIG["min_lr"],
    weight_decay: float = TRAIN_CONFIG["weight_decay"],
    drop_rate: float | None = None,
    eval_freq: int = TRAIN_CONFIG["eval_freq"],
    eval_iter: int = TRAIN_CONFIG["eval_iter"],
    patience: int = TRAIN_CONFIG["patience"],
    corpus_path: str | Path = "data/corpus.txt",
    checkpoint_dir: str | Path = "checkpoints",
    resume: str | Path | None = None,
    no_amp: bool = False,
    num_workers: int | None = None,
    max_steps: int = 0,
    multi_gpu: bool = False,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Run the full GPT-2 training loop, checkpointing, and evaluation."""
    seed = TRAIN_CONFIG["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    root = get_project_root()
    resolved_corpus = Path(corpus_path)
    if not resolved_corpus.is_absolute():
        resolved_corpus = root / resolved_corpus

    if not resolved_corpus.exists():
        print(
            f"Error: Corpus file not found at {resolved_corpus}.\n"
            "Run `python data/fetch_books.py` first to download and build the corpus.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    device = (
        torch.device(device_str)
        if device_str
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp_enabled = (
        device.type == "cuda" and (not no_amp) and TRAIN_CONFIG["use_amp"]
    )
    workers = default_num_workers() if num_workers is None else num_workers

    model_cfg = get_config(config_name)
    if context_length is not None:
        model_cfg["context_length"] = context_length
    if drop_rate is not None:
        model_cfg["drop_rate"] = drop_rate

    effective_stride = (
        stride
        if stride is not None
        else model_cfg["context_length"]
    )

    text = resolved_corpus.read_text(encoding="utf-8")
    train_text, val_text = split_text(text, TRAIN_CONFIG["train_ratio"])

    tokenizer = tiktoken.get_encoding("gpt2")
    train_loader = create_dataloader(
        txt=train_text,
        batch_size=batch_size,
        max_length=model_cfg["context_length"],
        stride=effective_stride,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        tokenizer=tokenizer,
        seed=seed,
    )
    val_loader = create_dataloader(
        txt=val_text,
        batch_size=batch_size,
        max_length=model_cfg["context_length"],
        stride=effective_stride,
        shuffle=False,
        drop_last=False,
        num_workers=workers,
        tokenizer=tokenizer,
        seed=seed,
    )

    if len(train_loader) == 0:
        raise ValueError(
            "Train DataLoader has 0 batches. Reduce batch_size/context_length or use a larger corpus."
        )

    train_tokens = len(train_loader.dataset.token_ids)
    val_tokens = len(val_loader.dataset.token_ids)
    print(f"Device: {device} | AMP fp16: {amp_enabled} | Workers: {workers}")
    print(
        f"Train tokens: {train_tokens:,} | Val tokens: {val_tokens:,} | "
        f"Steps/epoch: {len(train_loader)}"
    )

    if arch == "modern":
        model = ModernGPTModel(model_cfg).to(device)
    else:
        model = GPTModel(model_cfg).to(device)
    param_count = count_parameters(model)

    if multi_gpu and device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"Using nn.DataParallel across {torch.cuda.device_count()} CUDA GPUs")
        model = nn.DataParallel(model)

    raw_model = model.module if isinstance(model, nn.DataParallel) else model

    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    total_steps = max_steps if max_steps > 0 else epochs * len(train_loader)
    checkpoints_dir = Path(checkpoint_dir)
    if not checkpoints_dir.is_absolute():
        checkpoints_dir = root / checkpoints_dir
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    history: dict[str, list[float | int]] = {
        "steps": [],
        "train_losses": [],
        "val_losses": [],
        "lrs": [],
        "tokens_seen": [],
    }
    start_epoch = 1
    global_step = 0
    tokens_seen = 0
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve_epochs = 0

    if resume is not None:
        resume_path = Path(resume)
        if not resume_path.is_absolute():
            resume_path = root / resume_path
        if not resume_path.exists():
            print(f"Error: Resume checkpoint not found: {resume_path}", file=sys.stderr)
            raise SystemExit(1)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        global_step = int(ckpt.get("step", 0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        history = ckpt.get("history", history)
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        print(f"Resumed from {resume_path} at epoch {start_epoch}, step {global_step}")

    start_time = time.time()
    last_train_loss = float("nan")
    last_val_loss = float("nan")

    model.train()
    stop_training = False

    for epoch in range(start_epoch, epochs + 1):
        for input_batch, target_batch in train_loader:
            current_lr = compute_lr(
                step=global_step,
                total_steps=total_steps,
                initial_lr=TRAIN_CONFIG["initial_lr"],
                peak_lr=lr,
                min_lr=min_lr,
                warmup_frac=TRAIN_CONFIG["warmup_frac"],
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            optimizer.zero_grad(set_to_none=True)
            loss = calc_loss_batch(
                input_batch, target_batch, model, device, amp_enabled=amp_enabled
            )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=TRAIN_CONFIG["grad_clip"]
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=TRAIN_CONFIG["grad_clip"]
                )
                optimizer.step()

            global_step += 1
            tokens_seen += input_batch.numel()

            if global_step % eval_freq == 0 or (
                max_steps > 0 and global_step >= max_steps
            ):
                train_loss, val_loss = evaluate_model(
                    model,
                    train_loader,
                    val_loader,
                    device,
                    eval_iter=eval_iter,
                    amp_enabled=amp_enabled,
                )
                last_train_loss, last_val_loss = train_loss, val_loss
                history["steps"].append(global_step)
                history["train_losses"].append(train_loss)
                history["val_losses"].append(val_loss)
                history["lrs"].append(current_lr)
                history["tokens_seen"].append(tokens_seen)
                print(
                    f"Ep{epoch} (Step{global_step:06d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
                )

            if max_steps > 0 and global_step >= max_steps:
                stop_training = True
                break

        # End-of-epoch thorough validation pass (full val loader, or at least 50 batches).
        model.eval()
        epoch_val_batches = max(50, len(val_loader))
        epoch_val_loss = calc_loss_loader(
            val_loader,
            model,
            device,
            num_batches=epoch_val_batches,
            amp_enabled=amp_enabled,
        )
        epoch_train_loss = calc_loss_loader(
            train_loader,
            model,
            device,
            num_batches=eval_iter,
            amp_enabled=amp_enabled,
        )
        last_train_loss = epoch_train_loss
        last_val_loss = epoch_val_loss
        model.train()

        # Record end-of-epoch point if not just logged at the exact same step.
        if not history["steps"] or history["steps"][-1] != global_step:
            history["steps"].append(global_step)
            history["train_losses"].append(epoch_train_loss)
            history["val_losses"].append(epoch_val_loss)
            history["lrs"].append(optimizer.param_groups[0]["lr"])
            history["tokens_seen"].append(tokens_seen)

        print(
            f"End of Epoch {epoch}/{epochs} | "
            f"Train loss {epoch_train_loss:.3f}, Val loss {epoch_val_loss:.3f}"
        )
        generate_and_print_sample(
            model=raw_model,
            tokenizer=tokenizer,
            device=device,
            start_context=TRAIN_CONFIG["start_context"],
        )

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            no_improve_epochs = 0
            best_filename = "best_gpt2.pth" if arch == "classic" else f"best_{arch}_gpt2.pth"
            best_path = checkpoints_dir / best_filename
            torch.save(
                {
                    "arch": arch,
                    "model_state_dict": raw_model.state_dict(),
                    "config": model_cfg,
                    "epoch": epoch,
                    "step": global_step,
                    "val_loss": epoch_val_loss,
                },
                best_path,
            )
            print(
                f"Saved new best checkpoint to {best_path} (val_loss={epoch_val_loss:.3f})"
            )
        else:
            no_improve_epochs += 1

        latest_state = {
            "arch": arch,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "step": global_step,
            "epoch": epoch,
            "tokens_seen": tokens_seen,
            "history": history,
            "config": model_cfg,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
        }
        torch.save(latest_state, checkpoints_dir / "latest_gpt2.pth")
        torch.save(latest_state, checkpoints_dir / "last.pth")
        plot_loss_curve(history, checkpoints_dir / "loss_curve.png")

        if patience > 0 and no_improve_epochs >= patience:
            print(
                f"Early stopping at epoch {epoch}: validation loss did not improve "
                f"for {patience} consecutive epoch(s)."
            )
            break

        if stop_training:
            break

    if (
        not math.isnan(last_train_loss)
        and not math.isnan(last_val_loss)
        and (last_val_loss - last_train_loss) > 1.0
    ):
        print(
            f"Warning: Validation loss ({last_val_loss:.3f}) exceeds train loss "
            f"({last_train_loss:.3f}) by more than 1.0, indicating overfitting. "
            "Consider increasing dropout (0.15-0.2) or using an earlier checkpoint."
        )

    history_path = checkpoints_dir / "history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    curve_path = root / "loss_curve.png"
    plot_loss_curve(history, curve_path)

    elapsed = time.time() - start_time
    metrics_payload = {
        "arch": arch,
        "config_name": config_name,
        "config": model_cfg,
        "params": param_count,
        "best_epoch": best_epoch,
        "best_val_loss": round(float(best_val_loss), 4),
        "final_train_loss": round(float(last_train_loss), 4) if not math.isnan(last_train_loss) else None,
        "final_val_loss": round(float(last_val_loss), 4) if not math.isnan(last_val_loss) else None,
        "tokens_seen": tokens_seen,
        "elapsed_seconds": round(elapsed, 2),
        "history": history,
    }
    metrics_path = checkpoints_dir / f"{arch}_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(
        f"Training complete in {elapsed:.1f}s | Best val loss: {best_val_loss:.3f} "
        f"(epoch {best_epoch})"
    )
    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "elapsed_seconds": elapsed,
        "metrics_path": str(metrics_path),
    }


def parse_args() -> argparse.Namespace:
    """Parse training CLI options with defaults from TRAIN_CONFIG."""
    parser = argparse.ArgumentParser(description="Train GPT-2 from scratch.")
    parser.add_argument("--config", choices=["124m", "fast"], default="124m")
    parser.add_argument("--arch", choices=["classic", "modern"], default="classic")
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG["num_epochs"])
    parser.add_argument("--batch_size", type=int, default=TRAIN_CONFIG["batch_size"])
    parser.add_argument("--context_length", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--lr", type=float, default=TRAIN_CONFIG["peak_lr"])
    parser.add_argument("--min_lr", type=float, default=TRAIN_CONFIG["min_lr"])
    parser.add_argument(
        "--weight_decay", type=float, default=TRAIN_CONFIG["weight_decay"]
    )
    parser.add_argument("--drop_rate", type=float, default=None)
    parser.add_argument("--eval_freq", type=int, default=TRAIN_CONFIG["eval_freq"])
    parser.add_argument("--eval_iter", type=int, default=TRAIN_CONFIG["eval_iter"])
    parser.add_argument("--patience", type=int, default=TRAIN_CONFIG["patience"])
    parser.add_argument("--corpus", type=str, default="data/corpus.txt")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--multi_gpu", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        config_name=args.config,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        context_length=args.context_length,
        stride=args.stride,
        lr=args.lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        drop_rate=args.drop_rate,
        eval_freq=args.eval_freq,
        eval_iter=args.eval_iter,
        patience=args.patience,
        corpus_path=args.corpus,
        checkpoint_dir=args.checkpoint_dir,
        resume=args.resume,
        no_amp=args.no_amp,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        multi_gpu=args.multi_gpu,
        device_str=args.device,
    )
