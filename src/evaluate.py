"""Honest evaluation across from-scratch, pretrained, and instruction-tuned GPT-2."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tiktoken
import torch
from torch.utils.data import DataLoader

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FINETUNE_CONFIG, TRAIN_CONFIG, default_num_workers, get_config
from src.dataset import create_dataloader, split_text
from src.finetune import calc_instruct_loss_loader
from src.generate import generate, text_to_token_ids, token_ids_to_text
from src.instruct import (
    InstructionDataset,
    download_instruction_data,
    extract_response,
    format_prompt,
    make_collate_fn,
    split_data,
)
from src.model import GPTModel
from src.pretrained import build_pretrained_model
from src.train import calc_loss_loader, get_project_root

PLAIN_PROMPTS: list[str] = [
    "Every effort moves you",
    "I am hungry ",
    "The capital of France is",
    "Once upon a time",
]

INSTRUCT_PROMPTS: list[dict[str, str]] = [
    {"instruction": "Explain what photosynthesis is in two sentences.", "input": ""},
    {
        "instruction": "Rewrite the following sentence in a more formal tone.",
        "input": "I can't wait to see what happens next!",
    },
    {"instruction": "List three primary colors.", "input": ""},
    {"instruction": "Convert 100 degrees Celsius to Fahrenheit.", "input": ""},
]


def _unique_param_count(model: torch.nn.Module) -> int:
    """Count unique trainable parameters without printing."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def _load_checkpoint_model(
    ckpt_path: Path,
    device: torch.device,
    fallback_cfg_name: str = "124m",
) -> tuple[GPTModel, dict[str, Any]]:
    """Load GPTModel from a Phase-1 or Phase-2 checkpoint."""
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config") or get_config(fallback_cfg_name)
    model = GPTModel(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def _sample_prompt(
    model: GPTModel,
    tokenizer: tiktoken.Encoding,
    device: torch.device,
    prompt_text: str,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_k: int = 40,
    seed: int = 123,
) -> str:
    """Generate text reproducibly for comparison tables."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(prompt_text, tokenizer).to(device)
    if encoded.shape[1] > context_size:
        encoded = encoded[:, -context_size:]
    out_ids = generate(
        model=model,
        idx=encoded,
        max_new_tokens=max_new_tokens,
        context_size=context_size,
        temperature=temperature,
        top_k=top_k,
        eos_id=50256,
    )
    return token_ids_to_text(out_ids, tokenizer)


def evaluate_models(
    scratch_ckpt: str | Path = "checkpoints/best_gpt2.pth",
    pretrained_size: str = "small",
    instruct_ckpt: str | Path = "checkpoints/instruct_gpt2.pth",
    skip_missing: bool = False,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Run perplexity, instruct loss, and side-by-side sample evaluation."""
    root = get_project_root()
    device = (
        torch.device(device_str)
        if device_str
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokenizer = tiktoken.get_encoding("gpt2")

    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    loaded_models: dict[str, GPTModel] = {}
    skipped_sections: list[str] = []

    # 1. Load available models
    scratch_path = Path(scratch_ckpt)
    if not scratch_path.is_absolute():
        scratch_path = root / scratch_path
    if scratch_path.exists():
        model_s, _ = _load_checkpoint_model(scratch_path, device)
        loaded_models["from_scratch"] = model_s
    elif skip_missing:
        skipped_sections.append(f"From-scratch model skipped (missing {scratch_path}).")
    else:
        raise FileNotFoundError(f"Missing scratch checkpoint: {scratch_path}")

    if pretrained_size.lower() != "none":
        try:
            model_p = build_pretrained_model(
                size=pretrained_size, context_length=1024, device=device
            )
            model_p.eval()
            loaded_models[f"pretrained_{pretrained_size}"] = model_p
        except Exception as exc:
            if skip_missing:
                skipped_sections.append(
                    f"Pretrained '{pretrained_size}' model skipped ({exc})."
                )
            else:
                raise

    instruct_path = Path(instruct_ckpt)
    if not instruct_path.is_absolute():
        instruct_path = root / instruct_path
    if instruct_path.exists():
        model_i, instruct_meta = _load_checkpoint_model(instruct_path, device)
        loaded_models["instruct_tuned"] = model_i
    else:
        instruct_meta = {}
        if skip_missing:
            skipped_sections.append(
                f"Instruction-tuned model skipped (missing {instruct_path})."
            )
        else:
            raise FileNotFoundError(f"Missing instruct checkpoint: {instruct_path}")

    # 2. Gutenberg 10% validation perplexity (256-token windows, stride 256)
    perplexity_rows: list[dict[str, Any]] = []
    corpus_path = root / "data" / "corpus.txt"
    if corpus_path.exists() and loaded_models:
        corpus_text = corpus_path.read_text(encoding="utf-8")
        _, val_text = split_text(corpus_text, TRAIN_CONFIG["train_ratio"])
        val_loader = create_dataloader(
            txt=val_text,
            batch_size=8,
            max_length=256,
            stride=256,
            shuffle=False,
            drop_last=False,
            num_workers=default_num_workers(),
            tokenizer=tokenizer,
            seed=TRAIN_CONFIG["seed"],
        )
        for name, model in loaded_models.items():
            print(f"Evaluating Gutenberg validation perplexity for '{name}' ({len(val_loader)} batches)...")
            val_loss = calc_loss_loader(
                val_loader, model, device, num_batches=None, amp_enabled=False
            )
            ppl = math.exp(min(val_loss, 20.0))
            perplexity_rows.append(
                {
                    "model": name,
                    "parameters": _unique_param_count(model),
                    "context_length": model.cfg["context_length"],
                    "val_loss": round(val_loss, 4),
                    "perplexity": round(ppl, 2),
                }
            )
    elif not corpus_path.exists():
        skipped_sections.append(f"Gutenberg perplexity skipped (missing {corpus_path}).")

    # 3. Instruction validation loss
    instruct_eval: dict[str, Any] | None = None
    if "instruct_tuned" in loaded_models:
        try:
            dataset_name = instruct_meta.get("dataset", "raschka")
            raw_inst = download_instruction_data(which=dataset_name)
            _, test_inst, val_inst = split_data(
                raw_inst,
                seed=FINETUNE_CONFIG["seed"],
                ratios=FINETUNE_CONFIG["split"],
            )
            inst_model = loaded_models["instruct_tuned"]
            inst_max_len = min(
                FINETUNE_CONFIG["max_length"], inst_model.cfg["context_length"]
            )
            val_inst_ds = InstructionDataset(val_inst, tokenizer, max_length=inst_max_len)
            val_inst_loader = DataLoader(
                val_inst_ds,
                batch_size=4,
                shuffle=False,
                drop_last=False,
                num_workers=default_num_workers(),
                collate_fn=make_collate_fn(
                    pad_id=50256,
                    max_length=inst_max_len,
                    ignore_index=-100,
                    mask_instruction=True,
                ),
            )
            inst_val_loss = calc_instruct_loss_loader(
                val_inst_loader, inst_model, device, num_batches=None, amp_enabled=False
            )
            instruct_eval = {
                "dataset": dataset_name,
                "val_examples": len(val_inst_ds),
                "val_loss": round(inst_val_loss, 4),
            }
        except Exception as exc:
            if skip_missing:
                skipped_sections.append(f"Instruction val loss skipped ({exc}).")
            else:
                raise
    else:
        test_inst = []

    # 4. Fixed 8-prompt sample comparison
    print("Generating 8-prompt side-by-side comparison samples...")
    sample_comparisons: list[dict[str, Any]] = []
    for prompt in PLAIN_PROMPTS:
        outputs = {}
        for name, model in loaded_models.items():
            outputs[name] = _sample_prompt(
                model, tokenizer, device, prompt, max_new_tokens=80, temperature=0.7, top_k=40, seed=123
            )
        sample_comparisons.append({"kind": "plain", "prompt": prompt, "outputs": outputs})

    for entry in INSTRUCT_PROMPTS:
        alpaca_prompt = format_prompt(entry)
        outputs = {}
        for name, model in loaded_models.items():
            raw_gen = _sample_prompt(
                model,
                tokenizer,
                device,
                alpaca_prompt,
                max_new_tokens=80,
                temperature=0.7,
                top_k=40,
                seed=123,
            )
            outputs[name] = (
                extract_response(raw_gen, alpaca_prompt)
                if name == "instruct_tuned"
                else raw_gen
            )
        sample_comparisons.append(
            {"kind": "instruction", "entry": entry, "prompt": alpaca_prompt, "outputs": outputs}
        )

    # 5. Held-out instruct test examples (5 samples)
    heldout_examples: list[dict[str, str]] = []
    test_resp_path = root / "data" / "instruct" / "test_responses.json"
    if test_resp_path.exists():
        saved_resps = json.loads(test_resp_path.read_text(encoding="utf-8"))
        heldout_examples = saved_resps[:5]
    elif "instruct_tuned" in loaded_models and test_inst:
        inst_model = loaded_models["instruct_tuned"]
        for entry in test_inst[:5]:
            alpaca_prompt = format_prompt(entry)
            raw_gen = _sample_prompt(
                inst_model,
                tokenizer,
                device,
                alpaca_prompt,
                max_new_tokens=80,
                temperature=0.0,
                top_k=0,
                seed=123,
            )
            heldout_examples.append(
                {
                    "instruction": entry["instruction"],
                    "input": entry["input"],
                    "output": entry["output"],
                    "model_response": extract_response(raw_gen, alpaca_prompt),
                }
            )

    # 6. Phase-1 training history summary and loss curve copy
    phase1_summary: dict[str, Any] | None = None
    history_path = root / "checkpoints" / "history.json"
    if history_path.exists():
        hist = json.loads(history_path.read_text(encoding="utf-8"))
        if hist.get("val_losses"):
            best_idx = min(range(len(hist["val_losses"])), key=lambda i: hist["val_losses"][i])
            phase1_summary = {
                "logged_steps": len(hist["steps"]),
                "last_step": hist["steps"][-1],
                "best_val_loss": round(float(hist["val_losses"][best_idx]), 4),
                "best_step": hist["steps"][best_idx],
            }

    phase1_curve = root / "loss_curve.png"
    if phase1_curve.exists():
        shutil.copy2(phase1_curve, reports_dir / "phase1_loss_curve.png")

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cmd_used = (
        f"python -m src.evaluate --scratch_ckpt {scratch_ckpt} "
        f"--pretrained_size {pretrained_size} --instruct_ckpt {instruct_ckpt}"
        + (" --skip_missing" if skip_missing else "")
    )

    results_payload: dict[str, Any] = {
        "generated_on": timestamp,
        "command": cmd_used,
        "device": str(device),
        "phase1_history": phase1_summary,
        "perplexity": perplexity_rows,
        "instruct_eval": instruct_eval,
        "sample_comparisons": sample_comparisons,
        "heldout_test_examples": heldout_examples,
        "skipped_sections": skipped_sections,
    }

    json_path = reports_dir / "results.json"
    json_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    md_lines: list[str] = [
        "# Evaluation Report",
        "",
        f"- **Generated on:** {timestamp}",
        f"- **Command:** `{cmd_used}`",
        f"- **Device:** `{device}`",
        "",
    ]

    if skipped_sections:
        md_lines.append("## Skipped Sections")
        md_lines.append("")
        for msg in skipped_sections:
            md_lines.append(f"- {msg}")
        md_lines.append("")

    if phase1_summary is not None:
        md_lines.extend(
            [
                "## Phase 1 Training History Summary (`checkpoints/history.json`)",
                "",
                f"- **Logged evaluations:** {phase1_summary['logged_steps']} (last step: {phase1_summary['last_step']})",
                f"- **Best logged validation loss:** {phase1_summary['best_val_loss']} (at step {phase1_summary['best_step']})",
                "",
            ]
        )

    if perplexity_rows:
        md_lines.extend(
            [
                "## Gutenberg 10% Validation Perplexity (256-token windows, stride 256)",
                "",
                "| Model | Parameters | Context Length | Val Loss | Perplexity |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in perplexity_rows:
            md_lines.append(
                f"| `{row['model']}` | {row['parameters']:,} | {row['context_length']} | "
                f"{row['val_loss']:.4f} | {row['perplexity']:.2f} |"
            )
        md_lines.extend(
            [
                "",
                "> **Caveat:** The pretrained model never saw this corpus split and was trained on WebText, "
                "whereas the from-scratch model trained on the other 90% of the same books.",
                "",
            ]
        )

    if instruct_eval is not None:
        md_lines.extend(
            [
                "## Instruction Validation Loss",
                "",
                f"- **Dataset:** `{instruct_eval['dataset']}` ({instruct_eval['val_examples']} validation examples)",
                f"- **Validation Loss:** {instruct_eval['val_loss']:.4f}",
                "",
            ]
        )

    md_lines.extend(
        [
            "## Side-by-Side Sample Comparison (`temperature=0.7`, `top_k=40`, `seed=123`)",
            "",
        ]
    )
    for idx, comp in enumerate(sample_comparisons, start=1):
        label = (
            comp["prompt"]
            if comp["kind"] == "plain"
            else comp["entry"]["instruction"]
        )
        md_lines.append(f"### Prompt {idx} ({comp['kind']}): {label!r}")
        md_lines.append("")
        if comp["kind"] == "instruction" and comp["entry"]["input"]:
            md_lines.append(f"- **Input:** {comp['entry']['input']!r}")
        if not comp["outputs"]:
            md_lines.append("_No models loaded for comparison._")
        for m_name, out_text in comp["outputs"].items():
            compact = out_text.replace("\n", " ")
            md_lines.append(f"- **`{m_name}`**: {compact}")
        md_lines.append("")

    if heldout_examples:
        md_lines.extend(["## Held-Out Instruction Test Examples", ""])
        for idx, ex in enumerate(heldout_examples, start=1):
            md_lines.append(f"### Test Example {idx}")
            md_lines.append(f"- **Instruction:** {ex['instruction']}")
            if ex.get("input"):
                md_lines.append(f"- **Input:** {ex['input']}")
            md_lines.append(f"- **Reference:** {ex['output']}")
            md_lines.append(f"- **Model Response:** {ex['model_response']}")
            md_lines.append("")

    md_path = reports_dir / "RESULTS.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Wrote {md_path} and {json_path}")
    if perplexity_rows:
        for row in perplexity_rows:
            print(
                f"  {row['model']}: val_loss={row['val_loss']:.4f}, ppl={row['perplexity']:.2f}"
            )
    return results_payload


def parse_eval_args() -> argparse.Namespace:
    """Parse evaluation CLI flags."""
    parser = argparse.ArgumentParser(description="Evaluate GPT-2 checkpoints and models.")
    parser.add_argument(
        "--scratch_ckpt", type=str, default="checkpoints/best_gpt2.pth"
    )
    parser.add_argument("--pretrained_size", type=str, default="small")
    parser.add_argument(
        "--instruct_ckpt", type=str, default="checkpoints/instruct_gpt2.pth"
    )
    parser.add_argument("--skip_missing", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_eval_args()
    evaluate_models(
        scratch_ckpt=args.scratch_ckpt,
        pretrained_size=args.pretrained_size,
        instruct_ckpt=args.instruct_ckpt,
        skip_missing=args.skip_missing,
        device_str=args.device,
    )
