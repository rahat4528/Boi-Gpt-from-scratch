"""Instruction dataset download, Alpaca prompt formatting, collation, and extraction."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable

import requests
import tiktoken
import torch
from torch.utils.data import Dataset

INSTRUCTION_URLS: dict[str, str] = {
    "raschka": (
        "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
        "ch07/01_main-chapter-code/instruction-data.json"
    ),
    "alpaca-cleaned": (
        "https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/"
        "alpaca_data_cleaned.json"
    ),
}


def get_project_root() -> Path:
    """Resolve the repository root both from script files and notebook sessions."""
    if "__file__" in globals():
        return Path(__file__).resolve().parents[1]
    return Path.cwd()


def _validate_entries(raw_data: Any) -> list[dict[str, str]]:
    """Verify JSON payload is a list of instruction/input/output string dicts."""
    if not isinstance(raw_data, list):
        raise ValueError("Instruction dataset JSON must be a list of objects.")
    validated: list[dict[str, str]] = []
    for idx, entry in enumerate(raw_data):
        if not isinstance(entry, dict):
            raise ValueError(f"Entry {idx} is not a JSON object.")
        for key in ("instruction", "input", "output"):
            if key not in entry or not isinstance(entry[key], str):
                raise ValueError(
                    f"Entry {idx} must contain string field '{key}'."
                )
        validated.append(
            {
                "instruction": entry["instruction"],
                "input": entry["input"],
                "output": entry["output"],
            }
        )
    return validated


def download_instruction_data(
    path: str | Path | None = None,
    which: str = "raschka",
    max_examples: int | None = None,
) -> list[dict[str, str]]:
    """Load or download instruction-tuning JSON data and validate schema."""
    root = get_project_root()
    cache_dir = root / "data" / "instruct"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if path is not None:
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = root / resolved
        if not resolved.exists():
            raise FileNotFoundError(f"Instruction JSON file not found: {resolved}")
        data = _validate_entries(json.loads(resolved.read_text(encoding="utf-8")))
    else:
        key = which.lower().strip()
        if key not in INSTRUCTION_URLS:
            raise ValueError(
                f"Unknown instruction dataset '{which}'. Valid: {list(INSTRUCTION_URLS)}"
            )
        filename = "instruction-data.json" if key == "raschka" else "alpaca_data_cleaned.json"
        cached_path = cache_dir / filename

        if not cached_path.exists():
            url = INSTRUCTION_URLS[key]
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            cached_path.write_text(resp.text, encoding="utf-8")

        data = _validate_entries(json.loads(cached_path.read_text(encoding="utf-8")))
        if key == "alpaca-cleaned" and max_examples is None:
            max_examples = 5000

    if max_examples is not None and max_examples > 0:
        data = data[:max_examples]
    return data


def format_prompt(entry: dict[str, str]) -> str:
    """Format an instruction entry in Alpaca style ending with '### Response:\\n'."""
    prompt = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        f"### Instruction:\n{entry['instruction']}"
    )
    if entry.get("input", "").strip():
        prompt += f"\n\n### Input:\n{entry['input']}"
    prompt += "\n\n### Response:\n"
    return prompt


def split_data(
    data: list[dict[str, str]],
    seed: int = 123,
    ratios: tuple[float, float, float] = (0.85, 0.10, 0.05),
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Deterministically shuffle and split data into (train, test, val) lists."""
    items = list(data)
    random.Random(seed).shuffle(items)
    n_total = len(items)
    n_train = int(n_total * ratios[0])
    n_test = int(n_total * ratios[1])
    train_data = items[:n_train]
    test_data = items[n_train : n_train + n_test]
    val_data = items[n_train + n_test :]
    return train_data, test_data, val_data


class InstructionDataset(Dataset):
    """Pre-tokenized Alpaca instruction dataset storing prompt lengths for loss masking."""

    def __init__(
        self,
        data: list[dict[str, str]],
        tokenizer: tiktoken.Encoding,
        max_length: int,
    ) -> None:
        """Tokenize full prompt+response texts and drop prompts exceeding max_length."""
        self.samples: list[dict[str, Any]] = []
        self.dropped_count = 0

        for entry in data:
            prompt_text = format_prompt(entry)
            prompt_ids = tokenizer.encode(prompt_text, allowed_special={"<|endoftext|>"})
            if len(prompt_ids) > max_length:
                self.dropped_count += 1
                continue
            full_text = prompt_text + entry["output"]
            full_ids = tokenizer.encode(full_text, allowed_special={"<|endoftext|>"})
            self.samples.append(
                {
                    "token_ids": full_ids,
                    "prompt_len": len(prompt_ids),
                }
            )

        if self.dropped_count > 0:
            print(
                f"Dropped {self.dropped_count} instruction example(s) whose prompt "
                f"exceeded max_length={max_length}."
            )

    def __len__(self) -> int:
        """Return the number of retained instruction examples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return token IDs and prompt token length for one example."""
        return self.samples[idx]


def make_collate_fn(
    pad_id: int = 50256,
    max_length: int | None = None,
    ignore_index: int = -100,
    mask_instruction: bool = True,
) -> Callable[[list[dict[str, Any]]], tuple[torch.Tensor, torch.Tensor]]:
    """Build a batch collate function with right-side padding and instruction masking.

    Because padding is placed on the right and GPTModel uses a causal upper-triangular
    attention mask, earlier real tokens never attend to right-side padding tokens, so no
    separate padding attention mask is required.
    """

    def collate_fn(
        batch: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sequences: list[list[int]] = []
        prompt_lens: list[int] = []
        orig_lens: list[int] = []

        for item in batch:
            seq = list(item["token_ids"]) + [pad_id]
            if max_length is not None and len(seq) > max_length:
                seq = seq[:max_length]
            sequences.append(seq)
            prompt_lens.append(int(item["prompt_len"]))
            orig_lens.append(len(seq))

        batch_max_len = max(len(seq) for seq in sequences)
        inputs_list: list[torch.Tensor] = []
        targets_list: list[torch.Tensor] = []

        for seq, prompt_len, orig_len in zip(sequences, prompt_lens, orig_lens):
            padded = seq + [pad_id] * (batch_max_len - len(seq))
            padded_tensor = torch.tensor(padded, dtype=torch.long)
            inputs = padded_tensor[:-1]  # (T_batch,)
            targets = padded_tensor[1:].clone()  # (T_batch,)

            # Keep the first EOS/pad token at index (orig_len - 2) if appended; mask all later pads.
            if orig_len - 1 < targets.numel():
                targets[orig_len - 1 :] = ignore_index

            # Mask target positions t where target token index (t + 1) belongs to the prompt.
            if mask_instruction and prompt_len > 1:
                mask_end = min(prompt_len - 1, targets.numel())
                targets[:mask_end] = ignore_index

            inputs_list.append(inputs)
            targets_list.append(targets)

        return torch.stack(inputs_list), torch.stack(targets_list)

    return collate_fn


def extract_response(generated_text: str, prompt_text: str) -> str:
    """Strip the prompt and '### Response:' header, trimming at <|endoftext|>."""
    text = generated_text
    if prompt_text and text.startswith(prompt_text):
        text = text[len(prompt_text) :]
    elif "### Response:" in text:
        text = text.split("### Response:", 1)[1]

    if "### Response:" in text:
        text = text.split("### Response:", 1)[1]

    if "<|endoftext|>" in text:
        text = text.split("<|endoftext|>", 1)[0]

    return text.strip()
