"""Tokenization, sliding-window dataset, and DataLoader utilities."""

from __future__ import annotations

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


class GPTDatasetV1(Dataset):
    """Memory-efficient sliding-window next-token prediction dataset."""

    def __init__(
        self,
        txt: str,
        tokenizer: tiktoken.Encoding,
        max_length: int,
        stride: int,
    ) -> None:
        """Tokenize text into a single 1D LongTensor and index sliding windows."""
        if max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        if stride <= 0:
            raise ValueError(f"stride must be positive, got {stride}")

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        n_tokens = len(token_ids)
        if n_tokens <= max_length:
            raise ValueError(
                f"Token count ({n_tokens}) must exceed max_length ({max_length})."
            )

        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.max_length = max_length
        # Store range object directly so window offsets take O(1) memory.
        self.start_indices = range(0, n_tokens - max_length, stride)

    def __len__(self) -> int:
        """Return the number of sliding windows."""
        return len(self.start_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (input_ids, target_ids) shifted by one token."""
        start = self.start_indices[idx]
        input_ids = self.token_ids[start : start + self.max_length]
        target_ids = self.token_ids[start + 1 : start + self.max_length + 1]
        return input_ids, target_ids


def split_text(text: str, train_ratio: float) -> tuple[str, str]:
    """Split text into (train_text, val_text) at a character boundary."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    split_idx = int(train_ratio * len(text))
    return text[:split_idx], text[split_idx:]


def create_dataloader(
    txt: str,
    batch_size: int = 8,
    max_length: int = 256,
    stride: int = 256,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    tokenizer: tiktoken.Encoding | None = None,
    seed: int = 123,
) -> DataLoader:
    """Build a reproducible DataLoader over sliding token windows."""
    if tokenizer is None:
        tokenizer = tiktoken.get_encoding("gpt2")

    dataset = GPTDatasetV1(
        txt=txt,
        tokenizer=tokenizer,
        max_length=max_length,
        stride=stride,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        generator=generator if shuffle else None,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )


if __name__ == "__main__":
    sample_text = (
        "It is a truth universally acknowledged, that a single man in possession "
        "of a good fortune, must be in want of a wife. " * 20
    )
    loader = create_dataloader(
        txt=sample_text,
        batch_size=2,
        max_length=16,
        stride=8,
        shuffle=False,
        drop_last=True,
        num_workers=0,
    )
    x_batch, y_batch = next(iter(loader))
    assert x_batch.shape == (2, 16), f"Unexpected input shape: {x_batch.shape}"
    assert y_batch.shape == (2, 16), f"Unexpected target shape: {y_batch.shape}"
    # Verify target_ids are shifted right by 1 token relative to input_ids.
    assert torch.equal(x_batch[:, 1:], y_batch[:, :-1]), "Target shift mismatch"
    print(f"Dataset check passed: input shape={tuple(x_batch.shape)}, target shape={tuple(y_batch.shape)}")
