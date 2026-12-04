"""Download, convert, and load OpenAI pretrained GPT-2 weights into GPTModel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import requests
import tiktoken
import torch
from safetensors.torch import load_file
from tqdm import tqdm

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_pretrained_config
from src.generate import generate, text_to_token_ids, token_ids_to_text
from src.model import GPTModel, count_parameters

PRETRAINED_URLS: dict[str, list[str]] = {
    "small": [
        "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors",
        "https://huggingface.co/gpt2/resolve/main/model.safetensors",
    ],
    "medium": [
        "https://huggingface.co/openai-community/gpt2-medium/resolve/main/model.safetensors",
        "https://huggingface.co/gpt2-medium/resolve/main/model.safetensors",
    ],
}

_MIN_WEIGHT_BYTES: dict[str, int] = {
    "small": 400 * 1024 * 1024,
    "medium": 1200 * 1024 * 1024,
}


def get_project_root() -> Path:
    """Resolve the repository root both from script files and notebook sessions."""
    if "__file__" in globals():
        return Path(__file__).resolve().parents[1]
    return Path.cwd()


def download_weights(size: str, cache_dir: Path | None = None) -> Path:
    """Download OpenAI GPT-2 safetensors weights with resume-safe .part staging."""
    key = size.lower().strip()
    if key not in PRETRAINED_URLS:
        raise ValueError(f"Unknown pretrained size '{size}'. Choose from: {list(PRETRAINED_URLS)}")

    target_dir = Path(cache_dir) if cache_dir is not None else get_project_root() / "pretrained"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"gpt2-{key}.safetensors"
    min_bytes = _MIN_WEIGHT_BYTES[key]

    if target_path.exists() and target_path.stat().st_size >= min_bytes:
        return target_path

    part_path = target_path.with_suffix(".safetensors.part")
    errors: list[str] = []

    for url in PRETRAINED_URLS[key]:
        try:
            with requests.get(url, stream=True, timeout=30) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                with part_path.open("wb") as fout, tqdm(
                    total=total if total > 0 else None,
                    unit="B",
                    unit_scale=True,
                    desc=f"Downloading gpt2-{key}",
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fout.write(chunk)
                            pbar.update(len(chunk))

            if part_path.stat().st_size < min_bytes:
                raise RuntimeError(
                    f"Downloaded file too small ({part_path.stat().st_size} bytes < {min_bytes} bytes)."
                )
            part_path.replace(target_path)
            return target_path
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            if part_path.exists():
                part_path.unlink()

    joined_errors = "\n  ".join(errors)
    raise RuntimeError(
        f"Failed to download GPT-2 '{key}' weights from all URLs:\n  {joined_errors}\n"
        f"If offline, manually download model.safetensors and place it at:\n  {target_path}\n"
        "On Kaggle, ensure Internet is turned ON in Notebook Settings."
    )


def _require_tensor(
    sd: dict[str, torch.Tensor],
    key: str,
    expected_shape: tuple[int, ...],
) -> torch.Tensor:
    """Fetch tensor by key and validate its exact shape."""
    if key not in sd:
        raise KeyError(f"Missing required pretrained tensor key: '{key}'")
    tensor = sd[key]
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"Shape mismatch for '{key}': expected {expected_shape}, got {tuple(tensor.shape)}"
        )
    return tensor


def hf_to_scratch_state_dict(
    hf_sd: dict[str, torch.Tensor],
    cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Pure conversion from OpenAI/HF GPT-2 state dict to our GPTModel state dict."""
    cleaned: dict[str, torch.Tensor] = {}
    for raw_key, tensor in hf_sd.items():
        key = raw_key[len("transformer.") :] if raw_key.startswith("transformer.") else raw_key
        if (
            key.endswith(".attn.bias")
            or key.endswith(".attn.masked_bias")
            or key == "lm_head.weight"
        ):
            continue
        cleaned[key] = tensor

    vocab_size = cfg["vocab_size"]
    context_length = cfg["context_length"]
    emb_dim = cfg["emb_dim"]
    n_layers = cfg["n_layers"]
    qkv_bias = cfg.get("qkv_bias", True)

    out_sd: dict[str, torch.Tensor] = {}

    wte = _require_tensor(cleaned, "wte.weight", (vocab_size, emb_dim))
    out_sd["tok_emb.weight"] = wte.clone()  # (vocab_size, emb_dim)

    if "wpe.weight" not in cleaned:
        raise KeyError("Missing required pretrained tensor key: 'wpe.weight'")
    wpe = cleaned["wpe.weight"]
    if wpe.ndim != 2 or wpe.shape[1] != emb_dim:
        raise ValueError(
            f"Shape mismatch for 'wpe.weight': expected (*, {emb_dim}), got {tuple(wpe.shape)}"
        )
    if context_length > wpe.shape[0]:
        raise ValueError(
            f"Model context_length ({context_length}) exceeds checkpoint positional embeddings ({wpe.shape[0]})."
        )
    out_sd["pos_emb.weight"] = wpe[:context_length].clone()  # (context_length, emb_dim)

    out_sd["final_norm.scale"] = _require_tensor(cleaned, "ln_f.weight", (emb_dim,)).clone()
    out_sd["final_norm.shift"] = _require_tensor(cleaned, "ln_f.bias", (emb_dim,)).clone()

    for i in range(n_layers):
        prefix_hf = f"h.{i}"
        prefix_sc = f"trf_blocks.{i}"

        out_sd[f"{prefix_sc}.norm1.scale"] = _require_tensor(
            cleaned, f"{prefix_hf}.ln_1.weight", (emb_dim,)
        ).clone()
        out_sd[f"{prefix_sc}.norm1.shift"] = _require_tensor(
            cleaned, f"{prefix_hf}.ln_1.bias", (emb_dim,)
        ).clone()
        out_sd[f"{prefix_sc}.norm2.scale"] = _require_tensor(
            cleaned, f"{prefix_hf}.ln_2.weight", (emb_dim,)
        ).clone()
        out_sd[f"{prefix_sc}.norm2.shift"] = _require_tensor(
            cleaned, f"{prefix_hf}.ln_2.bias", (emb_dim,)
        ).clone()

        # HF Conv1D stores c_attn.weight as (emb_dim, 3 * emb_dim); split on dim=1 then transpose to (out, in).
        c_attn_w = _require_tensor(
            cleaned, f"{prefix_hf}.attn.c_attn.weight", (emb_dim, 3 * emb_dim)
        )
        q_w, k_w, v_w = torch.chunk(c_attn_w, 3, dim=1)  # 3x (emb_dim, emb_dim)
        out_sd[f"{prefix_sc}.att.W_query.weight"] = q_w.t().contiguous().clone()  # (emb_dim, emb_dim)
        out_sd[f"{prefix_sc}.att.W_key.weight"] = k_w.t().contiguous().clone()  # (emb_dim, emb_dim)
        out_sd[f"{prefix_sc}.att.W_value.weight"] = v_w.t().contiguous().clone()  # (emb_dim, emb_dim)

        if qkv_bias:
            c_attn_b = _require_tensor(
                cleaned, f"{prefix_hf}.attn.c_attn.bias", (3 * emb_dim,)
            )
            q_b, k_b, v_b = torch.chunk(c_attn_b, 3, dim=0)
            out_sd[f"{prefix_sc}.att.W_query.bias"] = q_b.clone()
            out_sd[f"{prefix_sc}.att.W_key.bias"] = k_b.clone()
            out_sd[f"{prefix_sc}.att.W_value.bias"] = v_b.clone()

        # HF Conv1D stores c_proj.weight as (in, out); transpose to Linear (out, in).
        c_proj_w = _require_tensor(
            cleaned, f"{prefix_hf}.attn.c_proj.weight", (emb_dim, emb_dim)
        )
        out_sd[f"{prefix_sc}.att.out_proj.weight"] = c_proj_w.t().contiguous().clone()
        out_sd[f"{prefix_sc}.att.out_proj.bias"] = _require_tensor(
            cleaned, f"{prefix_hf}.attn.c_proj.bias", (emb_dim,)
        ).clone()

        # FeedForward layers: Linear(emb_dim, 4*emb_dim) at layers.0, Linear(4*emb_dim, emb_dim) at layers.2.
        mlp_fc_w = _require_tensor(
            cleaned, f"{prefix_hf}.mlp.c_fc.weight", (emb_dim, 4 * emb_dim)
        )
        out_sd[f"{prefix_sc}.ff.layers.0.weight"] = mlp_fc_w.t().contiguous().clone()
        out_sd[f"{prefix_sc}.ff.layers.0.bias"] = _require_tensor(
            cleaned, f"{prefix_hf}.mlp.c_fc.bias", (4 * emb_dim,)
        ).clone()

        mlp_proj_w = _require_tensor(
            cleaned, f"{prefix_hf}.mlp.c_proj.weight", (4 * emb_dim, emb_dim)
        )
        out_sd[f"{prefix_sc}.ff.layers.2.weight"] = mlp_proj_w.t().contiguous().clone()
        out_sd[f"{prefix_sc}.ff.layers.2.bias"] = _require_tensor(
            cleaned, f"{prefix_hf}.mlp.c_proj.bias", (emb_dim,)
        ).clone()

    if cfg.get("tie_weights", True):
        out_sd["out_head.weight"] = out_sd["tok_emb.weight"]

    return out_sd


def scratch_to_hf_state_dict(
    sd: dict[str, torch.Tensor],
    cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Convert our GPTModel state dict back to OpenAI/HF GPT-2 Conv1D layout."""
    vocab_size = cfg["vocab_size"]
    context_length = cfg["context_length"]
    emb_dim = cfg["emb_dim"]
    n_layers = cfg["n_layers"]
    qkv_bias = cfg.get("qkv_bias", True)

    hf_sd: dict[str, torch.Tensor] = {
        "wte.weight": _require_tensor(sd, "tok_emb.weight", (vocab_size, emb_dim)).clone(),
        "wpe.weight": _require_tensor(sd, "pos_emb.weight", (context_length, emb_dim)).clone(),
        "ln_f.weight": _require_tensor(sd, "final_norm.scale", (emb_dim,)).clone(),
        "ln_f.bias": _require_tensor(sd, "final_norm.shift", (emb_dim,)).clone(),
    }

    for i in range(n_layers):
        prefix_sc = f"trf_blocks.{i}"
        prefix_hf = f"h.{i}"

        hf_sd[f"{prefix_hf}.ln_1.weight"] = _require_tensor(
            sd, f"{prefix_sc}.norm1.scale", (emb_dim,)
        ).clone()
        hf_sd[f"{prefix_hf}.ln_1.bias"] = _require_tensor(
            sd, f"{prefix_sc}.norm1.shift", (emb_dim,)
        ).clone()
        hf_sd[f"{prefix_hf}.ln_2.weight"] = _require_tensor(
            sd, f"{prefix_sc}.norm2.scale", (emb_dim,)
        ).clone()
        hf_sd[f"{prefix_hf}.ln_2.bias"] = _require_tensor(
            sd, f"{prefix_sc}.norm2.shift", (emb_dim,)
        ).clone()

        q_w = _require_tensor(sd, f"{prefix_sc}.att.W_query.weight", (emb_dim, emb_dim)).t()
        k_w = _require_tensor(sd, f"{prefix_sc}.att.W_key.weight", (emb_dim, emb_dim)).t()
        v_w = _require_tensor(sd, f"{prefix_sc}.att.W_value.weight", (emb_dim, emb_dim)).t()
        hf_sd[f"{prefix_hf}.attn.c_attn.weight"] = torch.cat([q_w, k_w, v_w], dim=1).contiguous()

        if qkv_bias:
            q_b = _require_tensor(sd, f"{prefix_sc}.att.W_query.bias", (emb_dim,))
            k_b = _require_tensor(sd, f"{prefix_sc}.att.W_key.bias", (emb_dim,))
            v_b = _require_tensor(sd, f"{prefix_sc}.att.W_value.bias", (emb_dim,))
            hf_sd[f"{prefix_hf}.attn.c_attn.bias"] = torch.cat([q_b, k_b, v_b], dim=0).contiguous()

        hf_sd[f"{prefix_hf}.attn.c_proj.weight"] = (
            _require_tensor(sd, f"{prefix_sc}.att.out_proj.weight", (emb_dim, emb_dim))
            .t()
            .contiguous()
            .clone()
        )
        hf_sd[f"{prefix_hf}.attn.c_proj.bias"] = _require_tensor(
            sd, f"{prefix_sc}.att.out_proj.bias", (emb_dim,)
        ).clone()

        hf_sd[f"{prefix_hf}.mlp.c_fc.weight"] = (
            _require_tensor(sd, f"{prefix_sc}.ff.layers.0.weight", (4 * emb_dim, emb_dim))
            .t()
            .contiguous()
            .clone()
        )
        hf_sd[f"{prefix_hf}.mlp.c_fc.bias"] = _require_tensor(
            sd, f"{prefix_sc}.ff.layers.0.bias", (4 * emb_dim,)
        ).clone()

        hf_sd[f"{prefix_hf}.mlp.c_proj.weight"] = (
            _require_tensor(sd, f"{prefix_sc}.ff.layers.2.weight", (emb_dim, 4 * emb_dim))
            .t()
            .contiguous()
            .clone()
        )
        hf_sd[f"{prefix_hf}.mlp.c_proj.bias"] = _require_tensor(
            sd, f"{prefix_sc}.ff.layers.2.bias", (emb_dim,)
        ).clone()

    return hf_sd


def load_pretrained_into(
    model: GPTModel,
    size: str,
    cache_dir: Path | None = None,
) -> GPTModel:
    """Download/load OpenAI GPT-2 safetensors weights into an existing GPTModel."""
    weights_path = download_weights(size, cache_dir=cache_dir)
    hf_sd = load_file(str(weights_path), device="cpu")
    converted = hf_to_scratch_state_dict(hf_sd, model.cfg)

    with torch.no_grad():
        target_sd = model.state_dict()
        for key, tensor in converted.items():
            if key == "out_head.weight" and model.cfg.get("tie_weights", True):
                continue
            target_sd[key].copy_(tensor.to(dtype=target_sd[key].dtype, device=target_sd[key].device))

    if model.cfg.get("tie_weights", True):
        assert (
            model.out_head.weight is model.tok_emb.weight
        ), "Weight tying broke after loading pretrained weights."
    return model


def build_pretrained_model(
    size: str = "small",
    context_length: int = 1024,
    device: torch.device | str | None = None,
    cache_dir: Path | None = None,
) -> GPTModel:
    """Construct GPTModel with pretrained config, load OpenAI weights, and print params."""
    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    cfg = get_pretrained_config(size, context_length=context_length)
    model = GPTModel(cfg).to(resolved_device)
    load_pretrained_into(model, size=size, cache_dir=cache_dir)
    count_parameters(model)
    return model


def parse_args() -> argparse.Namespace:
    """Parse CLI options for loading and sampling pretrained GPT-2."""
    parser = argparse.ArgumentParser(
        description="Download, load, and sample OpenAI pretrained GPT-2 weights."
    )
    parser.add_argument("--size", choices=["small", "medium"], default="small")
    parser.add_argument("--context_length", type=int, default=1024)
    parser.add_argument("--prompt", type=str, default="Every effort moves you")
    parser.add_argument("--max_tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_pretrained_model(
        size=args.size,
        context_length=args.context_length,
        device=device,
    )
    model.eval()
    tokenizer = tiktoken.get_encoding("gpt2")
    encoded = text_to_token_ids(args.prompt, tokenizer).to(device)
    out_ids = generate(
        model=model,
        idx=encoded,
        max_new_tokens=args.max_tokens,
        context_size=args.context_length,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(token_ids_to_text(out_ids, tokenizer))
