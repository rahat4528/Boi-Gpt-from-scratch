"""FastAPI backend for Boi-GPT Studio with SSE token streaming and model telemetry."""

from __future__ import annotations

import json
import math
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator

import tiktoken
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.demo_bootstrap import (
    ensure_bootstrap_checkpoint,
    measure_architecture_comparison,
)
from src.config import TRAIN_CONFIG, get_config
from src.dataset import create_dataloader, split_text
from src.model import GPTModel
from src.modern import ModernGPTModel
from src.train import calc_loss_loader

TOKENIZER = tiktoken.get_encoding("gpt2")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_CACHE: dict[str, tuple[GPTModel, dict[str, Any]]] = {}
_BENCHMARK_CACHE: dict[str, Any] | None = None

_TOKEN_PALETTE = [
    "#38bdf8",
    "#34d399",
    "#fbbf24",
    "#f472b6",
    "#a78bfa",
    "#fb7185",
    "#2dd4bf",
    "#60a5fa",
]


def _resolve_checkpoint(name_or_path: str) -> Path:
    ckpt_dir = ROOT / "checkpoints"
    candidate = Path(name_or_path)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    in_dir = ckpt_dir / candidate.name
    if in_dir.exists():
        return in_dir
    rel = ROOT / candidate
    if rel.exists():
        return rel
    raise HTTPException(
        status_code=404,
        detail=f"Checkpoint '{name_or_path}' not found in {ckpt_dir}",
    )


def _unique_params(model: torch.nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def _load_model(ckpt_name: str) -> tuple[GPTModel, dict[str, Any]]:
    path = _resolve_checkpoint(ckpt_name)
    key = str(path.resolve())
    mtime = path.stat().st_mtime
    if key in _MODEL_CACHE and _MODEL_CACHE[key][1].get("_mtime") == mtime:
        return _MODEL_CACHE[key]

    try:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)

    cfg = ckpt.get("config") or get_config("fast")
    arch = ckpt.get("arch", "classic")
    model: torch.nn.Module = (
        ModernGPTModel(cfg).to(DEVICE) if arch == "modern" else GPTModel(cfg).to(DEVICE)
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    meta = {
        "name": path.name,
        "arch": arch,
        "config": cfg,
        "epoch": ckpt.get("epoch"),
        "step": ckpt.get("step"),
        "val_loss": ckpt.get("val_loss"),
        "params": _unique_params(model),
        "_mtime": mtime,
    }
    _MODEL_CACHE[key] = (model, meta)
    return model, meta


def _list_checkpoints() -> list[dict[str, Any]]:
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for path in sorted(ckpt_dir.glob("*.pth")):
        try:
            _, meta = _load_model(path.name)
            items.append({k: v for k, v in meta.items() if k != "_mtime"})
        except Exception as exc:
            items.append({"name": path.name, "error": str(exc)})
    return items


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_bootstrap_checkpoint(ROOT)
    yield


app = FastAPI(title="Boi-GPT Studio API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TokenizeRequest(BaseModel):
    text: str = ""


class InspectRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    checkpoint: str = "best_gpt2.pth"
    temperature: float = Field(default=1.0, ge=0.0, le=2.0)
    top_k: int = Field(default=0, ge=0, le=200)


class StreamRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    checkpoint: str = "best_gpt2.pth"
    max_tokens: int = Field(default=32, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=200)
    seed: int = 123


class CompareRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    checkpoint_a: str
    checkpoint_b: str
    max_tokens: int = Field(default=40, ge=1, le=200)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=200)
    seed: int = 123


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    """Return runtime device info, available checkpoints, and offline capability."""
    ensure_bootstrap_checkpoint(ROOT)
    checkpoints = _list_checkpoints()
    corpus_path = ROOT / "data" / "corpus.txt"
    active = next((c["name"] for c in checkpoints if "error" not in c), None)
    return {
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available(),
        "pytorch_version": torch.__version__,
        "active_checkpoint": active,
        "offline": True,
        "checkpoints": checkpoints,
        "corpus_available": corpus_path.exists(),
    }


@app.post("/api/tokenize")
def tokenize_text(req: TokenizeRequest) -> dict[str, Any]:
    """Encode text into GPT-2 BPE token chips with color tags."""
    ids = TOKENIZER.encode(req.text, allowed_special={"<|endoftext|>"})
    tokens = [
        {
            "index": idx,
            "id": tok_id,
            "text": TOKENIZER.decode([tok_id]),
            "color": _TOKEN_PALETTE[idx % len(_TOKEN_PALETTE)],
        }
        for idx, tok_id in enumerate(ids)
    ]
    return {"count": len(tokens), "tokens": tokens}


@app.post("/api/inspect")
def inspect_prompt(req: InspectRequest) -> dict[str, Any]:
    """Run forward_with_telemetry and return attention matrices, layer norms, and top logits."""
    model, meta = _load_model(req.checkpoint)
    cfg = meta["config"]
    ids = TOKENIZER.encode(req.prompt, allowed_special={"<|endoftext|>"})
    if not ids:
        raise HTTPException(status_code=400, detail="Prompt produced zero tokens.")

    max_inspect_tokens = min(48, cfg["context_length"])
    ids = ids[-max_inspect_tokens:]
    idx_tensor = torch.tensor(ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

    with torch.no_grad():
        logits, tel = model.forward_with_telemetry(idx_tensor)
        last_logits = logits[0, -1, :]
        _, top_candidates = _next_token_distribution(
            last_logits, temperature=req.temperature, top_k=req.top_k
        )

    tokens = [
        {"index": i, "id": tid, "text": TOKENIZER.decode([tid])}
        for i, tid in enumerate(ids)
    ]
    attn_nested = [
        [
            [[round(float(v), 4) for v in row] for row in head]
            for head in layer_attn[0].tolist()
        ]
        for layer_attn in tel["attentions"]
    ]

    return {
        "checkpoint": meta["name"],
        "tokens": tokens,
        "n_layers": cfg["n_layers"],
        "n_heads": cfg["n_heads"],
        "attentions": attn_nested,
        "layer_activations": tel["layer_activations"],
        "top_candidates": top_candidates,
    }


def _next_token_distribution(
    logits_row: torch.Tensor,
    temperature: float,
    top_k: int,
) -> tuple[int, list[dict[str, Any]]]:
    """Compute filtered Top-10 candidates and sample or argmax next token."""
    filtered = logits_row.clone()
    if top_k > 0:
        k = min(top_k, filtered.size(-1))
        top_vals, _ = torch.topk(filtered, k)
        filtered = torch.where(
            filtered < top_vals[-1],
            torch.tensor(float("-inf"), device=filtered.device, dtype=filtered.dtype),
            filtered,
        )

    if temperature > 0.0:
        probs = F.softmax(filtered / temperature, dim=-1)
        next_id = int(torch.multinomial(probs, num_samples=1).item())
    else:
        probs = F.softmax(filtered, dim=-1)
        next_id = int(torch.argmax(filtered, dim=-1).item())

    top_p, top_i = torch.topk(probs, k=min(10, probs.size(-1)))
    candidates = [
        {
            "token_id": int(tid),
            "token_text": TOKENIZER.decode([int(tid)]),
            "prob": round(float(p), 5),
        }
        for tid, p in zip(top_i.tolist(), top_p.tolist())
    ]
    return next_id, candidates


@app.post("/api/stream")
def stream_generation(req: StreamRequest) -> StreamingResponse:
    """Stream generated tokens and live Top-10 probabilities via Server-Sent Events."""
    model, meta = _load_model(req.checkpoint)
    context_size = meta["config"]["context_length"]
    ids = TOKENIZER.encode(req.prompt, allowed_special={"<|endoftext|>"})
    if not ids:
        raise HTTPException(status_code=400, detail="Prompt produced zero tokens.")

    def event_stream() -> Iterator[str]:
        torch.manual_seed(req.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(req.seed)

        idx = torch.tensor(ids, dtype=torch.long, device=DEVICE).unsqueeze(0)
        start_time = time.perf_counter()
        generated_ids: list[int] = []

        for step in range(1, req.max_tokens + 1):
            t_step = time.perf_counter()
            idx_cond = idx[:, -context_size:]
            with torch.no_grad():
                logits = model(idx_cond)
            next_id, candidates = _next_token_distribution(
                logits[0, -1, :], req.temperature, req.top_k
            )
            idx = torch.cat(
                [idx, torch.tensor([[next_id]], dtype=torch.long, device=DEVICE)],
                dim=1,
            )
            generated_ids.append(next_id)
            tok_text = TOKENIZER.decode([next_id])
            payload = {
                "step": step,
                "token_id": next_id,
                "token_text": tok_text,
                "top_candidates": candidates,
                "latency_ms": round((time.perf_counter() - t_step) * 1000.0, 1),
            }
            yield f"event: token\ndata: {json.dumps(payload)}\n\n"
            if next_id == 50256:
                break

        full_text = TOKENIZER.decode(idx[0].tolist())
        done_payload = {
            "full_text": full_text,
            "total_tokens": len(generated_ids),
            "elapsed_ms": round((time.perf_counter() - start_time) * 1000.0, 1),
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/api/compare")
def compare_checkpoints(req: CompareRequest) -> dict[str, Any]:
    """Generate side-by-side outputs and validation slice perplexity for two checkpoints."""
    corpus_path = ROOT / "data" / "corpus.txt"
    val_slice_text: str | None = None
    if corpus_path.exists():
        raw_text = corpus_path.read_text(encoding="utf-8")
        _, val_text = split_text(raw_text, TRAIN_CONFIG["train_ratio"])
        val_slice_text = val_text[:40_000]

    def run_one(ckpt_name: str) -> dict[str, Any]:
        model, meta = _load_model(ckpt_name)
        cfg = meta["config"]
        torch.manual_seed(req.seed)
        ids = TOKENIZER.encode(req.prompt, allowed_special={"<|endoftext|>"})
        idx = torch.tensor(ids, dtype=torch.long, device=DEVICE).unsqueeze(0)
        t0 = time.perf_counter()
        for _ in range(req.max_tokens):
            with torch.no_grad():
                logits = model(idx[:, -cfg["context_length"] :])
            next_id, _ = _next_token_distribution(
                logits[0, -1, :], req.temperature, req.top_k
            )
            idx = torch.cat(
                [idx, torch.tensor([[next_id]], dtype=torch.long, device=DEVICE)],
                dim=1,
            )
            if next_id == 50256:
                break
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        slice_ppl = None
        if val_slice_text:
            try:
                loader = create_dataloader(
                    txt=val_slice_text,
                    batch_size=4,
                    max_length=min(128, cfg["context_length"]),
                    stride=min(128, cfg["context_length"]),
                    shuffle=False,
                    drop_last=False,
                    num_workers=0,
                    tokenizer=TOKENIZER,
                    seed=123,
                )
                val_loss = calc_loss_loader(loader, model, DEVICE, num_batches=4)
                slice_ppl = round(math.exp(min(val_loss, 20.0)), 2)
            except Exception:
                slice_ppl = None

        return {
            "checkpoint": meta["name"],
            "params": meta["params"],
            "epoch": meta["epoch"],
            "saved_val_loss": meta["val_loss"],
            "val_slice_ppl": slice_ppl,
            "latency_ms": gen_ms,
            "output": TOKENIZER.decode(idx[0].tolist()),
        }

    return {
        "prompt": req.prompt,
        "a": run_one(req.checkpoint_a),
        "b": run_one(req.checkpoint_b),
    }


@app.post("/api/micro-train")
async def micro_train_domain(
    file: UploadFile | None = File(default=None),
    text: str = Form(default=""),
    base_checkpoint: str = Form(default=""),
    checkpoint_name: str = Form(default="domain_custom.pth"),
    steps: int = Form(default=20),
    lr: float = Form(default=5e-4),
) -> StreamingResponse:
    """Micro-train on uploaded .txt or pasted text and stream step loss via SSE."""
    raw_text = text
    if file is not None:
        raw_bytes = await file.read()
        raw_text = raw_bytes.decode("utf-8", errors="replace")

    if len(raw_text.strip()) < 40:
        raise HTTPException(
            status_code=400,
            detail="Provide at least 40 characters of domain text for micro-training.",
        )

    steps = max(3, min(steps, 100))
    safe_name = Path(checkpoint_name).name
    if not safe_name.endswith(".pth"):
        safe_name += ".pth"

    token_ids = TOKENIZER.encode(raw_text, allowed_special={"<|endoftext|>"})
    if len(token_ids) < 20:
        token_ids = token_ids * max(2, (32 // max(1, len(token_ids))) + 1)

    if base_checkpoint.strip():
        base_model, base_meta = _load_model(base_checkpoint)
        cfg = dict(base_meta["config"])
        model = GPTModel(cfg).to(DEVICE)
        model.load_state_dict(base_model.state_dict())
    else:
        cfg = get_config("fast")
        model = GPTModel(cfg).to(DEVICE)

    seq_len = min(64, cfg["context_length"], max(8, len(token_ids) - 2))
    while len(token_ids) <= seq_len + 1:
        token_ids = token_ids + token_ids

    def train_stream() -> Iterator[str]:
        torch.manual_seed(123)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
        n_windows = max(1, len(token_ids) - seq_len - 1)
        final_loss = 0.0

        for step in range(1, steps + 1):
            starts = [
                ((step - 1) * 7 + k * 13) % n_windows
                for k in range(2)
            ]
            x_batch = torch.stack(
                [torch.tensor(token_ids[s : s + seq_len], dtype=torch.long) for s in starts]
            ).to(DEVICE)
            y_batch = torch.stack(
                [
                    torch.tensor(token_ids[s + 1 : s + seq_len + 1], dtype=torch.long)
                    for s in starts
                ]
            ).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = F.cross_entropy(logits.flatten(0, 1), y_batch.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            final_loss = float(loss.item())

            sample = ""
            if step == steps or step % 5 == 0:
                model.eval()
                prompt_ids = torch.tensor(
                    token_ids[: min(6, len(token_ids))], dtype=torch.long, device=DEVICE
                ).unsqueeze(0)
                for _ in range(16):
                    with torch.no_grad():
                        lg = model(prompt_ids[:, -cfg["context_length"] :])
                    nxt = int(torch.argmax(lg[0, -1, :]).item())
                    prompt_ids = torch.cat(
                        [prompt_ids, torch.tensor([[nxt]], device=DEVICE)], dim=1
                    )
                sample = TOKENIZER.decode(prompt_ids[0].tolist())
                model.train()

            yield f"event: step\ndata: {json.dumps({'step': step, 'total_steps': steps, 'loss': round(final_loss, 4), 'sample': sample})}\n\n"

        out_path = ROOT / "checkpoints" / safe_name
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": cfg,
                "epoch": 1,
                "step": steps,
                "val_loss": final_loss,
                "domain_micro_trained": True,
            },
            out_path,
        )
        _MODEL_CACHE.pop(str(out_path.resolve()), None)
        yield f"event: done\ndata: {json.dumps({'checkpoint': safe_name, 'final_loss': round(final_loss, 4)})}\n\n"

    return StreamingResponse(train_stream(), media_type="text/event-stream")


@app.get("/api/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    """Return Classic vs Modern Transformer benchmarks and training curves."""
    global _BENCHMARK_CACHE
    if _BENCHMARK_CACHE is None:
        _BENCHMARK_CACHE = measure_architecture_comparison(DEVICE)

    history_data = None
    history_path = ROOT / "checkpoints" / "history.json"
    if history_path.exists():
        history_data = json.loads(history_path.read_text(encoding="utf-8"))

    results_data = None
    results_path = ROOT / "reports" / "results.json"
    if results_path.exists():
        results_data = json.loads(results_path.read_text(encoding="utf-8"))

    trained_metrics: list[dict[str, Any]] = []
    ckpt_dir = ROOT / "checkpoints"
    if ckpt_dir.exists():
        for m_path in sorted(ckpt_dir.glob("*_metrics.json")):
            try:
                trained_metrics.append(json.loads(m_path.read_text(encoding="utf-8")))
            except Exception:
                pass

    return {
        "device": str(DEVICE),
        "architectures": _BENCHMARK_CACHE,
        "history": history_data,
        "evaluation": results_data,
        "trained_metrics": trained_metrics,
    }
