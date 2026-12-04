"""Tests for telemetry export, ModernGPTModel, bootstrap, and FastAPI endpoints."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from fastapi.testclient import TestClient

from backend.demo_bootstrap import ensure_bootstrap_checkpoint
from backend.main import app
from src.config import get_config
from src.model import GPTModel
from src.modern import ModernGPTModel


def check_classic_telemetry() -> None:
    """Verify GPTModel.forward_with_telemetry matches forward() logits and returns attentions."""
    cfg = get_config("fast")
    cfg["drop_rate"] = 0.0
    model = GPTModel(cfg).eval()
    x = torch.randint(0, cfg["vocab_size"], (1, 12))
    with torch.no_grad():
        logits_plain = model(x)
        logits_tel, tel = model.forward_with_telemetry(x)
    assert torch.allclose(logits_plain, logits_tel, atol=1e-6)
    assert len(tel["attentions"]) == cfg["n_layers"]
    assert tel["attentions"][0].shape == (1, cfg["n_heads"], 12, 12)
    assert len(tel["layer_activations"]) == cfg["n_layers"]


def check_modern_model() -> None:
    """Verify ModernGPTModel (RMSNorm + RoPE + SwiGLU) shapes, causal mask, and tying."""
    cfg = get_config("fast")
    cfg["drop_rate"] = 0.0
    model = ModernGPTModel(cfg).eval()
    assert model.out_head.weight is model.tok_emb.weight

    x1 = torch.randint(0, cfg["vocab_size"], (1, 12))
    x2 = x1.clone()
    x2[:, 6:] = torch.randint(0, cfg["vocab_size"], (1, 6))
    with torch.no_grad():
        l1, tel = model.forward_with_telemetry(x1)
        l2 = model(x2)
    assert l1.shape == (1, 12, cfg["vocab_size"])
    assert torch.allclose(l1[:, :6, :], l2[:, :6, :], atol=1e-5)
    assert len(tel["attentions"]) == cfg["n_layers"]


def check_bootstrap_creation() -> None:
    """Verify ensure_bootstrap_checkpoint builds a valid checkpoint in an empty dir."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        ckpt_path = ensure_bootstrap_checkpoint(tmp_root, steps=3)
        assert ckpt_path is not None and ckpt_path.exists()
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert "model_state_dict" in payload and "config" in payload


def check_backend_endpoints() -> None:
    """Verify all 7 FastAPI endpoints (/status, /tokenize, /inspect, /stream, /compare, /micro-train, /benchmarks)."""
    with TestClient(app) as client:
        status_resp = client.get("/api/status")
        assert status_resp.status_code == 200
        status_data = status_resp.json()
        assert status_data["checkpoints"], "Expected at least one checkpoint"
        assert status_data.get("offline") is True
        assert status_data.get("active_checkpoint")
        ckpt_name = status_data["active_checkpoint"]

        tok_resp = client.post("/api/tokenize", json={"text": "I am hungry "})
        assert tok_resp.status_code == 200
        assert tok_resp.json()["count"] >= 3

        insp_low = client.post(
            "/api/inspect",
            json={"prompt": "I am hungry ", "checkpoint": ckpt_name, "temperature": 0.2, "top_k": 40},
        )
        insp_high = client.post(
            "/api/inspect",
            json={"prompt": "I am hungry ", "checkpoint": ckpt_name, "temperature": 1.2, "top_k": 40},
        )
        assert insp_low.status_code == 200 and insp_high.status_code == 200
        insp_data = insp_low.json()
        t_len = len(insp_data["tokens"])
        assert len(insp_data["top_candidates"]) == 10
        assert len(insp_data["attentions"]) == insp_data["n_layers"]
        assert len(insp_data["attentions"][0]) == insp_data["n_heads"]
        assert len(insp_data["attentions"][0][0]) == t_len
        assert len(insp_data["attentions"][0][0][0]) == t_len
        # Verify upper-triangular causal mask zeros (j > i)
        for i in range(t_len):
            for j in range(i + 1, t_len):
                assert insp_data["attentions"][0][0][i][j] == 0.0
        # Verify top probability reacts to temperature (sharper at 0.2 than 1.2)
        assert (
            insp_low.json()["top_candidates"][0]["prob"]
            > insp_high.json()["top_candidates"][0]["prob"]
        )

        stream_resp = client.post(
            "/api/stream",
            json={
                "prompt": "I am hungry ",
                "checkpoint": ckpt_name,
                "max_tokens": 4,
                "temperature": 0.8,
                "top_k": 20,
                "seed": 123,
            },
        )
        assert stream_resp.status_code == 200
        assert "event: token" in stream_resp.text and "event: done" in stream_resp.text

        cmp_resp = client.post(
            "/api/compare",
            json={
                "prompt": "I am hungry ",
                "checkpoint_a": ckpt_name,
                "checkpoint_b": ckpt_name,
                "max_tokens": 4,
                "temperature": 0.7,
                "top_k": 20,
                "seed": 123,
            },
        )
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert "a" in cmp_data and "b" in cmp_data and "output" in cmp_data["a"]

        micro_name = "_test_micro_tmp.pth"
        micro_resp = client.post(
            "/api/micro-train",
            data={
                "text": "Pure PyTorch GPT-2 learns from local text notes offline without any cloud APIs.",
                "base_checkpoint": "",
                "checkpoint_name": micro_name,
                "steps": "5",
                "lr": "0.0005",
            },
        )
        assert micro_resp.status_code == 200
        assert "event: step" in micro_resp.text and "event: done" in micro_resp.text
        tmp_ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / micro_name
        if tmp_ckpt.exists():
            tmp_ckpt.unlink()

        bench_resp = client.get("/api/benchmarks")
        assert bench_resp.status_code == 200
        bench_json = bench_resp.json()
        bench = bench_json["architectures"]
        assert "classic" in bench and "modern" in bench
        assert "trained_metrics" in bench_json


def main() -> int:
    """Run all Studio unit & API checks."""
    checks = [
        ("GPTModel telemetry parity", check_classic_telemetry),
        ("ModernGPTModel shapes, RoPE causal mask & tying", check_modern_model),
        ("Empty checkpoints/ CPU bootstrap", check_bootstrap_creation),
        ("FastAPI endpoints & SSE streaming", check_backend_endpoints),
    ]
    failures = 0
    for name, fn in checks:
        try:
            fn()
            print(f"PASS: {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL: {name} -> {exc}")
    if failures:
        return 1
    print(f"\nAll {len(checks)} Studio checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
