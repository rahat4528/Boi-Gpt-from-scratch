"""Phase 2 tests: HF/scratch weight conversion, instruction pipeline, and optional online parity."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tiktoken
import torch
import torch.nn.functional as F

from src.generate import generate, text_to_token_ids, token_ids_to_text
from src.instruct import extract_response, format_prompt, make_collate_fn, split_data
from src.model import GPTModel
from src.pretrained import (
    build_pretrained_model,
    hf_to_scratch_state_dict,
    scratch_to_hf_state_dict,
)


def _tiny_cfg() -> dict:
    return {
        "vocab_size": 256,
        "context_length": 128,
        "emb_dim": 64,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": True,
        "tie_weights": True,
    }


def check_round_trip_conversion() -> None:
    """a) Random scratch weights -> HF Conv1D -> scratch round-trip preserves tensors."""
    torch.manual_seed(123)
    cfg = _tiny_cfg()
    model = GPTModel(cfg)
    orig_sd = {k: v.clone() for k, v in model.state_dict().items()}

    hf_sd = scratch_to_hf_state_dict(orig_sd, cfg)
    emb = cfg["emb_dim"]
    assert hf_sd["h.0.attn.c_attn.weight"].shape == (emb, 3 * emb)
    assert hf_sd["h.0.mlp.c_fc.weight"].shape == (emb, 4 * emb)
    assert hf_sd["h.0.mlp.c_proj.weight"].shape == (4 * emb, emb)

    reconstructed = hf_to_scratch_state_dict(hf_sd, cfg)
    for key, tensor in orig_sd.items():
        assert key in reconstructed, f"Missing reconstructed key {key}"
        assert torch.equal(tensor, reconstructed[key]), f"Mismatch on key {key}"


def check_converted_logits_match() -> None:
    """b) Model loaded from round-tripped state dict produces identical logits."""
    torch.manual_seed(123)
    cfg = _tiny_cfg()
    src_model = GPTModel(cfg).eval()
    hf_sd = scratch_to_hf_state_dict(src_model.state_dict(), cfg)
    rebuilt_sd = hf_to_scratch_state_dict(hf_sd, cfg)

    dst_model = GPTModel(cfg).eval()
    dst_model.load_state_dict(rebuilt_sd)

    x = torch.randint(0, cfg["vocab_size"], (2, 16))
    with torch.no_grad():
        logits_a = src_model(x)
        logits_b = dst_model(x)
    assert torch.allclose(logits_a, logits_b, atol=1e-6), "Converted logits differ"


def check_conversion_error_handling() -> None:
    """c) Missing keys and wrong tensor shapes raise descriptive errors."""
    cfg = _tiny_cfg()
    model = GPTModel(cfg)
    hf_sd = scratch_to_hf_state_dict(model.state_dict(), cfg)

    missing_sd = dict(hf_sd)
    del missing_sd["h.0.attn.c_attn.weight"]
    try:
        hf_to_scratch_state_dict(missing_sd, cfg)
        raise AssertionError("Expected KeyError for missing key")
    except KeyError as exc:
        assert "c_attn.weight" in str(exc)

    bad_shape_sd = dict(hf_sd)
    bad_shape_sd["h.0.mlp.c_fc.weight"] = torch.zeros(10, 10)
    try:
        hf_to_scratch_state_dict(bad_shape_sd, cfg)
        raise AssertionError("Expected ValueError for wrong shape")
    except ValueError as exc:
        assert "Shape mismatch" in str(exc)


def check_prompt_template() -> None:
    """d) Alpaca prompt matches exact format with and without input."""
    no_input = format_prompt({"instruction": "Say hi", "input": "", "output": "Hi!"})
    expected_no_input = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\nSay hi\n\n### Response:\n"
    )
    assert no_input == expected_no_input, f"Prompt mismatch: {no_input!r}"

    with_input = format_prompt(
        {"instruction": "Upper", "input": "abc", "output": "ABC"}
    )
    expected_with_input = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\nUpper\n\n### Input:\nabc\n\n### Response:\n"
    )
    assert with_input == expected_with_input, f"Prompt mismatch: {with_input!r}"


def check_collate_fn() -> None:
    """e) Collate shapes, first-pad retention, instruction masking, truncation, no-mask."""
    pad_id = 50256
    ignore = -100
    # Hand-built example 1: prompt_len=3 ([10, 11, 12]), response=[20, 21]
    # Hand-built example 2: prompt_len=2 ([30, 31]), response=[40]
    batch = [
        {"token_ids": [10, 11, 12, 20, 21], "prompt_len": 3},
        {"token_ids": [30, 31, 40], "prompt_len": 2},
    ]

    collate_masked = make_collate_fn(
        pad_id=pad_id, max_length=16, ignore_index=ignore, mask_instruction=True
    )
    inputs, targets = collate_masked(batch)
    # Longest sequence after appending 1 EOS is 6 -> inputs/targets length is 5.
    assert inputs.shape == (2, 5) and targets.shape == (2, 5)
    assert torch.equal(inputs[0], torch.tensor([10, 11, 12, 20, 21]))
    # Ex 1: targets raw = [11, 12, 20, 21, 50256]; t+1 < 3 masks t=0,1 -> [-100, -100, 20, 21, 50256]
    assert torch.equal(targets[0], torch.tensor([-100, -100, 20, 21, pad_id]))
    # Ex 2: seq+eos = [30, 31, 40, 50256] padded to 6 -> [30, 31, 40, 50256, 50256, 50256]
    # targets raw = [31, 40, 50256, 50256, 50256]; t+1 < 2 masks t=0; first pad at t=2 kept; t>=3 masked
    assert torch.equal(targets[1], torch.tensor([-100, 40, pad_id, -100, -100]))

    # Truncation to max_length=4 -> seq len 4 -> inputs/targets len 3
    collate_trunc = make_collate_fn(
        pad_id=pad_id, max_length=4, ignore_index=ignore, mask_instruction=True
    )
    in_t, tgt_t = collate_trunc(batch)
    assert in_t.shape == (2, 3) and tgt_t.shape == (2, 3)

    # No-mask variant keeps prompt target tokens
    collate_nomask = make_collate_fn(
        pad_id=pad_id, max_length=16, ignore_index=ignore, mask_instruction=False
    )
    _, tgt_nm = collate_nomask(batch)
    assert torch.equal(tgt_nm[0], torch.tensor([11, 12, 20, 21, pad_id]))
    assert torch.equal(tgt_nm[1], torch.tensor([31, 40, pad_id, -100, -100]))


def check_split_data() -> None:
    """f) split_data produces deterministic 85/10/5 split for seed 123."""
    items = [
        {"instruction": f"inst {i}", "input": "", "output": f"out {i}"}
        for i in range(100)
    ]
    tr1, te1, va1 = split_data(items, seed=123)
    tr2, te2, va2 = split_data(items, seed=123)
    assert (len(tr1), len(te1), len(va1)) == (85, 10, 5)
    assert tr1 == tr2 and te1 == te2 and va1 == va2


def check_extract_response() -> None:
    """g) extract_response strips prompt/header and trims at <|endoftext|>."""
    entry = {"instruction": "Give a number.", "input": "", "output": "42"}
    prompt = format_prompt(entry)
    raw = prompt + "42<|endoftext|> trailing ignored text"
    assert extract_response(raw, prompt) == "42"

    # Also handle missing exact prompt prefix via ### Response: fallback
    assert extract_response("stuff\n### Response:\nHello!<|endoftext|>", "") == "Hello!"


def check_online_pretrained(verify_hf: bool = False) -> None:
    """h) Optional online check: download small GPT-2, verify loss < 6.0 and HF parity."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_pretrained_model(size="small", context_length=1024, device=device)
    model.eval()
    tokenizer = tiktoken.get_encoding("gpt2")

    sentence = "Every effort moves you forward toward mastery of machine learning."
    ids = text_to_token_ids(sentence, tokenizer).to(device)
    with torch.no_grad():
        logits = model(ids[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).item()
    assert math.isfinite(loss) and loss < 6.0, f"Unexpected pretrained loss: {loss:.3f}"

    prompt_ids = text_to_token_ids("Every effort moves you", tokenizer).to(device)
    gen_ids = generate(
        model, prompt_ids, max_new_tokens=20, context_size=1024, temperature=0.8, top_k=40
    )
    gen_text = token_ids_to_text(gen_ids, tokenizer)
    assert len(gen_text) > len("Every effort moves you")

    if verify_hf:
        try:
            from transformers import GPT2LMHeadModel
        except ImportError:
            print("INFO: transformers not installed; skipping --verify_hf logits comparison.")
            return
        hf_model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").to(device).eval()
        with torch.no_grad():
            our_logits = model(ids)
            hf_logits = hf_model(ids).logits
        max_diff = (our_logits - hf_logits).abs().max().item()
        assert max_diff < 1e-3, f"HF logit max diff {max_diff} >= 1e-3"
        print(f"INFO: HF GPT2LMHeadModel parity max_abs_diff={max_diff:.2e}")


def main() -> int:
    """Run offline (and optional online) Phase 2 checks."""
    parser = argparse.ArgumentParser(description="Run Phase 2 verification tests.")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--verify_hf", action="store_true")
    args = parser.parse_args()

    checks = [
        ("a) Round-trip scratch <-> HF Conv1D conversion", check_round_trip_conversion),
        ("b) Converted model logits parity", check_converted_logits_match),
        ("c) Missing key & bad shape error handling", check_conversion_error_handling),
        ("d) Alpaca prompt formatting", check_prompt_template),
        ("e) Collate padding, truncation & instruction masking", check_collate_fn),
        ("f) Deterministic 85/10/5 split_data", check_split_data),
        ("g) extract_response trimming", check_extract_response),
    ]
    if args.online:
        checks.append(
            (
                "h) Online pretrained GPT-2 small load & loss",
                lambda: check_online_pretrained(verify_hf=args.verify_hf),
            )
        )

    failures = 0
    for name, fn in checks:
        try:
            fn()
            print(f"PASS: {name}")
        except Exception as exc:
            failures += 1
            print(f"FAIL: {name} -> {exc}")

    if failures > 0:
        print(f"\nPhase 2 tests failed ({failures}/{len(checks)} checks failed).")
        return 1
    print(f"\nAll {len(checks)} Phase 2 checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
