"""Gradio interactive demo for From-Scratch, Pretrained, and Instruction-Tuned GPT-2."""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import tiktoken
import torch

from src.config import get_config
from src.generate import generate, text_to_token_ids, token_ids_to_text
from src.instruct import extract_response, format_prompt
from src.model import GPTModel
from src.pretrained import build_pretrained_model

MODEL_CHOICES = [
    "From scratch (Gutenberg)",
    "Pretrained GPT-2 (OpenAI weights)",
    "Instruction-tuned",
]

_ROOT = Path(__file__).resolve().parent
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_TOKENIZER = tiktoken.get_encoding("gpt2")
_MODEL_CACHE: dict[str, GPTModel] = {}


def _load_checkpoint(ckpt_path: Path) -> GPTModel:
    """Load a GPTModel from a local checkpoint path."""
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_path}'. Train or fine-tune that model first."
        )
    try:
        ckpt = torch.load(ckpt_path, map_location=_DEVICE, weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location=_DEVICE, weights_only=False)
    cfg = ckpt.get("config") or get_config("124m")
    model = GPTModel(cfg).to(_DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def get_model(mode: str) -> tuple[GPTModel | None, str | None]:
    """Lazy-load and cache the requested model mode, returning an error message if missing."""
    if mode in _MODEL_CACHE:
        return _MODEL_CACHE[mode], None

    try:
        if mode == "From scratch (Gutenberg)":
            model = _load_checkpoint(_ROOT / "checkpoints" / "best_gpt2.pth")
        elif mode == "Pretrained GPT-2 (OpenAI weights)":
            model = build_pretrained_model(size="small", context_length=1024, device=_DEVICE)
            model.eval()
        elif mode == "Instruction-tuned":
            model = _load_checkpoint(_ROOT / "checkpoints" / "instruct_gpt2.pth")
        else:
            return None, f"Unknown model selection: {mode}"
    except Exception as exc:
        return None, f"Unable to load '{mode}': {exc}"

    _MODEL_CACHE[mode] = model
    return model, None


def run_demo_generation(
    mode: str,
    free_prompt: str,
    instruction_text: str,
    input_text: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> str:
    """Generate text or instruction response for the selected model mode."""
    model, err = get_model(mode)
    if err is not None or model is None:
        return err or "Model failed to load."

    if mode == "Instruction-tuned":
        if not instruction_text.strip():
            return "Please enter an instruction."
        prompt_text = format_prompt(
            {"instruction": instruction_text.strip(), "input": input_text.strip()}
        )
    else:
        if not free_prompt:
            return "Please enter a prompt."
        prompt_text = free_prompt

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(prompt_text, _TOKENIZER).to(_DEVICE)
    if encoded.shape[1] > context_size:
        encoded = encoded[:, -context_size:]

    effective_top_k = int(top_k) if (int(top_k) > 0 and float(temperature) > 0.0) else None
    out_ids = generate(
        model=model,
        idx=encoded,
        max_new_tokens=int(max_new_tokens),
        context_size=context_size,
        temperature=float(temperature),
        top_k=effective_top_k,
        eos_id=50256,
    )
    decoded = token_ids_to_text(out_ids, _TOKENIZER)
    if mode == "Instruction-tuned":
        return extract_response(decoded, prompt_text)
    return decoded


def toggle_prompt_inputs(mode: str):
    """Show instruction+input boxes for instruction mode and free prompt otherwise."""
    is_instruct = mode == "Instruction-tuned"
    return (
        gr.update(visible=not is_instruct),
        gr.update(visible=is_instruct),
        gr.update(visible=is_instruct),
    )


def build_demo() -> gr.Blocks:
    """Build the Gradio Blocks UI."""
    with gr.Blocks(title="BoiGPT — GPT-2 From Scratch") as demo:
        gr.Markdown(
            f"# BoiGPT — Pure PyTorch GPT-2 Demo\nRunning on device: `{_DEVICE}`"
        )
        mode = gr.Dropdown(
            choices=MODEL_CHOICES,
            value=MODEL_CHOICES[0],
            label="Model",
        )

        free_prompt = gr.Textbox(
            label="Prompt",
            placeholder="Every effort moves you",
            lines=4,
            visible=True,
        )
        instruction_box = gr.Textbox(
            label="Instruction",
            placeholder="Explain what photosynthesis is in two sentences.",
            lines=3,
            visible=False,
        )
        input_box = gr.Textbox(
            label="Input (optional)",
            placeholder="Optional context or text to transform...",
            lines=2,
            visible=False,
        )

        with gr.Row():
            max_tokens = gr.Slider(16, 512, value=100, step=8, label="Max New Tokens")
            temperature = gr.Slider(
                0.0, 1.5, value=0.8, step=0.05, label="Temperature (0 = greedy)"
            )
            top_k = gr.Slider(0, 100, value=40, step=1, label="Top-k (0 = disabled)")
            seed = gr.Number(value=123, precision=0, label="Seed")

        run_btn = gr.Button("Generate", variant="primary")
        output_box = gr.Textbox(label="Output", lines=10)

        mode.change(
            fn=toggle_prompt_inputs,
            inputs=[mode],
            outputs=[free_prompt, instruction_box, input_box],
        )
        run_btn.click(
            fn=run_demo_generation,
            inputs=[
                mode,
                free_prompt,
                instruction_box,
                input_box,
                max_tokens,
                temperature,
                top_k,
                seed,
            ],
            outputs=[output_box],
        )
    return demo


def parse_args() -> argparse.Namespace:
    """Parse Gradio launch arguments."""
    parser = argparse.ArgumentParser(description="Launch the BoiGPT Gradio demo.")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    demo = build_demo()
    demo.launch(server_port=args.port, share=args.share)
