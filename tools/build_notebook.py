"""Generate self-contained Phase 1 and Phase 2 notebooks from repository sources."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import nbformat as nbf


def get_project_root() -> Path:
    """Resolve the repository root directory."""
    return Path(__file__).resolve().parents[1]


def strip_module_glue(source: str) -> str:
    """Remove cross-module src imports, sys.path bootstraps, and __main__ blocks."""
    cleaned = re.sub(
        r"^from\s+src\.[a-zA-Z0-9_]+\s+import\s+(?:\([^)]*\)|[^\n]*)\n?",
        "",
        source,
        flags=re.MULTILINE,
    )
    cleaned = re.sub(
        r"(?:#[^\n]*\n)?if\s+__name__\s*==\s*[\"']__main__[\"']\s+and\s+__package__\s+is\s+None:\s*\n\s+sys\.path\.insert[^\n]*\n?",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"\nif\s+__name__\s*==\s*[\"']__main__[\"']:\s*\n[\s\S]*\Z",
        "\n",
        cleaned,
    )
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip() + "\n"
    ast.parse(cleaned)
    return cleaned


def _notebook_metadata() -> dict:
    return {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10.0"},
    }


def _seed_and_gpu_cell() -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(
        "import random\n"
        "import torch\n\n"
        "SEED = 123\n"
        "random.seed(SEED)\n"
        "torch.manual_seed(SEED)\n"
        "if torch.cuda.is_available():\n"
        "    torch.cuda.manual_seed_all(SEED)\n\n"
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
        "print(f'PyTorch {torch.__version__} | Device: {device}')\n"
        "if torch.cuda.is_available():\n"
        "    print(f'GPU: {torch.cuda.get_device_name(0)}')"
    )


def build_notebook() -> Path:
    """Assemble notebook_demo.ipynb (Phase 1) in dependency order from repository sources."""
    root = get_project_root()
    out_path = root / "notebook_demo.ipynb"

    nb = nbf.v4.new_notebook()
    cells: list[nbf.NotebookNode] = [
        nbf.v4.new_markdown_cell(
            "# GPT-2 Small (124M) From Scratch in Pure PyTorch\n\n"
            "Self-contained notebook generated directly from `src/` and `data/fetch_books.py` via `tools/build_notebook.py`.\n\n"
            "- **Architecture**: 12 Transformer blocks, 12 heads, 768 embedding dim, 3072 FFN hidden size, weight tying (~123.8M parameters).\n"
            "- **Pure PyTorch**: Custom `LayerNorm`, `GELU`, `FeedForward`, and causal `MultiHeadAttention`.\n"
            "- **Dataset**: 20 public-domain Project Gutenberg English novels joined by `<|endoftext|>`.\n"
            "- **Environments**: Works identically on Kaggle (`/kaggle/working`), Google Colab, and local Jupyter without hardcoded paths."
        ),
        nbf.v4.new_code_cell(
            "# Install tiktoken (PyTorch, requests, tqdm, matplotlib are pre-installed on Kaggle/Colab)\n"
            "!pip install -q tiktoken"
        ),
        _seed_and_gpu_cell(),
    ]

    module_specs = [
        ("src/config.py", "Configuration (`src/config.py`)"),
        ("src/dataset.py", "Dataset & DataLoader (`src/dataset.py`)"),
        ("src/layers.py", "From-Scratch Transformer Layers (`src/layers.py`)"),
        ("src/model.py", "GPT-2 Model & Parameter Counter (`src/model.py`)"),
        ("src/generate.py", "Autoregressive Generation (`src/generate.py`)"),
        ("src/train.py", "Training Pipeline (`src/train.py`)"),
    ]
    for rel_path, header in module_specs:
        cleaned = strip_module_glue((root / rel_path).read_text(encoding="utf-8"))
        cells.append(
            nbf.v4.new_code_cell(f"# === {header} ===\n\n{cleaned.rstrip()}")
        )

    fetch_src = strip_module_glue(
        (root / "data" / "fetch_books.py").read_text(encoding="utf-8")
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            "## Fetch Project Gutenberg Books\n\n"
            "> **Kaggle Note:** Turn **Internet ON** in Kaggle Notebook Settings to download the 20 books. "
            "If running offline, upload the `.txt` files into `data/raw_books/` and this cell will still assemble `data/corpus.txt`."
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            f"# === Data Fetcher (data/fetch_books.py) ===\n\n{fetch_src.rstrip()}\n\n"
            "corpus_path = fetch_books()"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "# Train GPT-2 Small (124M) using TRAIN_CONFIG defaults\n"
            "train_results = train_model(\n"
            "    config_name='124m',\n"
            "    epochs=TRAIN_CONFIG['num_epochs'],\n"
            "    batch_size=TRAIN_CONFIG['batch_size'],\n"
            "    stride=TRAIN_CONFIG['stride'],\n"
            "    lr=TRAIN_CONFIG['peak_lr'],\n"
            "    min_lr=TRAIN_CONFIG['min_lr'],\n"
            "    weight_decay=TRAIN_CONFIG['weight_decay'],\n"
            "    eval_freq=TRAIN_CONFIG['eval_freq'],\n"
            "    eval_iter=TRAIN_CONFIG['eval_iter'],\n"
            "    patience=TRAIN_CONFIG['patience'],\n"
            ")"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "from IPython.display import Image, display\n\n"
            "curve_file = Path('loss_curve.png')\n"
            "if curve_file.exists():\n"
            "    display(Image(filename=str(curve_file)))\n"
            "else:\n"
            "    print('loss_curve.png not found. Run the training cell first.')"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            "ckpt_path = Path('checkpoints') / 'best_gpt2.pth'\n"
            "try:\n"
            "    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)\n"
            "except Exception:\n"
            "    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)\n\n"
            "infer_model = GPTModel(ckpt['config']).to(device)\n"
            "infer_model.load_state_dict(ckpt['model_state_dict'])\n"
            "infer_model.eval()\n\n"
            "tokenizer = tiktoken.get_encoding('gpt2')\n"
            "prompt = 'I am hungry '\n"
            "encoded = text_to_token_ids(prompt, tokenizer).to(device)\n"
            "out_ids = generate(\n"
            "    model=infer_model,\n"
            "    idx=encoded,\n"
            "    max_new_tokens=100,\n"
            "    context_size=ckpt['config']['context_length'],\n"
            "    temperature=0.8,\n"
            "    top_k=40,\n"
            ")\n"
            "print(token_ids_to_text(out_ids, tokenizer))"
        )
    )

    nb["cells"] = cells
    nb["metadata"] = _notebook_metadata()
    nbf.validate(nb)

    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Generated and validated {out_path} ({len(cells)} cells).")
    return out_path


def build_finetune_notebook() -> Path:
    """Assemble notebook_finetune.ipynb (Phase 2) from repository sources."""
    root = get_project_root()
    out_path = root / "notebook_finetune.ipynb"

    nb = nbf.v4.new_notebook()
    cells: list[nbf.NotebookNode] = [
        nbf.v4.new_markdown_cell(
            "# BoiGPT Phase 2: Pretrained GPT-2 Loading, Alpaca Instruction Fine-Tuning & Evaluation\n\n"
            "Self-contained notebook generated directly from `src/` via `tools/build_notebook.py`.\n\n"
            "> **Kaggle Note:** Turn **Internet ON** in Kaggle Notebook Settings to download OpenAI GPT-2 `model.safetensors` "
            "and the instruction dataset."
        ),
        nbf.v4.new_code_cell(
            "!pip install -q tiktoken safetensors"
        ),
        _seed_and_gpu_cell(),
    ]

    module_specs = [
        ("src/config.py", "Configuration (`src/config.py`)"),
        ("src/dataset.py", "Dataset & DataLoader (`src/dataset.py`)"),
        ("src/layers.py", "From-Scratch Transformer Layers (`src/layers.py`)"),
        ("src/model.py", "GPT-2 Model & Parameter Counter (`src/model.py`)"),
        ("src/generate.py", "Autoregressive Generation (`src/generate.py`)"),
        ("src/train.py", "Training Helpers (`src/train.py`)"),
        ("src/pretrained.py", "Pretrained GPT-2 Weight Loader (`src/pretrained.py`)"),
        ("src/instruct.py", "Instruction Dataset & Collate (`src/instruct.py`)"),
        ("src/finetune.py", "Instruction Fine-Tuning Pipeline (`src/finetune.py`)"),
        ("src/evaluate.py", "Model Evaluation & Report Generator (`src/evaluate.py`)"),
    ]
    for rel_path, header in module_specs:
        cleaned = strip_module_glue((root / rel_path).read_text(encoding="utf-8"))
        cells.append(
            nbf.v4.new_code_cell(f"# === {header} ===\n\n{cleaned.rstrip()}")
        )

    # Download and load pretrained weights
    cells.append(
        nbf.v4.new_code_cell(
            "# Download and load OpenAI GPT-2 small (124M) weights into GPTModel\n"
            "pretrained_model = build_pretrained_model(\n"
            "    size='small', context_length=1024, device=device\n"
            ")\n"
            "pretrained_model.eval()"
        )
    )

    # Generation sanity check
    cells.append(
        nbf.v4.new_code_cell(
            "# Generation sanity check with pretrained GPT-2 weights\n"
            "tokenizer = tiktoken.get_encoding('gpt2')\n"
            "prompt = 'Every effort moves you'\n"
            "encoded = text_to_token_ids(prompt, tokenizer).to(device)\n"
            "out_ids = generate(\n"
            "    model=pretrained_model,\n"
            "    idx=encoded,\n"
            "    max_new_tokens=50,\n"
            "    context_size=1024,\n"
            "    temperature=0.8,\n"
            "    top_k=40,\n"
            ")\n"
            "print(token_ids_to_text(out_ids, tokenizer))"
        )
    )

    # Fine-tune
    cells.append(
        nbf.v4.new_code_cell(
            "# Fine-tune GPT-2 small on the Alpaca-style instruction dataset\n"
            "finetune_results = finetune_model(\n"
            "    size='small',\n"
            "    init_mode='pretrained',\n"
            "    dataset='raschka',\n"
            "    epochs=FINETUNE_CONFIG['epochs'],\n"
            "    batch_size=FINETUNE_CONFIG['batch_size'],\n"
            "    grad_accum=FINETUNE_CONFIG['grad_accum'],\n"
            "    lr=FINETUNE_CONFIG['lr'],\n"
            "    min_lr=FINETUNE_CONFIG['min_lr'],\n"
            "    weight_decay=FINETUNE_CONFIG['weight_decay'],\n"
            "    max_length=FINETUNE_CONFIG['max_length'],\n"
            "    out_path='checkpoints/instruct_gpt2.pth',\n"
            ")"
        )
    )

    # Evaluate
    cells.append(
        nbf.v4.new_code_cell(
            "# Evaluate available models and write reports/RESULTS.md and reports/results.json\n"
            "eval_results = evaluate_models(\n"
            "    scratch_ckpt='checkpoints/best_gpt2.pth',\n"
            "    pretrained_size='small',\n"
            "    instruct_ckpt='checkpoints/instruct_gpt2.pth',\n"
            "    skip_missing=True,\n"
            ")"
        )
    )

    # Final sample cell
    cells.append(
        nbf.v4.new_code_cell(
            "# Load the instruction-tuned checkpoint and test an Alpaca prompt\n"
            "ckpt_path = Path('checkpoints') / 'instruct_gpt2.pth'\n"
            "try:\n"
            "    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)\n"
            "except Exception:\n"
            "    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)\n\n"
            "instruct_model = GPTModel(ckpt['config']).to(device)\n"
            "instruct_model.load_state_dict(ckpt['model_state_dict'])\n"
            "instruct_model.eval()\n\n"
            "sample_entry = {\n"
            "    'instruction': 'Explain what photosynthesis is in two sentences.',\n"
            "    'input': '',\n"
            "}\n"
            "prompt_text = format_prompt(sample_entry)\n"
            "encoded = text_to_token_ids(prompt_text, tokenizer).to(device)\n"
            "out_ids = generate(\n"
            "    model=instruct_model,\n"
            "    idx=encoded,\n"
            "    max_new_tokens=120,\n"
            "    context_size=ckpt['config']['context_length'],\n"
            "    temperature=0.0,\n"
            "    top_k=None,\n"
            "    eos_id=50256,\n"
            ")\n"
            "print(extract_response(token_ids_to_text(out_ids, tokenizer), prompt_text))"
        )
    )

    nb["cells"] = cells
    nb["metadata"] = _notebook_metadata()
    nbf.validate(nb)

    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Generated and validated {out_path} ({len(cells)} cells).")
    return out_path


def build_kaggle_notebook() -> Path:
    """Create and validate notebooks/kaggle_train_boi_gpt.ipynb for Kaggle GPU T4 x2."""
    root = get_project_root()
    out_path = root / "notebooks" / "kaggle_train_boi_gpt.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    cells: list[nbf.NotebookNode] = [
        # Cell 1: GPU check, clone/pull repo, checkout target branch, install tiktoken
        nbf.v4.new_code_cell(
            "!nvidia-smi\n"
            "import torch\n"
            'print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())\n\n'
            'BRANCH = "feat/hackathon-studio"  # Switch to "main" after merging\n'
            "%cd /kaggle/working\n"
            "!if [ -d Boi-Gpt-from-scratch ]; then cd Boi-Gpt-from-scratch && git fetch origin; "
            "else git clone https://github.com/rahat4528/Boi-Gpt-from-scratch.git; fi\n"
            "%cd /kaggle/working/Boi-Gpt-from-scratch\n"
            "!git checkout {BRANCH} && git pull origin {BRANCH}\n"
            "!pip install -q tiktoken"
        ),
        # Cell 2: Fetch 20 Project Gutenberg books
        nbf.v4.new_code_cell("!python data/fetch_books.py"),
        # Cell 3: Run sanity & studio unit tests
        nbf.v4.new_code_cell(
            "!python tests/sanity_check.py\n"
            "!python tests/test_studio.py"
        ),
        # Cell 4: Full Classic GPT-2 124M training with FP16 AMP and --multi_gpu
        nbf.v4.new_code_cell(
            "!python src/train.py --config 124m --arch classic --epochs 10 --batch_size 16 --lr 4e-4 "
            "--multi_gpu --checkpoint_dir /kaggle/working/checkpoints"
        ),
        # Cell 5: Optional Modern Transformer (RMSNorm + RoPE + SwiGLU) GPU training
        nbf.v4.new_code_cell(
            "# Optional: Train ModernGPTModel (RMSNorm + RoPE + SwiGLU) and export modern_metrics.json\n"
            "!python src/train.py --config 124m --arch modern --epochs 10 --batch_size 16 --lr 4e-4 "
            "--multi_gpu --checkpoint_dir /kaggle/working/checkpoints"
        ),
        # Cell 6: Plot loss curve, inspect *_metrics.json, and sample 5 prompts across temperatures
        nbf.v4.new_code_cell(
            "import json\n"
            "from pathlib import Path\n"
            "import torch\n"
            "import tiktoken\n"
            "from IPython.display import Image, display\n"
            "from src.model import GPTModel\n"
            "from src.generate import generate_and_print_sample\n\n"
            'ckpt_dir = Path("/kaggle/working/checkpoints")\n'
            'curve_path = ckpt_dir / "loss_curve.png"\n'
            "if curve_path.exists():\n"
            "    display(Image(filename=str(curve_path)))\n\n"
            'for mf in sorted(ckpt_dir.glob("*_metrics.json")):\n'
            "    summary = json.loads(mf.read_text())\n"
            '    print(f"{mf.name}: arch={summary.get(\'arch\')}, best_epoch={summary.get(\'best_epoch\')}, best_val_loss={summary.get(\'best_val_loss\')}")\n\n'
            'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")\n'
            'ckpt = torch.load(ckpt_dir / "best_gpt2.pth", map_location=device, weights_only=False)\n'
            'model = GPTModel(ckpt["config"]).to(device)\n'
            'model.load_state_dict(ckpt["model_state_dict"])\n'
            'tokenizer = tiktoken.get_encoding("gpt2")\n\n'
            "prompts = [\n"
            '    "I am hungry ",\n'
            '    "O, were that all!",\n'
            '    "It is a truth universally acknowledged",\n'
            '    "The dark fog crept across the",\n'
            '    "Once upon a time in London",\n'
            "]\n"
            "for temp in (0.0, 0.7, 1.0):\n"
            '    print(f"\\n=== Temperature: {temp} ===")\n'
            "    for p in prompts:\n"
            "        generate_and_print_sample(\n"
            "            model=model,\n"
            "            tokenizer=tokenizer,\n"
            "            device=device,\n"
            "            start_context=p,\n"
            "            max_new_tokens=50,\n"
            "            temperature=temp,\n"
            "            top_k=40,\n"
            "        )"
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = _notebook_metadata()
    nbf.validate(nb)

    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Generated and validated {out_path} ({len(cells)} cells).")
    return out_path


if __name__ == "__main__":
    build_notebook()
    build_finetune_notebook()
    build_kaggle_notebook()
