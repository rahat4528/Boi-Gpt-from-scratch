# GPT-2 Small (124M) From Scratch in Pure PyTorch

A complete, modular, from-scratch implementation of a GPT-2 Small (~124M parameter) decoder-only Transformer trained on 20 public-domain English novels from Project Gutenberg. Every Transformer primitive—`LayerNorm`, `GELU` (tanh approximation), causal `MultiHeadAttention`, `FeedForward`, `TransformerBlock`, `GPTModel`, and autoregressive top-k/temperature decoding—is implemented directly using basic `torch.nn` building blocks without Hugging Face `transformers`, `nn.Transformer`, `nn.MultiheadAttention`, `F.scaled_dot_product_attention`, `nn.LayerNorm`, or `nn.GELU`.

Both the modular codebase (`src/`) and the self-contained Kaggle/Colab notebook (`notebook_demo.ipynb`) share identical logic—`tools/build_notebook.py` generates `notebook_demo.ipynb` directly from `data/fetch_books.py` and `src/*.py`.

---

## Architecture

```mermaid
flowchart LR
    A["Input Tokens (B, T)"] --> B["Token + Positional Embeddings (B, T, C)"]
    B --> C["12x Pre-LN Transformer Blocks\n(Causal MHA + GELU FFN)"]
    C --> D["Final LayerNorm (B, T, C)"]
    D --> E["LM Head (B, T, 50257)"]
```

### Model Configuration & Parameter Breakdown

| Component | `124m` (GPT-2 Small) | `fast` (CPU Smoke Test) |
| --- | --- | --- |
| Vocabulary size (`tiktoken` GPT-2) | 50,257 | 50,257 |
| Context length (default / CLI max) | 256 (expandable to 1,024) | 128 |
| Embedding dimension (`emb_dim`) | 768 | 256 |
| Attention heads (`n_heads`) | 12 (`head_dim = 64`) | 4 (`head_dim = 64`) |
| Transformer blocks (`n_layers`) | 12 | 4 |
| FFN hidden dimension (`4 * emb_dim`) | 3,072 | 1,024 |
| Weight tying (`out_head.weight = tok_emb.weight`) | Yes | Yes |
| Total trainable parameters | ~123.8M | ~16.1M |
| Default dropout | 0.15 | 0.10 |

---

## Project Layout

```text
.
├── data/
│   ├── raw_books/          # 20 cleaned .txt files from Project Gutenberg
│   └── fetch_books.py      # Downloads, strips boilerplate, builds data/corpus.txt
├── src/
│   ├── __init__.py
│   ├── config.py           # GPT_CONFIG_124M, GPT_CONFIG_FAST, TRAIN_CONFIG
│   ├── dataset.py          # GPTDatasetV1 sliding windows & reproducible DataLoader
│   ├── layers.py           # LayerNorm, GELU, FeedForward, MultiHeadAttention
│   ├── model.py            # TransformerBlock, GPTModel, count_parameters
│   ├── generate.py         # Top-k / temperature / greedy decoding
│   └── train.py            # AMP fp16 training loop, cosine LR, checkpointing
├── tests/
│   └── sanity_check.py     # 8-part verification suite
├── tools/
│   └── build_notebook.py   # Generates notebook_demo.ipynb from src/ & data/
├── checkpoints/            # Runtime outputs: best_gpt2.pth, last.pth, history.json
├── inference.py            # CLI & interactive text generation
├── notebook_demo.ipynb     # Self-contained Kaggle/Colab notebook
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# CPU-only PyTorch (or replace torch install with CUDA 12.4 wheel index below):
pip install -r requirements.txt
# Optional NVIDIA CUDA wheel install on Windows:
# pip install torch --index-url https://download.pytorch.org/whl/cu124

python tests/sanity_check.py
python data/fetch_books.py
python -m src.train --config fast --epochs 1 --max_steps 20
python -m src.train --epochs 10
python inference.py --checkpoint checkpoints/best_gpt2.pth --prompt "I am hungry " --max_tokens 100 --temperature 0.8 --top_k 40
python inference.py --checkpoint checkpoints/best_gpt2.pth --interactive
```

### 2. Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python tests/sanity_check.py
python data/fetch_books.py
python -m src.train --config fast --epochs 1 --max_steps 20
python -m src.train --epochs 10
python inference.py --checkpoint checkpoints/best_gpt2.pth --prompt "I am hungry " --max_tokens 100 --temperature 0.8 --top_k 40
python inference.py --checkpoint checkpoints/best_gpt2.pth --interactive
```

### 3. Kaggle `GPU T4 x2` / Google Colab

Upload [`notebooks/kaggle_train_boi_gpt.ipynb`](notebooks/kaggle_train_boi_gpt.ipynb) (or `notebook_demo.ipynb`), enable **Internet** and select **GPU T4 x2** in Kaggle Notebook Settings, and run all 5 cells—or run the multi-GPU training command directly:

```bash
python src/train.py --config 124m --epochs 10 --batch_size 16 --lr 4e-4 --multi_gpu --checkpoint_dir /kaggle/working/checkpoints
```

---

## Expected Output at Each Step

1. **`python tests/sanity_check.py`**
   Prints `PASS:` for checks `a)` through `h)` (tensor shapes, custom `LayerNorm`/`GELU` parity, causal mask isolation, initial loss near `ln(50257) ≈ 10.825`, single-batch overfit `< 0.1`, `123.82M` parameter count with weight tying, generation determinism, and CUDA AMP if a GPU is present).
2. **`python data/fetch_books.py`**
   Downloads the 20 Gutenberg novels into `data/raw_books/`, shuffles them with seed `123`, prints a per-book character/token table, and writes `data/corpus.txt` (~3.2M–3.5M GPT-2 tokens).
3. **`python -m src.train --config fast --epochs 1 --max_steps 20`**
   Prints device/AMP settings, train/val token counts, parameter memory estimates, step logs `Ep1 (Step000020): Train loss ..., Val loss ...`, a sample generation from `"I am hungry "`, and saves `checkpoints/best_gpt2.pth`, `checkpoints/last.pth`, `checkpoints/history.json`, and `loss_curve.png`.
4. **`python -m src.train --epochs 10`**
   Trains GPT-2 Small (124M) for 10 epochs (~45–60 minutes on a single T4/P100 GPU with fp16 AMP), updating `checkpoints/best_gpt2.pth` whenever epoch-end validation loss improves.
5. **`python inference.py ...`**
   Loads `checkpoints/best_gpt2.pth` and prints the prompt followed by up to 100 generated tokens.

---

## Tuning Guide (Preventing Overfitting on Small Corpora)

A ~3M-token book corpus is small relative to GPT-2's 124M parameters, so validation loss typically bottoms out around epochs 3–5 before diverging from training loss.

- **Early stopping (`--patience`)**: Stop automatically if validation loss stops improving:
  ```bash
  python -m src.train --epochs 10 --patience 2
  ```
- **Higher dropout (`--drop_rate`)**: Increase regularization from `0.15` to `0.2`:
  ```bash
  python -m src.train --epochs 10 --drop_rate 0.2 --patience 2
  ```
- **Denser sliding-window overlap (`--stride 128`)**: Doubles the number of training windows per epoch (50% overlap):
  ```bash
  python -m src.train --epochs 10 --stride 128
  ```
- **Longer context window (`--context_length 1024`)**: Expand context up to GPT-2's full 1,024 tokens and lower `--batch_size` to fit GPU VRAM:
  ```bash
  python -m src.train --epochs 10 --context_length 1024 --batch_size 2
  ```
- **Out-of-Memory (OOM) fixes**: Reduce `--batch_size` (e.g., `4` or `2`), keep `--context_length 256`, or test with `--config fast` first.

---

## Troubleshooting

- **Missing `data/corpus.txt`**: Run `python data/fetch_books.py` before training. If Kaggle/offline environments block downloads, upload the 20 `.txt` files into `data/raw_books/` and re-run `python data/fetch_books.py`.
- **Windows `DataLoader` multiprocessing error**: `default_num_workers()` automatically uses `0` on Windows. Avoid overriding `--num_workers` above `0` on Windows unless running inside an explicit `if __name__ == "__main__":` entrypoint.
- **PyTorch CPU-only installed on Windows with NVIDIA GPU**: Reinstall PyTorch from the official CUDA wheel index (`pip install torch --index-url https://download.pytorch.org/whl/cu124`).
- **Resuming interrupted training**: Pass `--resume checkpoints/last.pth` to continue from the last saved epoch, optimizer, scaler, and LR schedule state.
- **Rebuilding the notebook after editing `src/`**: Run `python tools/build_notebook.py` to regenerate `notebook_demo.ipynb` and `notebook_finetune.ipynb`.

---

## Phase 2: Pretrained Weights, Instruction Fine-Tuning, Evaluation & Demo

### 1. Load & Sample OpenAI Pretrained GPT-2 Weights
Downloads `model.safetensors` into `pretrained/` and loads it into our pure-PyTorch `GPTModel` (`qkv_bias=True`, 1,024-token context):
```bash
python -m src.pretrained --size small --prompt "Every effort moves you" --max_tokens 50
```

### How It Works (Conv1D Transpose & QKV Split)
OpenAI / Hugging Face GPT-2 checkpoints store linear projections as `Conv1D` weights shaped `(in_features, out_features)` rather than PyTorch `nn.Linear`'s `(out_features, in_features)`. In `src/pretrained.py`, `hf_to_scratch_state_dict` splits each fused `h.{i}.attn.c_attn.weight` tensor of shape `(emb_dim, 3 * emb_dim)` into three `(emb_dim, emb_dim)` chunks along `dim=1` for `W_query`, `W_key`, and `W_value` (splitting `c_attn.bias` along `dim=0`), transposes every `Conv1D` weight matrix (`.t().contiguous()`), maps `ln_1`/`ln_2`/`ln_f` to our custom `LayerNorm` `scale`/`shift` parameters, and preserves weight tying between `tok_emb.weight` and `out_head.weight`.

### 2. Instruction Fine-Tuning (Alpaca Format)
Fine-tune pretrained GPT-2 on the Raschka or `alpaca-cleaned` instruction dataset with prompt-masked cross-entropy (`ignore_index=-100`):
```bash
# Small (124M) for 2 epochs
python -m src.finetune --size small --epochs 2

# Medium (355M) memory-friendly setup on a 16 GB T4 GPU
python -m src.finetune --size medium --batch_size 4 --grad_accum 2 --epochs 2
```
- **Offline / custom JSON**: Pass `--data_path path/to/instructions.json`.
- **Self-contained notebook**: Open `notebook_finetune.ipynb` (turn **Internet ON** in Kaggle settings).

### 3. Evaluation
Compare available models (from-scratch, pretrained, instruction-tuned) on the 10% Gutenberg validation split and held-out instruction prompts:
```bash
python -m src.evaluate --skip_missing
```

### 4. Gradio Demo
Install the demo-only dependencies and launch the interactive web UI (`From scratch`, `Pretrained GPT-2`, and `Instruction-tuned`):
```bash
pip install -r requirements-demo.txt
python app.py
```

### Phase 2 Troubleshooting
- **Offline weight/dataset download**: Place `model.safetensors` manually at `pretrained/gpt2-small.safetensors` (or `gpt2-medium.safetensors`), or pass `--data_path` for local instruction JSON files. On Kaggle, ensure **Internet** is turned ON.
- **CUDA Out-of-Memory (OOM)**: Lower `--batch_size` and increase `--grad_accum` (for example `--batch_size 4 --grad_accum 2` or `--batch_size 2 --grad_accum 4`), or reduce `--max_length 256`.
- **Slow Windows `DataLoader`**: Keep `num_workers=0` on Windows (handled automatically by `default_num_workers()`).

---

## Training Results (Kaggle `GPU T4 x2` Run)

| Metric | Value |
| --- | --- |
| Hardware | `[TBD after Kaggle run]` |
| Total Tokens | `[TBD after Kaggle run]` |
| Training Time | `[TBD after Kaggle run]` |
| Best Epoch | `[TBD after Kaggle run]` |
| Train Loss | `[TBD after Kaggle run]` |
| Val Loss | `[TBD after Kaggle run]` |

- **Epoch 1 sample (`"I am hungry "`)**: `[TBD after Kaggle run]`
- **Best Epoch sample (`"I am hungry "`)**: `[TBD after Kaggle run]`

![Training Loss Curve](assets/loss_curve.png)

## Evaluation Results

Full measured validation losses, perplexities, and side-by-side generations from local/Phase 2 runs are saved in [`reports/RESULTS.md`](reports/RESULTS.md) and [`reports/results.json`](reports/results.json).

![Phase 1 Training and Validation Loss](reports/phase1_loss_curve.png)

![Phase 2 Instruction Fine-Tuning Loss](reports/finetune_loss.png)

---

## Credits

- **Conceptual Architecture & Workflow**: Inspired by Sebastian Raschka's *Build a Large Language Model (From Scratch)*.
- **Corpus**: Public-domain English literature from [Project Gutenberg](https://www.gutenberg.org/).

