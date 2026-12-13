<p align="center">
  <img src="assets/hero.gif" alt="local-llm: a tiny language model built from scratch, predicting the next token" width="100%">
</p>

<p align="center">
  <img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M5%20·%2016GB-0d1117?style=for-the-badge&logo=apple&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-MPS-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white">
  <img alt="Dataset" src="https://img.shields.io/badge/data-TinyStories-a78bfa?style=for-the-badge">
  <img alt="Status" src="https://img.shields.io/badge/status-complete-fbbf24?style=for-the-badge">
</p>

A small GPT, built from scratch on a MacBook Air (M5, 16 GB). The goal isn't one big model: it's to **change one thing at a time, measure what it does, and write down what I learn.**

## Run it

```bash
uv run data/shakespeare/prepare.py   # download Tiny Shakespeare, turn it into numbers
uv run train.py                      # train a tiny GPT (about 1 minute)
uv run sample.py experiments/smoke "ROMEO:"   # generate text
```

Change one setting from the command line, or use a config file:

```bash
uv run train.py --seed=2 --out_dir=experiments/seed2
uv run train.py config/tinystories.py
```

### Getting the data

Checkpoints 1 onward use **TinyStories** (Eldan & Li, 2023), the GPT-4-written version from Hugging Face
([`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories)): about 2.2 GB of training text and
22 MB of validation text. Download the two files into `data/tinystories/` under the names the scripts expect:

```bash
curl -L -o data/tinystories/train.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt   # 2,227,753,162 bytes
curl -L -o data/tinystories/valid.txt \
  https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt   # 22,502,601 bytes
```

The data and everything made from it stay out of git (`.gitignore`); plan for about 12 GB of disk in total. Tiny
Shakespeare (checkpoint 0) downloads itself in `data/shakespeare/prepare.py`.

TinyStories with our BPE tokenizer (checkpoint 2):

```bash
uv run data/tinystories/prepare.py             # clean TinyStories (characters)
uv run data/tinystories/prepare_bpe.py 4096    # tokenize it with our BPE, vocabulary 4096
uv run train.py config/tinystories.py
```

The final model (checkpoints 5-10, MLX):

```bash
uv run data/tinystories/prepare_bpe.py 4096 1000           # 1B characters → 253M tokens
uv run train_mlx.py config/tinystories.py --dataset=ts-bpe4096-1000M \
    --n_layer=12 --n_embd=448 --n_head=7 --out_dir=experiments/cp7-size-31M     # the 31M model
uv run generate.py experiments/cp7-size-31M "Once upon a time" --min_p=0.1 --temperature=1.0
uv run serve.py                                            # Tiny Storyteller at http://127.0.0.1:8000
```

### Tiny Storyteller

`uv run serve.py` opens a local page where the model writes a story word by word as it generates. Pick a storyteller
size (1.3M, 3.4M or 31M parameters), set the creativity and length, and turn on **Show how sure it was** to shade each
word by the probability the model gave it (amber: unsure, coral: a long shot).

<p align="center">
  <img src="docs/media/storyteller.png" alt="Tiny Storyteller: the 31M model writing a story about Mia and a shiny key, with unsure words shaded amber and long shots coral" width="80%">
</p>

## The code

| File | What it does |
|---|---|
| [`data/<name>/prepare.py`](data) | Downloads a dataset and turns each character into a number |
| [`bpe.py`](bpe.py) | Our BPE tokenizer, written from scratch (and a race against tiktoken and Hugging Face) |
| [`model.py`](model.py) | The GPT: embeddings, attention, MLP, transformer blocks |
| [`train.py`](train.py) | Settings at the top, then the training loop |
| [`train_mlx.py`](train_mlx.py) | The main training script since checkpoint 5: the same model in Apple's MLX |
| [`model_mlx.py`](model_mlx.py) | The MLX model (v2: RoPE, RMSNorm, SwiGLU, QK-norm, tied embeddings) with a KV cache |
| [`generate.py`](generate.py) | Writes text with any saved run: sampling options, quantization, batches, memory caps |
| [`serve.py`](serve.py) | Tiny Storyteller: a local web page where the model writes word by word (127.0.0.1 only) |
| [`inference_lab.py`](inference_lab.py), [`eval_lab.py`](eval_lab.py) | The checkpoint 8 and 9 experiments |
| [`paper/`](paper) | The write-up as a paper (`main.pdf`), with `figures.py` |
| [`sample.py`](sample.py) | Generates text from a PyTorch model (checkpoints 0-4) |
| [`plot.py`](plot.py) | Draws train and val loss (or bits per byte) for one or more runs |
| [`config/`](config) | Small files that change a few settings for one experiment |
| [`JOURNAL.md`](JOURNAL.md) | What I tried, what happened, what I learned |
| [`docs/documentary.md`](docs/documentary.md) | The story so far, with charts and samples, for a documentary video |

Each run saves `settings.json`, `log.csv`, `final.json` and `samples.txt` in `experiments/<name>/`.

## The plan

<p align="center">
  <img src="assets/pipeline.png" alt="Pipeline: Data, Tokenizer, Pipeline, Model, Training, Inference, Eval, all feeding the journal" width="100%">
</p>

| # | Checkpoint | Status |
|---|---|---|
| 0 | Setup: train a tiny model end to end, measure noise and heat | ✅ done |
| 1 | Data: TinyStories, cleaning, how much data is enough | ✅ done |
| 2 | Tokenization: our own BPE, vocabulary size (1.26 → 0.80 bits per byte) | ✅ done |
| 3 | Data pipeline: loading is 1.5% of a step; short context wins | ✅ done |
| 4 | Baseline model, PyTorch vs MLX (same results, MLX 1.7× faster) | ✅ done |
| 5 | Training: learning rate, schedules, optimizers (Muon; 0.800 → 0.721) | ✅ done |
| 6 | Architecture: GPT-2 → Llama style (0.721 → 0.701, 28% fewer parameters) | ✅ done |
| 7 | Scaling 1.3M → 31M (0.699 → 0.581); best size for a fixed budget ≈ 8 tokens per parameter | ✅ done |
| 8 | Generation: KV cache, sampling (min-p wins), int4 (+0.003 at 31M), speculative decoding, ALiBi past its length | ✅ done |
| 9 | Evaluation: blinded judge (1.3M 4.2 → 31M 5.5 / 10), probes, no copying of the training text | ✅ done |
| 10 | Ship it: a local story server (`serve.py`), the paper (`paper/main.pdf`) and a blog post (`docs/blog.md`) | ✅ done |

Instruction tuning (the plan's optional checkpoint 10) was skipped; "ship and write up" became checkpoint 10.

Each checkpoint is described in [`docs/plan.md`](docs/plan.md).

**Rules:** change one thing per experiment, compare at the same number of steps, use the same evaluation every time, and only trust differences bigger than the noise floor.

After this project: [`docs/future_projects.md`](docs/future_projects.md).

<sub>The images are made with [Manim](https://www.manim.community/) from [`assets/src/scenes.py`](assets/src/scenes.py).</sub>
