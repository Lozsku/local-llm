<p align="center">
  <img src="assets/hero.gif" alt="local-llm: a tiny language model built from scratch, predicting the next token" width="100%">
</p>

<p align="center">
  <img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M5%20·%2016GB-0d1117?style=for-the-badge&logo=apple&logoColor=white">
  <img alt="MLX" src="https://img.shields.io/badge/MLX-Apple-2dd4bf?style=for-the-badge">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-MPS-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white">
  <img alt="Dataset" src="https://img.shields.io/badge/data-TinyStories-a78bfa?style=for-the-badge">
  <img alt="Status" src="https://img.shields.io/badge/status-checkpoint%200-fbbf24?style=for-the-badge">
</p>

<p align="center">
  <b>Building a small language model from scratch on a MacBook Air (M5, 16 GB)</b><br>
  data → tokenizer → model → training → inference → evaluation
</p>

<p align="center">
  <a href="#-rules-for-every-experiment">Rules</a> ·
  <a href="#-journaling-system">Journal</a> ·
  <a href="#-checkpoint-0-setup-and-baseline-instrumentation">Checkpoints</a> ·
  <a href="#-checkpoint-6-architecture-ablations-the-main-part">Ablations</a> ·
  <a href="#-suggested-pace">Timeline</a>
</p>

> [!NOTE]
> The goal is not one big model. The goal is to **explore different tools and architecture choices, change one thing at a time, measure the effect, and journal every finding.**

<p align="center">
  <img src="assets/pipeline.png" alt="Pipeline: Data, Tokenizer, Pipeline, Model, Training, Inference, Eval, all feeding JOURNAL.md" width="100%">
</p>

---

## 🧪 Rules for every experiment

<img src="assets/experiment-loop.gif" alt="Experiment loop: hypothesis, change one thing, train with a fixed budget, measure, journal" width="320" align="right">

1. **One change per experiment.** If you change two things at once, you can't tell which one helped.
2. **Fixed budget.** Compare runs at the same number of training tokens (or the same wall-clock time), not "until it looks good."
3. **Fixed eval.** Use the same validation set, the same prompts and the same seed every time.
4. **Measure the noise first.** Run the baseline 2–3 times with different seeds. A difference smaller than that spread isn't a real finding.
5. **Test ideas small, confirm them big.** Run ablations on a model of about 5–10M parameters (10–20 minutes per run). Re-run only the winners at 30M+. This also fits the Air, which has no fan and heats up on long runs.

<br clear="right">

> [!WARNING]
> The MacBook Air has no fan, so long runs slow down as it heats up (thermal throttling). Keep runs short, save checkpoints often, and use `caffeinate -i`.

## 📓 Journaling system

```
local-llm/
├── JOURNAL.md                  ← running log: date, question, result, takeaway (1 line each)
├── FINDINGS.md                 ← distilled lessons ("RoPE beat learned pos-emb by 0.04 bpb at 10M")
├── experiments/
│   └── 2026-12-03_rope-vs-learned/
│       ├── config.yaml         ← exact settings
│       ├── metrics.json        ← final val loss, bpb, tok/s, peak mem, time
│       ├── samples.txt         ← outputs on the fixed prompt set
│       └── notes.md            ← hypothesis → result → why → next question
├── src/                        ← model, data, train, sample, eval code
└── configs/baseline.yaml
```

Each `notes.md` follows this template:

```
Hypothesis:   What I expect and why
Change:       The ONE thing that differs from baseline (git commit hash)
Result:       val bpb / tok/s / memory / sample quality vs baseline
Explanation:  Why I think this happened
Next:         What question this raises
```

Tools for tracking:
- **git:** commit before every run and record the hash.
- **Weights & Biases or TensorBoard:** overlay the loss curves of different runs.
- **matplotlib:** make your own comparison plots and keep them in the experiment folder.

---

## 🔧 Checkpoint 0: Setup and baseline instrumentation

**Goal:** a repo and logging that make every later experiment cheap to run.

| Tool | Why |
|---|---|
| `uv` + Python 3.12 | Fast, reproducible environments |
| PyTorch (MPS) and MLX | The two frameworks you'll compare |
| W&B or TensorBoard | Comparing runs side by side |
| YAML configs | Every experiment is just a config change |
| `caffeinate -i` | Stops the Mac from sleeping during runs |

**Deliverable:** a `train.py --config X.yaml` that logs train/val loss, tokens/s, peak memory and samples.

---

## 📚 Checkpoint 1: Data

**Goal:** understand what the model will learn from, and how data quality affects it.

| Dataset | Use |
|---|---|
| Tiny Shakespeare (1 MB) | Debugging only. If loss doesn't drop here, the code is broken |
| **TinyStories** (about 2 GB) | Main dataset. Models of 1–30M parameters learn coherent English from it |
| FineWeb-Edu (small slice) | Later, to see how a tiny model handles "real" text |

| Tool | Why |
|---|---|
| HF `datasets` | Download, stream and filter |
| pandas / polars | Explore length distributions and look at weird samples |
| `datatrove` (optional) | Hugging Face's cleaning and dedup pipeline, to see real-world preprocessing |

**Experiments to journal:**
- Raw vs cleaned data (dedup, removing very short or broken stories): does val loss change?
- 10% vs 50% vs 100% of the data at a fixed model size: when does more data stop helping?
- Your first look at the data: average story length, vocabulary, oddities.

---

## 🔤 Checkpoint 2: Tokenization

**Goal:** see how the tokenizer affects training speed, context use and quality.

<p align="center"><img src="assets/tokenization.png" alt="The same sentence split into 35 characters, 9 BPE subwords, or 6 words" width="100%"></p>

| Tool | What you learn |
|---|---|
| Character-level (hand-written, 10 lines) | The simplest baseline. Long sequences, tiny vocabulary |
| **Your own BPE in Python** (follow Karpathy's `minbpe`) | How BPE merges actually work |
| HF `tokenizers` (Rust) | Production speed. Compare its training time against your Python BPE |
| SentencePiece (BPE vs Unigram) | A different algorithm. How does Unigram split words differently? |
| `tiktoken` (GPT-2 / cl100k) | A pretrained general tokenizer vs one trained on your own data |

**Metrics:**
- **Compression:** characters per token on the validation set.
- **Tokenizer throughput:** MB/s to encode the whole dataset.
- **Model val loss in bits per byte (bpb).** ⭐ Per-token loss can't be compared across tokenizers because the tokens differ. Bits per byte can.
- **Embedding parameter share:** at tiny model sizes, a 50k vocabulary eats most of the parameters.

**Experiments:** vocabulary size 512 vs 2k vs 4k vs 8k vs 16k on TinyStories, measuring bpb, compression and how many parameters go to embeddings. Expect the best size for a tiny model to be small, and record why you think that is.

---

## 🚰 Checkpoint 3: Data pipeline

**Goal:** feed the GPU efficiently and learn what slows it down.

| Tool | Why |
|---|---|
| numpy `memmap` (`uint16` `.bin` file) | The standard trick: tokenize once, read random windows from disk instantly |
| PyTorch `DataLoader` vs a hand-written sampler | Measure whether the loader is ever the bottleneck |
| Python `cProfile` / `py-spy` | Find where time actually goes |

**Experiments:**
- Context length 128 vs 256 vs 512: compare speed, memory and loss.
- Random windows vs packing documents with an end-of-text token: does the model learn story boundaries?

---

## 🧱 Checkpoint 4: Baseline model and framework comparison

**Goal:** the same GPT-2-style model implemented in more than one framework, with identical settings.

Baseline architecture: learned position embeddings, LayerNorm (applied before each sublayer), GELU MLP, multi-head attention, about 5–10M parameters.

| Framework | Why try it | What to measure |
|---|---|---|
| **PyTorch + MPS** | The industry standard. Most tutorials and papers use it | tokens/s, memory, rough edges (unsupported operations) |
| **MLX** | Apple's framework, built for unified memory and Apple GPUs | tokens/s, memory, `mx.compile` speedup, lazy evaluation |
| tinygrad (optional) | A minimal framework where you can read everything | What happens under the hood |
| Pure numpy forward pass (optional, inference only) | Proves you understand every matrix multiply | Correctness vs PyTorch outputs |

**Experiments to journal:**
- Same model, same seed, same data: do the loss curves overlap? If not, find the bug. That debugging is very instructive.
- tokens/s and peak memory per framework at 3 model sizes. **Measure these yourself.** Your own numbers are the finding.
- fp32 vs bf16 in each framework.
- `torch.compile` on MPS vs `mx.compile` on MLX.

After this checkpoint, pick a main framework for the rest of the project. MLX will probably be faster here, but let your measurements decide.

---

## 📉 Checkpoint 5: Training dynamics

**Goal:** learn how optimization choices change results. Keep the architecture fixed.

| Change | Options to compare |
|---|---|
| Learning rate | A sweep (e.g., 1e-4 to 3e-3). Plot final loss against LR to see the U-shape |
| Schedule | Constant vs cosine vs WSD (warmup–stable–decay) |
| Warmup | 0 vs 100 vs 1000 steps |
| Optimizer | AdamW vs Lion vs **Muon** (recent, often noticeably faster on small GPTs) |
| Batch size | Small vs large at the same token budget, with gradient accumulation |
| Gradient clipping | Off vs 1.0. Watch for loss spikes |
| Weight decay, dropout | Is regularization needed at all on TinyStories? |
| Initialization | Default vs GPT-2 scaled init (scale residual projections by 1/√(2·layers)) |

Plot the loss curves together (W&B is good for this). Also log the gradient norm. Spikes there explain a lot of instability.

---

## 🧬 Checkpoint 6: Architecture ablations (the main part)

**Goal:** go from GPT-2 to a modern Llama-style architecture one change at a time and measure each step.

<p align="center"><img src="assets/architecture.png" alt="GPT-2 baseline block mapped to a Llama-style block, each change labelled with its ablation number" width="80%"></p>

| # | Change from baseline | What it should affect |
|---|---|---|
| 1 | Learned position embeddings → **RoPE** (also try ALiBi and no position encoding) | Quality, and generalizing to longer contexts than seen in training |
| 2 | LayerNorm → **RMSNorm** | Speed, stability |
| 3 | Norm after each sublayer vs before | Training stability, especially deeper models |
| 4 | GELU MLP → **SwiGLU** (keep parameter count equal) | Quality per parameter |
| 5 | Remove bias terms | Fewer parameters, speed |
| 6 | Tied vs untied input/output embeddings | Large effect at tiny sizes |
| 7 | Multi-head → **GQA / MQA** attention | KV-cache memory, generation speed vs quality |
| 8 | **QK-norm** | Stability at higher learning rates |
| 9 | Deep and narrow vs shallow and wide at fixed parameters | e.g., 12 layers × 256 vs 4 layers × 512 |
| 10 | Number of attention heads at fixed width | Head size vs head count |
| 11 | Stretch: tiny Mixture-of-Experts (MoE) MLP, sliding-window attention, multi-token prediction | Advanced ideas you can still test at small scale |

For each change, record:
- Δ val bpb vs baseline
- Δ tokens/s
- Δ peak memory
- Δ parameter count
- Samples side by side

At the end, combine the winners into your "v2" model and confirm the gains still hold at about 30M parameters.

**Interpretability tools** (to see why something changed, not just that it did):
- Attention-map heatmaps (matplotlib), to find heads that look at the previous token or copy patterns.
- Logit lens: what the model would predict at each layer.
- Activation and gradient statistics per layer, to spot dead or exploding layers.

---

## 📈 Checkpoint 7: Scaling experiments

**Goal:** see scaling laws on your own laptop.

- Train your best architecture at about 1M, 3M, 10M and 30M parameters (and roughly 60M if thermals allow).
- Plot final loss against parameters and against compute on log-log axes. You should see roughly straight lines.
- Fixed compute budget: a bigger model on fewer tokens vs a smaller model on more tokens. Find where your own optimum is and compare it to the Chinchilla rule of about 20 tokens per parameter.
- Note when the samples become noticeably more coherent. For example, at what size does the model keep characters' names consistent across a story?

---

## ⚡ Checkpoint 8: Inference and generation

**Goal:** make generation fast and good, and understand the tradeoffs.

| Topic | Experiments | Measure |
|---|---|---|
| **KV cache** | Naive recomputation vs a cache | tokens/s as the output gets longer |
| Sampling | Greedy, temperature, top-k, top-p, min-p, repetition penalty | Diversity (distinct-n), repetition rate, how the text reads |
| **Quantization** | fp32 → bf16 → int8 → int4 (`mlx.nn.quantize` or your own) | Model size, speed, loss increase |
| Speculative decoding | Your 3M model drafts tokens for your 30M model | Speedup, acceptance rate |
| Batching | Generating 1 vs 8 sequences at once | Throughput vs latency |
| Long context | Prompts longer than the training context (RoPE vs ALiBi models) | Where quality breaks down |

**Export tip:** if your final architecture matches Llama's (RMSNorm + RoPE + SwiGLU + GQA), you can convert the weights to Hugging Face `LlamaForCausalLM` format. From there, llama.cpp can turn it into GGUF and you can run your own from-scratch model in Ollama or LM Studio.

---

## 🎯 Checkpoint 9: Evaluation framework

**Goal:** go beyond "the loss went down."

| Method | Tool | Why |
|---|---|---|
| Val loss / bpb | Your own eval script | The main metric, comparable across tokenizers |
| Fixed prompt set (about 30 story openings) | `samples.txt` per run | Reading samples side by side over time |
| **LLM-as-judge** (the TinyStories paper's method) | A local larger model via Ollama, or an API | Scores grammar, consistency, creativity and plot from 1 to 10 |
| Diversity and repetition | distinct-1/2, n-gram repetition rate | Catches models stuck in loops |
| Memorization check | n-gram overlap with the training set | Is it generating new text or copying? |
| Targeted probes | Hand-written tests (e.g., "Lily has a red ball. What color is Lily's ball?") | Specific abilities: tracking characters, counting, cause and effect |

---

## 🗣️ Checkpoint 10 (optional): Make your model follow instructions, still from scratch

- Train on TinyStories-Instruct, or format your data as "Write a story about X with the word Y."
- Compare the pretrained-only model against the instruction-tuned one on whether it follows constraints.
- Teaches the step from pretraining to supervised fine-tuning without using anyone else's weights.

---

## 🚀 Checkpoint 11: Ship and write up

- Serve it: `mlx_lm.server` (works if your model is Llama-compatible) or a small FastAPI + Gradio chat UI.
- Write a final report from `FINDINGS.md`: the table of ablations, scaling plots, framework benchmarks and what surprised you.
- Optionally publish the model to the Hugging Face Hub and the write-up as a blog post.

---

## 📅 Suggested pace

```mermaid
gantt
    title From-scratch LLM roadmap (7 weeks)
    dateFormat  YYYY-MM-DD
    axisFormat  W%W
    section Foundations
    CP0–2 · setup, data, tokenizers          :a1, 2026-12-07, 7d
    CP3–4 · pipeline, baseline, frameworks   :a2, after a1, 7d
    section Experiments
    CP5 · training dynamics                  :a3, after a2, 7d
    CP6 · architecture ablations             :crit, a4, after a3, 14d
    CP7–8 · scaling and inference            :a5, after a4, 7d
    section Wrap-up
    CP9–11 · eval, instruct, write-up        :a6, after a5, 7d
```

| Week | Checkpoints |
|---|---|
| 1 | 0–2: setup, data, tokenizers |
| 2 | 3–4: pipeline, baseline in PyTorch and MLX, framework comparison |
| 3 | 5: training dynamics |
| 4–5 | 6: architecture ablations |
| 6 | 7–8: scaling and inference |
| 7 | 9–11: evaluation, instruction tuning, write-up |

---

## 🎨 About the visuals

The images in this README are generated with [Manim](https://www.manim.community/) from [`assets/src/scenes.py`](assets/src/scenes.py). To re-render them:

```bash
pip install manim && brew install ffmpeg cairo pango pkg-config
./assets/src/render.sh
```
