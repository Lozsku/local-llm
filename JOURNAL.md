# Journal

What I tried, what happened, what I learned. One section per checkpoint.

## Checkpoint 0: Setup (2026-12-12)

**The smoke test works.** `uv run train.py`: 826k parameters, 2000 steps, under 1 minute on the M5.
- Step 0 val loss 4.24. Expected ln(65) = 4.17, because an untrained model guesses all 65 characters
  about equally. Close enough: the code is fine.
- Final val loss **1.65**, at about 160k tokens/s.
- Samples already look like a play: names in capitals (ROMEO:, KING EDWARD IV:), line breaks, real short words.
  The sentences don't mean anything yet.

**Same seed twice gives almost, but not exactly, the same numbers.** Differences of about 0.0000002.
Apple's GPU doesn't always add numbers up in the same order. Far too small to matter.

**Noise floor: different seeds change the final val loss by about ±0.001.**
So in this setup, a change has to improve val loss by more than about 0.002 to count.

**The fanless Air slows down when it gets hot.** In a 12-minute run (26,000 steps):
full speed (~160k tokens/s) for the first 1.7 minutes, then steadily slower, down 19% (~129k) at 12.7 minutes.
- Lesson 1: compare speed with short runs and let the Mac cool down in between.
- Lesson 2: compare quality at the same number of steps, not the same amount of time.

**The very first steps are ~3× slower** while the GPU compiles its kernels. Ignore the first measurement.

**Simplified the code (Karpathy style).** The first version had a package, YAML configs, a logger class and tests:
about 900 lines in 8 files. Now it's 4 files and about 300 lines, with settings at the top of `train.py`.
The new version got a lower val loss (1.65 vs 1.72) with the same model. It changed three things at once
(AdamW's default beta2, weight decay on every parameter, random evaluation batches), so I can't say which one helped.
Exactly what rule 1 warns about.

## Checkpoint 1: Data (2026-12-12)

Code for these runs: commit `b4610e6`.

**First look (`data/tinystories/explore.py`).**
- 2.7M stories, 2.23 billion characters. A typical story is ~720 characters.
- 228 different characters, but the 132 non-ASCII ones are only 0.02% of the text: mostly curly quotes `“ ” ’`,
  dashes `– —` and `…`, plus a few accented letters, invisible spaces and broken text (`â€™`).
- Only 1 duplicate story, and no validation story appears in training. Already clean in that sense.
- Some stories stop mid-sentence, and the first validation story starts mid-sentence.

**Cleaning (`data/tinystories/prepare.py`).** Curly quotes and dashes become plain ASCII; stories that still have
unusual characters (217) or stop mid-sentence (10,285, far more than the 33 short ones I first spotted) are dropped.
Kept 99.6% of stories. The vocabulary goes from 229 characters to 94.

**Experiments.** The same 0.8M-parameter model as checkpoint 0, 5,000 steps (20M tokens) each.

Predictions, written before the runs finished:
- **Noise floor** (`ts-clean`, seeds 1337 / 2 / 3): a bit bigger than on Shakespeare, because evaluation now uses
  random batches.
- **Raw vs clean** (`ts-raw`): about the same, maybe slightly worse. Only 0.02% of characters change, but raw text
  mixes `"` and `“` for the same thing, which is harder to predict. Caveat: raw is scored on its own validation text,
  so the two numbers aren't strictly comparable.
- **Data size** (`ts-1M`, `ts-5M`, `ts-20M` vs all 2.2B): 20M tokens is exactly one pass through the data, so 20M and
  "all" should be nearly the same. 5M is seen 4 times and should be a little worse. 1M is seen 20 times and should
  memorize: low train loss, clearly higher val loss.

Results (val loss after 5,000 steps; step 0 was 4.58, close to ln(94) = 4.54):

| Run | Train | Val | Prediction right? |
|---|---|---|---|
| `ts-clean` seed 1337 / 2 / 3 | 0.883 / 0.867 / 0.866 | 0.879 / 0.873 / 0.862 | Bigger noise: yes, much bigger. Spread **0.017**, 12× Shakespeare's |
| `ts-raw` | 0.879 | 0.874 | Can't tell: inside the noise |
| `ts-20M` (seen once) | 0.872 | 0.865 | Yes: inside the noise of "all data" |
| `ts-5M` (seen 4×) | 0.854 | 0.868 | No: inside the noise. Train is now below val, the first hint of memorizing |
| `ts-1M` (seen 20×) | 0.815 | **0.900** | Yes: the only clear result. The train/val gap grew all through training (0.015 → 0.085) |

What I learned:
- **The noise floor decides what you can conclude.** Seeds alone moved val loss by 0.017, so the raw-vs-clean and
  5M-vs-20M differences mean nothing. The noise is large because evaluation uses 50 *random* batches (only 0.9% of the
  validation text), which differ from run to run. Fix before checkpoint 2: always evaluate on the same batches.
- **Repeating data hurts once it's repeated many times.** 1M tokens seen 20 times memorizes; 5M seen 4 times
  barely does. Below about one pass, more data doesn't help, because the model never sees it.
- **This tiny model is the limit, not the data.** On full data, train and val loss are equal: no memorizing at all.
  A bigger model (checkpoint 7) is what would benefit from TinyStories' 2.2 billion characters.
- **Cleaning didn't measurably help the loss**, but it shrank the vocabulary from 229 to 94 (34k fewer parameters)
  and made the text consistent. That matters more for checkpoint 2's tokenizers.
- **The samples learned the story format:** "Once upon a time, there was a little boy named Tim...", then
  `<|endoftext|>` and a new story. Grammar is mostly right; the stories don't make sense yet. Samples from 1M and
  full data look about equally good; loss saw the difference before my eyes could.
- Back-to-back runs got slower (148k → ~125k tokens/s) because the Mac never cooled down. Fine here, since quality
  is compared at the same number of steps.

**Fix: evaluation now uses the same batches every time** (`eval_ix` in `train.py`, picked once with a fixed seed).
Check: with learning rate 0 the model never changes, so its score shouldn't either. New version: val 4.5775 at
steps 0, 10 and 20, identical. Old version: 4.5778, 4.5777, 4.5778. Next: re-measure the noise floor with this fix.

**Re-measuring the noise floor with fixed evaluation** (`ts-fixed-eval`, seeds 1337 / 2 / 3; code `5ea17e4`).
The old spread of 0.017 had two causes: different training (seed changes the starting weights and batch order) and
different grading text. Only the first is left. Prediction: the spread drops from 0.017 to about 0.005, because
50 random batches is only 0.9% of the validation text, so grading was probably the bigger cause.

Results: val 0.8744 / 0.8761 / 0.8732, spread **0.003**. Prediction (about 0.005) was close; grading on different text
was most of the old noise.

Bonus check: the checkpoint 1 models were still on disk, so I re-graded them on the same fixed text (one-off script,
not in the repo). It reproduces `ts-fixed-eval` exactly (0.8744), so it grades the same way.

| Model | Old random grade | Fixed grade |
|---|---|---|
| clean, seed 1337 / 2 / 3 | 0.879 / 0.873 / 0.862 | 0.8776 / 0.8772 / 0.8700 |
| 20M tokens | 0.865 | 0.8727 |
| 5M tokens | 0.868 | 0.8759 |
| 1M tokens | 0.900 | **0.9107** |

What I learned:
- **The real noise floor (training randomness only):** all 6 full-data models graded on the same text land between
  0.8700 and 0.8776 (std about 0.003). Three seeds gave 0.003, which was a bit lucky. From now on, a difference has
  to be bigger than about **0.007** to count.
- **Checkpoint 1's conclusions hold:** 5M and 20M are inside the normal range, no different from all 2.2B tokens.
  1M is clearly worse (0.911): memorization is the one real effect.
- Same seed, different result: `ts-clean` (0.8776) and `ts-fixed-eval` (0.8744) both use seed 1337, but the new code
  no longer uses the random generator for grading, so training sees its batches in a different order.

## Checkpoint 2: Tokenization (2026-12-12)

**2.1 Our own BPE** (`bpe.py`, commit `76f367d`). Learn 256 merges (vocab 512) on 1 MB of cleaned TinyStories.

Predictions, before running:
- The first merges are the most common letter pairs in English with a space: things like `e `, ` t`, `th`, `he`, `d `.
- After 256 merges, the longest tokens are whole common words with their space: ` the`, ` was`, ` and`, maybe ` Lily`.
- `<|endoftext|>` appears about 1,300 times in 1 MB, so parts of it (`<|`, `endoftext`) may become tokens.
- Compression about 2.2 characters per token: each token covers about two characters, so the model sees twice
  as much text in the same 128-token window.
- Pure Python is slow: training takes a few minutes.

Results: 17 seconds to learn 256 merges; **2.43 characters per token**; decode(encode(text)) gives back the exact text.
- First merges: `e ` `d ` `th` ` a` `. ` `t ` `y ` `s ` `nd ` `to` `er` `ed ` `the ` `, ` ... ` and `. As predicted, except the
  space sticks to the *end* of words (`the `), not the start.
- **Surprise: the longest tokens are whole phrases**, not words. The longest is `.\n<|endoftext|>\nOnce upon a time, `:
  35 characters in one token. Others: `there was a `, `One day, `, `wanted to `, `said, "`. TinyStories is so
  repetitive that whole openings become single tokens.
- **A flaw:** "Once upon a time, there was a little girl named Lily." becomes
  `Once upon a tim | e,  | there was a  | little  | g | ir | l  | named  | Lil | y | .`
  Merges cross word boundaries, so "time" is cut into `tim` + `e, `. GPT-2 avoids this by splitting text into words,
  numbers, spaces and punctuation first, and only merging inside those pieces.
- Two predictions wrong: tokens grew into phrases, and training took 17 seconds, not minutes.

**2.2 Split into words first, and compare with production tokenizers** (`bpe.py`). New: an optional split pattern
(GPT-2's regex) that cuts text into words, numbers, spaces and punctuation before merging. Training now counts each
distinct chunk once, weighted by how often it appears. New dependencies: `regex` (for the GPT-2 pattern), `tiktoken`
(OpenAI's GPT-2 tokenizer, already trained) and `tokenizers` (Hugging Face, written in Rust). All four: vocab 512
trained on the same 1 MB, encoding 1 MB of val text.

Predictions, before running:
- With the split, "time" stays whole (` time`), and phrase tokens like `there was a ` disappear.
- The split *lowers* compression on this data: phrases can't be tokens any more. About 2.43 → 2.2 characters per token.
- Ours with split trains much faster than without (each distinct word is counted once, not every occurrence): seconds.
- HF tokenizers trains and encodes 50-100× faster than ours, with about the same compression as ours with the split
  (same algorithm, same split).
- tiktoken has 50,257 tokens learned on web text, so almost every common word is one token: about 4 characters per token.

Results:

| tokenizer | train (vocab 512, 1 MB) | encode 1 MB | chars/token | round trip |
|---|---|---|---|---|
| ours, no split | 16.8 s | 0.06 MB/s | 2.43 | exact |
| ours, GPT-2 split | 0.8 s | 16.1 MB/s | 2.41 | exact |
| HF tokenizers | 0.1 s | 4.9 MB/s (23.8 with `encode_batch`) | 2.41 | exact |
| tiktoken gpt2 | already trained | 36.7 MB/s | 3.95 | exact |

```
ours, no split      Once upon a tim | e,  | there was a  | little  | g | ir | l  | named  | Lil | y | .
ours, GPT-2 split   Once |  upon |  a |  time | , |  there |  was |  a |  little |  gir | l |  named |  Lily | .
HF tokenizers       Once |  upon |  a |  time | , |  there |  was |  a |  little |  gir | l |  named |  Lily | .
tiktoken gpt2       Once |  upon |  a |  time | , |  there |  was |  a |  little |  girl |  named |  Lily | .
```

- **The split fixes the flaw**: ` time` and ` Lily` are whole, and the space now sits at the *start* of words, like GPT-2.
- **Our BPE matches Hugging Face's**: the same splits, and 415,708 vs 415,695 tokens on 1 MB (13 apart, from ties
  between equally common pairs). 50 lines of Python reproduce the production algorithm.
- **Compression barely dropped** (2.43 → 2.41, predicted 2.2). The phrase tokens looked impressive but saved little:
  most of the gain comes from common words, which the split keeps.
- **Speed surprise: our Python encoder beat HF's Rust one** (16.1 vs 4.9 MB/s on one string). Not because Python is
  fast: TinyStories has only 4,632 distinct words in 1 MB, so after splitting, almost every word is already in the
  cache and encoding is a dictionary lookup. HF in parallel (`encode_batch`) reaches 23.8 MB/s, and tiktoken 36.7.
  On varied web text the cache would help far less.
- Training with the split is 20× faster (0.8 s vs 16.8 s) for the same reason: 4,632 distinct chunks instead of
  1 million bytes. HF is still 8× faster. Vocab 4096 takes 7.5 s with ours, fast enough to use ours from now on.
- tiktoken compresses best (3.95) because it has 50,257 tokens, 100× more than ours. That is the vocabulary-size
  question for 2.4.

Lesson: the algorithm is simple, and how fast it runs depends more on the data (how repetitive it is) than on the
language it is written in.

**2.3 Bits per byte** (commit above). Loss per token can't be compared across tokenizers: a token is one character for
one model and four for another. Bits per byte can: `bpb = loss / ln(2) / bytes per token`. New:
- `data/tinystories/prepare_bpe.py 4096` tokenizes the cleaned text with our BPE (GPT-2 split; merges learned on 10M
  characters; 100M characters of train and all of val encoded) into `data/ts-bpe4096/`. Each size takes under a minute.
- `train.py` reads either tokenizer, logs `val_bpb`, and at the end takes a **final exam**: bpb over the *whole* val
  set (22M characters), saved to `final.json`. Every tokenizer is graded on exactly the same text, which the fixed
  eval windows can't do across datasets (their windows cover different text).

| vocab | chars per token (val) | parameters | share in vocabulary layers |
|---|---|---|---|
| 94 (characters) | 1.00 | 0.83M | 3% |
| 512 | 2.41 | 0.94M | 14% |
| 1024 | 3.17 | 1.07M | 24% |
| 2048 | 3.66 | 1.33M | 39% |
| 4096 | 3.95 | 1.86M | 56% |
| 8192 | 4.07 | 2.91M | 72% |

Compression flattens out: going 4096 → 8192 only adds 3% characters per token, but doubles the vocabulary layers.

**2.4 Vocabulary size** (predictions, before running). The same model and the same 5000 steps × 32 × 128 tokens,
`config/tinystories.py --dataset=ts-bpe<V>`. Only the tokenizer changes. Note: with bigger tokens, each step also
covers more text, and the 128-token window covers more context (128 → ~500 characters). That is the point of BPE.
- The character run reproduces checkpoint 1: val loss 0.874, which is 1.26 bpb.
- Every BPE size beats characters, because the model reads 2.4-4× more text in the same steps.
- The best is 2048, about 1.10 bpb. 8192 is a bit worse than 4096: thousands of rare tokens, each seen too few times
  for a tiny model to learn.
- Tokens per second fall as the vocabulary grows (the output layer gets bigger): 8192 about 30% slower than characters.
- A second seed (characters and 4096) moves the final-exam bpb by less than 0.005.

Results (final exam = bpb on the whole val set; lower is better):

| vocab | final exam bpb | val loss per token | tokens/s | minutes |
|---|---|---|---|---|
| characters | **1.258** (seed 2: 1.260) | 0.874 | 150k | 2.4 |
| 512 | 1.023 | 1.712 | 140k | 2.5 |
| 1024 | 0.935 | 2.054 | 128k | 2.8 |
| 2048 | 0.878 | 2.226 | 116k | 3.1 |
| 4096 | 0.822 (seed 2: 0.825) | 2.230 | 98k | 3.6 |
| 8192 | **0.797** | 2.252 | 78k | 4.6 |

![bpb by vocabulary size](docs/media/cp2-vocab-size.png)

- The character run reproduced checkpoint 1 exactly (val loss 0.8744), so the new code didn't change training.
- Seed noise on the final exam: 0.002 (characters) and 0.003 (4096). Every gap in the table is far bigger.
- **Bigger vocabulary won every time, up to 8192**: 1.258 → 0.797 bpb, 37% fewer bits for the same text. I predicted
  2048 would be best and 8192 worse; wrong. Even with 72% of its parameters in the vocabulary layers, 8192 still won.
  The gains shrink though: 512 → 1024 saves 0.088, 4096 → 8192 only 0.025.
- Loss per token goes *up* with vocab size (0.87 → 2.25) while bpb goes down: each token carries more text, so it is
  harder to guess, but there are far fewer of them. This is why loss can't compare tokenizers.
- Tokens/s fell 48% at 8192 (predicted 30%): the output layer is 128 × 8192 per token, more work than all 4 blocks.
  But each token is 4 characters, so 8192 still reads 2.1× more *characters* per second than the character model.
- Samples: the 8192 model writes a coherent bunny story; the character model loses track within a sentence
  ("Tim lived in a small cat named Max").

But two things change with the vocabulary: the model reads more text in the same steps (up to 4×) and it has more
parameters (0.83M → 2.91M). Is it just more text?

Control run, added after seeing the results (prediction before running it): the character model trained 4× longer
(20,000 steps, reading 82M characters, the same as the 8192 run) closes most of the gap but not all: about 1.0 bpb.

Result: **1.079 bpb** after 11.6 minutes (predicted about 1.0). Reading the same text closes only 39% of the gap
(1.258 → 1.079, vs 0.797 for BPE 8192, which took 4.6 minutes). So more text is part of the story, not most of it.
What's left: the 128-token window is 128 characters for the character model but about 520 for BPE 8192, so it sees
4× more of the story; and the vocabulary layers give it 2M extra parameters. Untangling those two is a job for
checkpoint 3 (context length) and checkpoint 7 (scaling).

Lessons:
- Measure the tokenizer in bits per byte, on the same text, or the comparison is meaningless (loss per token went
  *up* while the model got better).
- For this model, a bigger vocabulary is almost free quality: the model reads more text per step and sees more
  context per window. The cost is speed per token and the size of the vocabulary layers.
- **Decision:** from now on, the default dataset is `ts-bpe4096`. 8192 is 0.025 better but 27% slower per token, and
  already 72% vocabulary. 4096 keeps the model mostly "model". (Revisit at checkpoint 7, where models get bigger.)

## Checkpoint 3: Data pipeline (2026-12-12)

From now on the default is our BPE with 4096 tokens (`config/tinystories.py`). Baseline: final exam 0.822 bpb.

**3.1 Is loading data the bottleneck?** Each step, `get_batch` picks 32 random windows from the memmap file, copies
them into PyTorch tensors and sends them to the GPU. Measured with Python's built-in profiler, no new code:
`uv run python -m cProfile -s tottime train.py config/tinystories.py --max_iters=500`.

Predictions, before running:
- `get_batch` takes under 5% of the time. The GPU work dominates.
- Since the training loop never waits for the GPU (no `.item()` until evaluation), the CPU runs ahead, and the waiting
  shows up somewhere unexpected in the profile.

Results:
- The profile *looked* like loading was the problem: `get_batch` 16.6 s, almost all of it inside `.to(device)`. But
  that is where the CPU **waits for the GPU**: PyTorch queues GPU work without waiting, and the copy of the next batch
  has to wait until the GPU catches up. (`.item()`, 11.6 s, is the same waiting during evaluation.) Prediction 2 right.
- Timed directly: building a batch takes **0.16 ms**, copying it to the GPU **0.38 ms**. A training step takes about
  **36 ms**. Loading is **1.5%** of the time. Prediction 1 right.
- A vectorized `get_batch` (one numpy fancy-index instead of a Python loop over 32 windows) is 15× faster: 0.011 ms.
  It would save 0.4% of the step, so **the code stays as it is**. Same for PyTorch's `DataLoader` with worker
  processes: it can save at most the 1.5% that loading costs.

Lesson: a profiler shows where the CPU *waits*, not what is slow. With a GPU, time measured in Python lands at the
next point that has to wait for the GPU. Time the suspect alone before fixing it.

**3.2 Context length.** How many tokens the model sees at once: 128 vs 256 vs 512 vs 1024. Tokens per step stay the
same (4,096), so the batch shrinks as the window grows: 32×128, 16×256, 8×512, 4×1024. A TinyStories story is about
820 characters, about 210 tokens. (Corrected after the run: I first wrote 900 and 230.)

Predictions, before running:
- 256 is clearly better than 128 (about 0.80 vs 0.822 bpb): the whole story fits, so the model sees who "Tim" is when
  he comes back. 512 and 1024 add little: the extra window holds the previous story, which doesn't help.
- 1024 may even be a little worse: a batch of only 4 windows gives noisier gradients.
- Speed: attention costs grow with the window, so 1024 is about 30% slower per token than 128.
- Memory grows with the window (attention scores are window × window per sequence).

Results:

| context × batch | final exam bpb | tokens/s | minutes | GPU memory |
|---|---|---|---|---|
| 128 × 32 | **0.822** | 92k | 3.5 | 1.2 GB |
| 256 × 16 | 0.830 | 78k | 4.6 | 2.2 GB |
| 512 × 8 | 0.854 | 60k | 5.9 | 2.2 GB |
| 1024 × 4 | 0.895 | 41k | 8.5 | 3.3 GB |

![bpb by context length](docs/media/cp3-context-length.png)

- **Longer context was worse, every time.** I predicted 256 would win; it lost by 0.008, twice the noise floor.
- 128 reproduced checkpoint 2 to four digits (0.8218): same code, same seed, same result.
- Speed fell much more than predicted: 1024 is 55% slower per token (predicted 30%). For a model this narrow
  (128 channels), comparing every token with 1,024 others is a big share of the work.
- Memory grew 1.2 → 3.3 GB (`driver_allocated_memory` grows in steps, so 256 and 512 read the same).

Control run, added after seeing the results (prediction before running it): context 128 with batch 8, the same
8 windows per step as the 512 run but 4× fewer tokens. If the small batch is what hurt, this run is worse than
512 (above 0.854 bpb): with the same number of windows, longer context then helps.

Result: **0.962 bpb**, far worse than 512 × 8 (0.854). With the same number of windows, the longer window wins
easily (it also reads 4× more tokens, so this shows context isn't harmful, not exactly how much it helps).
So the loss came from the batch: 4 windows per step means each update learns from only 4 stories, and every update
leans towards them. 32 short windows give a smoother, more representative update.

Lessons:
- With a fixed budget of tokens per step, the window length and the number of windows trade against each other.
  For a 1.9M-parameter model on 210-token stories, many short windows beat a few long ones.
- Context the model can't use is pure cost: 55% slower, 3× the memory.
- **Decision:** keep 128 × 32. Revisit when the model is bigger (checkpoint 7) and when attention changes
  (checkpoint 6, RoPE).

**3.3 Packing and story boundaries.** Our `.bin` files already *pack* the stories end to end with
`<|endoftext|>` between them, and windows start anywhere, so most windows cross a story boundary. Does the model learn
where stories end? Every sample so far says yes: e.g. the BPE 512 sample ends a story with `The end.`, writes
`<|endoftext|>` and starts a new one with `Once upon a time`. The alternative, windows that each start at a story's
beginning, needs a list of story starts; with 128-token windows the model would never see the ending of a 210-token
story. Not run; the samples answer the plan's question.

## Checkpoint 4: PyTorch vs MLX (2026-12-12)

New: `train_mlx.py`, the same GPT and training loop in Apple's **MLX** (v0.32.5), in one file of about 230 lines. Same
settings, same data, same eval windows (borrowed from PyTorch's random generator), same `log.csv`. What's different:
- MLX is **lazy**: lines like `loss = step(x, y)` only describe the work. Nothing runs until `mx.eval`.
- `mx.compile` fuses the whole training step (forward, backward, optimizer) into one GPU program.
- MLX's fast attention has no dropout, so the framework comparison runs both at `dropout=0`.
- A gotcha found while writing it: MLX's `AdamW` has `bias_correction=False` by default; PyTorch always corrects.
  Without `bias_correction=True` the first steps would take much bigger updates, and the curves would differ.
- Also new in `train.py`: `dtype='bfloat16'` (mixed precision via `torch.autocast`), `compile=True`
  (`torch.compile`) and `final_exam=False` (skip the whole-val exam, for quick speed tests).

**4.1 Do the two frameworks learn the same?** Tiny model, BPE 4096, 5000 steps, dropout 0, seeds 1337 and 2 in each.
Random numbers differ between frameworks (init weights, batches), so the curves can't be identical, only the same
within seed noise.

Predictions, before running:
- Final exam bpb within 0.005 between frameworks, the same as between seeds.
- Dropout 0 is slightly better than 0.1 here (0.822): the model reads each token once, so there is nothing to overfit.
- MLX is about 1.5× faster on this tiny model (its first test showed 207k vs 115k tokens/s).

Results:

| run | final exam bpb | tokens/s | minutes | memory |
|---|---|---|---|---|
| PyTorch, seed 1337 | 0.8007 | 96k | 3.4 | 1,167 MB (driver allocated) |
| PyTorch, seed 2 | 0.8003 | 96k | 3.7 | 1,167 MB |
| MLX, seed 1337 | 0.7997 | 155k | 2.3 | 690 MB (peak) |
| MLX, seed 2 | 0.7988 | 156k | 2.3 | 690 MB |

![PyTorch vs MLX loss curves](docs/media/cp4-torch-vs-mlx.png)

- **The frameworks learn the same.** All four runs fall within 0.002 bpb, and the curves lie on top of each other.
  MLX is 0.001 lower on average, inside the noise. No bug to hunt this time: the `bias_correction` gotcha was caught
  by reading the docs before running.
- **MLX is 1.6× faster** on this model (predicted 1.5×), and needs less memory, though the two numbers measure
  different things (PyTorch: everything the Metal driver holds, including its cache; MLX: the peak actually used).
- **Dropout 0 beats 0.1 by 0.022** (0.800 vs 0.822), more than predicted. When every token is read once, there is
  nothing to memorize, so dropout only slows learning. A checkpoint 5 finding, found early.

**4.2 Speed** at three sizes: tiny (4 layers, 128 wide, 1.9M parameters), small (6 layers, 256 wide, 6.8M) and
medium (8 layers, 384 wide, 17.3M). Each 300 steps, tokens/s measured over the last 100. PyTorch: fp32, bf16,
torch.compile. MLX: compiled fp32, bf16, and not compiled. Runs alternate between frameworks so both get the same heat.

Predictions, before running:
- MLX wins at every size, by less as the model grows (big matrix multiplies are fast in both; MLX's advantage is
  less overhead per operation): ~1.7× tiny, ~1.2× medium.
- bf16 helps both at medium size (~1.3×) and does little for tiny (overhead dominates there).
- `torch.compile` on MPS gives ~1.2×; uncompiled MLX loses ~30% of its speed.

Results (tokens/s over the last 100 of 300 steps; speed relative to PyTorch fp32 at the same size):

| | tiny 1.9M | small 6.9M | medium 17.4M |
|---|---|---|---|
| PyTorch fp32 | 105k (1.00×) | 32k (1.00×) | 13.6k (1.00×) |
| PyTorch + `torch.compile` | 1.11× | 1.14× | 1.07× |
| PyTorch bf16 (autocast) | 1.23× | 1.65× | 1.48× |
| MLX, not compiled | 1.25× | 1.22× | 1.25× |
| MLX fp32, compiled | **1.78×** | **1.64×** | **1.70×** |
| MLX bf16, compiled | 2.00× | 2.41× | 1.93× |
| memory, PyTorch fp32 / MLX fp32 / MLX bf16 | 1.2 / 0.7 / 0.5 GB | 1.2 / 1.8 / 1.1 GB | 2.3 / 2.9 / 1.7 GB |

![speed chart](docs/media/cp4-speed.png) (drawn by `docs/media/cp4_speed.py`)

- **MLX is about 1.7× faster at every size.** I predicted its lead would shrink as the model grows; it didn't
  (1.78, 1.64, 1.70). So it isn't only less overhead per operation: its GPU kernels are faster on this chip too.
- **Even uncompiled MLX beats PyTorch** (1.22-1.25×). Compiling adds another ~35% (predicted 30%).
- **`torch.compile` barely helps on MPS** (1.07-1.14×, predicted 1.2×), and its first 100 steps were slower than
  no compile at all while it built its kernels.
- **bf16 helps more than predicted**, even for tiny (PyTorch 1.23×). The best is MLX bf16: 1.9-2.4× PyTorch fp32.
  Its loss isn't checked here: MLX bf16 stores the *whole* model in 16 bits, PyTorch's autocast keeps fp32 weights.
  Whether pure bf16 trains as well is a checkpoint 5 question.
- Memory can't be compared across frameworks (different measures, see 4.1), but within MLX, bf16 cuts it ~40%.
- Thermal note: the 18 runs alternated frameworks; each lasted under 2 minutes, inside the full-speed window
  from checkpoint 0.
- What these numbers mean in practice: the medium model (17M) on MLX bf16 does 26k tokens/s, so a 5000-step run
  takes about 13 minutes.

Lessons:
- Same model, same math, same results, but 1.7× apart in speed. The framework matters on Apple silicon.
- Measure warm-up separately: compile and MPS kernel set-up make the first interval misleading.

**Decision (proposed, needs your OK):** MLX becomes the main framework from checkpoint 5: 1.7× faster means 1.7×
more experiments per day. `train.py` (PyTorch) stays as the reference, since most tutorials and papers use it.

## Checkpoint 5: Training dynamics (2026-12-12)

**MLX is now the main framework** (decision from checkpoint 4, agreed). `train.py` stays as the PyTorch reference.
Baseline: tiny model (1.9M), BPE 4096, 5000 steps × 32 × 128, dropout 0 (now in `config/tinystories.py`), AdamW
lr 1e-3 with cosine decay to 1e-4, warmup 100, weight decay 0.1, clipping at 1.0. Checkpoint 4: **0.7997 bpb**
(seed noise about 0.001). Every experiment changes exactly one of these.

New settings in `train_mlx.py`, each a few lines:
- `grad_norm_max` in `log.csv`: the largest gradient norm (before clipping) since the last log line. Spikes show up here.
- `schedule`: `cosine`, `constant`, or `wsd` (warmup, stable, then a straight line down over the last 20%).
- `optimizer_name`: `adamw`, `lion` (only keeps the *sign* of the update, so every weight moves by the same amount),
  or `muon` (for the weight matrices inside the blocks; it orthogonalizes each update so no single direction
  dominates. Embeddings, output layer, biases and LayerNorms stay on AdamW). Both come with MLX.
- `scaled_init`: GPT-2's trick: the two layers in each block that write back into the residual start smaller,
  std 0.02/√(2·layers), so the residual doesn't grow with depth.
- Side note: an early smoke test silently ran AdamW instead of Lion, the zsh word-splitting trap again (the whole
  `$o` became one setting's value). `train_mlx.py` now rejects unknown optimizer or schedule names.

Predictions, before running (all 5000 steps, one change each):
- **Baseline rerun** gives exactly 0.7997. The gradient norm is largest early (2-3) and settles below 1, so clipping
  at 1.0 only acts in the first few hundred steps.
- **Learning rate** (3e-4, 1e-3, 2e-3, 3e-3, 6e-3, 1e-2; min_lr = lr/10): a U-shape. Best at 2e-3 to 3e-3 (about
  0.79): small models take high rates. 3e-4 clearly worse (about 0.85). 1e-2 spikes and is worse than 1e-3.
- **Schedule**: constant is worst (+0.02, it never slows down to settle). WSD ≈ cosine (within 0.005).
- **Warmup** 0 / 1000: no warmup changes little for a 4-layer model; 1000 is slightly worse (+0.005, it spends
  20% of training at a low rate).
- **Optimizer**: Muon (lr 0.01 / 0.02 / 0.04) is best, about 0.02 lower than AdamW. Lion (lr 1e-4 / 3e-4) at its
  best ties AdamW.
- **Batch size** at the same 20M tokens: 16 × 10,000 steps, 64 × 2,500, 128 × 1,250 (same lr). More, smaller steps
  win: 16 is best, 128 worst (about +0.05).
- **No gradient clipping**: within noise. A tiny model has no spikes to clip.
- **No weight decay**: within noise. Every token is read once, so there is nothing to overfit.
- **Scaled init**: within noise at 4 layers.

Results (final exam bpb; baseline 0.7998; noise about 0.001):

| experiment | bpb | vs baseline | predicted |
|---|---|---|---|
| baseline rerun | 0.7998 | (0.7997 in checkpoint 4) | exactly 0.7997 |
| lr 3e-4 | 0.9237 | +0.124 | about 0.85 |
| lr 2e-3 | 0.7708 | −0.029 | |
| lr 3e-3 | 0.7667 | −0.033 | best, about 0.79 |
| **lr 6e-3** | **0.7644** | **−0.035** | |
| lr 1e-2 | 0.7651 | −0.035 | spikes, worse than 1e-3 |
| constant schedule | 0.8068 | +0.007 | +0.02 |
| **WSD schedule** | **0.7699** | **−0.030** | ≈ cosine |
| warmup 0 | 0.7981 | −0.002 | little change |
| warmup 1000 | 0.7950 | −0.005 | +0.005 |
| Lion lr 1e-4 | 0.8637 | +0.064 | |
| Lion lr 3e-4 | 0.7914 | −0.008 | ties AdamW |
| batch 16 × 10,000 steps | 0.7789 | −0.021 | best |
| batch 64 × 2,500 | 0.8315 | +0.032 | |
| batch 128 × 1,250 | 0.8856 | +0.086 | about +0.05 |
| no clipping | 0.8006 | +0.001 | within noise |
| **no weight decay** | **0.7898** | **−0.010** | within noise |
| scaled init | 0.8053 | +0.006 | within noise |

- **The baseline learning rate was too low.** Final bpb against lr is a U-shape with a wide flat bottom: everything
  from 3e-3 to 1e-2 lands within 0.002. The left side is steep (3e-4: +0.124). The right side never turned up:
  even 1e-2 worked, though its gradient norm spiked to **67** in the first 500 steps (baseline: 2.5) and recovered.
  I used 1e-3 since checkpoint 0 without testing it.
- **WSD beat cosine by 0.030**, and I predicted a tie. Probably the same cause: with a too-low peak, cosine starts
  lowering the rate right away, while WSD keeps the full rate for 80% of training. With a better peak the gap may
  shrink; tested below in the combined run.
- **Smaller batches win at the same tokens:** 16 × 10,000 steps beats 32 × 5,000 beats 128 × 1,250. With a fixed
  amount of text, more updates matter more than cleaner ones, at least at this learning rate.
- **Weight decay hurts** (−0.010 without it). I predicted no effect. Nothing to overfit here, so decay only pulls
  useful weights towards zero.
- **Clipping never mattered**: after the first 500 steps the largest gradient norm is about 1.2-1.3, so clipping at
  1.0 trims a little every interval, but turning it off changes nothing (+0.001).
- **Scaled init is slightly worse** (+0.006). At 4 layers there is no deep residual to protect, and it starts the
  blocks' outputs 2.8× smaller.
- Warmup barely matters for this 4-layer pre-LN model. 1000 was slightly *better*, not worse.
- **Lion** at 3e-4 beats AdamW at 1e-3, but not AdamW at its best rate (0.764). It would need its own sweep.

**The Muon mystery.** Muon came out *terrible*: 1.128 / 1.164 / 1.186 bpb at lr 0.01 / 0.02 / 0.04, and worse at
higher rates, while it is known to beat AdamW on small GPTs. Debugging:
1. Its gradient norm stayed around 3 for the whole run (AdamW: settles at 1.2), and the loss crawled.
2. Reading MLX's `Muon` source: weight decay is added to the *gradient* (`gradient + weight_decay * parameter`)
   *before* Muon orthogonalizes the update. Orthogonalizing throws away the size of the update and keeps only its
   direction. In a tiny model, 0.1 × weight is as big as the real gradient, so the direction was mostly "shrink the
   weights".
3. Test, 1000 steps: Muon with weight decay 0 reaches val loss **2.618**; AdamW at step 1000: 2.756; Muon with decay:
   3.500. With `compile=False` and decay it is still bad (3.514), so it isn't a compile bug.
4. Fix (committed): Muon gets no weight decay; AdamW keeps its own setting for the rest.

Prediction for the rerun (Muon lr 0.01 / 0.02 / 0.04, before running): Muon beats AdamW at the same 1e-3 baseline
by about 0.03, best at 0.02, about 0.77.

Result: **Muon 0.7487 / 0.7476 / 0.7707** at lr 0.01 / 0.02 / 0.04. The best optimizer by far: −0.052 vs the
baseline, and 0.017 better than AdamW at its own best learning rate. Better than predicted (0.77).
One flag in someone else's code was the difference between "worst" and "best".

**5.10 The combined recipe.** The winners together: Muon 0.02 for the matrices, AdamW at lr 6e-3 (min 6e-4) for the
rest, WSD schedule, no weight decay. Batch stays 32 (16 is better but takes twice as long). Two seeds.

Prediction, before running: the gains overlap (the higher rate and WSD both fix "learning rate too low"; Muon
already ignores AdamW's rate for most weights), so they don't add up: about 0.735, not 0.80 − 0.13.

Result: **0.7206 and 0.7217** (two seeds), better than predicted (0.735). From 0.800 to 0.721: **10% fewer bits,
from training settings alone**, same model, same data, same 2.5 minutes. The gains overlapped less than I expected.

![every experiment vs the baseline](docs/media/cp5-experiments.png)
![learning rate sweep](docs/media/cp5-lr-sweep.png)
![from the old baseline to the new recipe](docs/media/cp5-optimizers.png)
![gradient norm spike](docs/media/cp5-grad-norm.png)

(Charts: `docs/media/cp5_charts.py`, and `plot.py --bpb` / `--y=grad_norm_max --log`. The broken Muon runs were
overwritten by the fixed ones; their numbers are above.)

Lessons:
- **Test the settings you inherited.** lr 1e-3 came from checkpoint 0 and was never checked. It cost 0.035.
- **Wrong predictions were about "no effect":** weight decay, WSD and warmup 1000 all mattered when I said they
  wouldn't. Small effects add up once the noise is small enough to see them.
- **When a famous method fails, suspect the setup first.** Muon went from worst to best by changing one setting,
  found by reading the library's source.
- Gradient norms explained the 1e-2 run (one big spike early, then calm) and the broken Muon (never settled).

**Decision:** the combined recipe is the new default in `train_mlx.py` (lr 6e-3 → 6e-4, WSD, Muon 0.02 + AdamW,
no weight decay). Baseline for checkpoint 6: **0.721 bpb**, noise about 0.001.

## Checkpoint 6: Architecture (2026-12-12)

Code for these runs: commit `72ef021`. The training recipe stays fixed (checkpoint 5: Muon + AdamW, WSD, 5,000
steps, 0.721 bpb); only the model changes, one switch at a time. Every switch defaults to the GPT-2 baseline.
`n_kv_head`, `pos_enc`, `norm`, `norm_first`, `mlp`, `bias`, `tie_embeddings`, `qk_norm` are new settings.
Runs now also save their weights (`model.safetensors`, not committed).

Smoke test notes (40 steps each, every switch): all run; parameter counts match the arithmetic (RoPE/ALiBi/none
−16,384 for the position table, tied −524,288, MQA −99,072). SwiGLU with hidden 8/3 × 128 = 341 ran ~20% slower
than 344 in a micro-benchmark: odd sizes are slow on the GPU, so the hidden size is rounded up to a multiple of 8
(+0.8% MLP parameters).

Where the parameters are today: 56% in the two vocabulary tables (2 × 524,288), 43% in the 4 blocks (793,088),
1% position table.

Predictions, written before any 5,000-step run (baseline 0.7206 / 0.7217):

| Run | Change | Prediction |
|---|---|---|
| `cp6-baseline` | rerun of the recipe on the refactored code | 0.7206 ± 0.001: same seed, same math |
| `cp6-rope` | RoPE instead of the learned position table | −0.010: relative positions generalize better |
| `cp6-alibi` | ALiBi | −0.005 |
| `cp6-nopos` | no position information at all | +0.015: the causal mask leaks some position, but not enough |
| `cp6-rmsnorm` | RMSNorm instead of LayerNorm | within noise, a few % faster |
| `cp6-postnorm` | norm after the residual add | +0.010: worse at this high learning rate |
| `cp6-swiglu` | SwiGLU MLP, same size | −0.008 |
| `cp6-nobias` | no biases | within noise, slightly faster |
| `cp6-tied` | output head shares the token table (−28% parameters) | −0.005: the shared table gets twice the gradient |
| `cp6-gqa2` | 2 key/value heads for 4 query heads | +0.003 |
| `cp6-mqa` | 1 key/value head | +0.010 |
| `cp6-qknorm` | RMSNorm on queries and keys | within noise: nothing is unstable at this rate |
| `cp6-deep` | 8 layers × 92 wide (same block parameters) | −0.005: depth helps, smaller vectors and table hurt |
| `cp6-wide` | 2 layers × 180 wide | +0.020 |
| `cp6-heads2` | 2 heads of 64 | +0.005 |
| `cp6-heads8` | 8 heads of 16 | −0.003 |

Overall guess: no single change beats −0.015. The architecture matters less than the training recipe did, at this
size and 20M tokens.

Results (final exam on the whole val set; baseline rerun **0.7204**, the refactor changed nothing; noise ≈ 0.001):

| Run | bpb | Δ | Params | Prediction right? |
|---|---|---|---|---|
| `cp6-rope` | **0.7116** | **−0.009** | 1.84M | Yes (−0.010) |
| `cp6-qknorm` | **0.7119** | **−0.009** | 1.86M | **No**: predicted no effect |
| `cp6-swiglu` | **0.7129** | **−0.008** | 1.86M | Yes (−0.008) |
| `cp6-rmsnorm` | 0.7189 | −0.0015 | 1.86M | Roughly: a hair better, needs a second seed |
| `cp6-nobias` | 0.7199 | −0.0005 | 1.85M | Yes: within noise |
| `cp6-heads8` | 0.7200 | −0.0004 | 1.86M | No (−0.003): within noise |
| `cp6-alibi` | 0.7208 | +0.0004 | 1.84M | No (−0.005): no gain at all |
| `cp6-gqa2` | 0.7214 | +0.001 | 1.79M | Yes (+0.003): nearly free |
| `cp6-wide` (2 × 180) | 0.7222 | +0.002 | 2.28M | No (+0.020): almost as good with half the depth |
| `cp6-tied` | 0.7233 | +0.003 | **1.33M** | Sign wrong (−0.005), but nearly free: 28% fewer parameters |
| `cp6-heads2` | 0.7255 | +0.005 | 1.86M | Yes (+0.005) |
| `cp6-deep` (8 × 92) | 0.7275 | +0.007 | 1.59M | No (−0.005): worse, and 2× slower |
| `cp6-mqa` | 0.7277 | +0.007 | 1.76M | Yes (+0.010) |
| `cp6-nopos` | 0.7372 | +0.017 | 1.84M | Yes (+0.015) |
| `cp6-postnorm` | **0.7653** | **+0.045** | 1.86M | Direction yes, size no (+0.010): by far the biggest effect |

Speed: the runs went back to back for 50 minutes, so the fanless Mac got hot and tokens/s fell from ~180k to
~120k over the queue (checkpoint 0's lesson). The speed column is not comparable across runs, so it is left out;
quality is compared at equal steps as always. Two speed facts survive the heat: 8 × 92 took 4.0 minutes (twice the
layers run one after another) and 8 heads of 16 used 15% more memory.

What I learned:
- **Three changes each win about 0.008-0.009: RoPE, QK-norm and SwiGLU.** The same size as the whole training
  recipe's smaller wins, and much smaller than its big ones (Muon −0.052): the architecture matters less than
  training did, as predicted.
- **QK-norm was the surprise.** I expected it to matter only for stability at high learning rates, and nothing was
  unstable here. But the recipe *is* a high learning rate (6e-3, Muon 0.02), so keeping the attention scores in a
  fixed range may let attention learn faster, not just more safely.
- **Position matters, and how you give it matters.** No position at all: +0.017 (the causal mask alone isn't
  enough). Learned table and ALiBi: equal. RoPE: −0.009. At 128 tokens, ALiBi's "nearby is more important" bias
  gives nothing a learned table can't.
- **Post-norm is the biggest effect in the checkpoint: +0.045.** At 4 layers. The modern "norm first" choice is not
  a detail.
- **Shape barely matters at this size:** 2 × 180 and 4 × 128 are within 0.002. 8 × 92 lost, but it also has a 25%
  smaller embedding table, so it isn't a clean test.
- **Tied embeddings cost only 0.003 for 28% fewer parameters**, and GQA-2 costs 0.001 for half the key/value cache.
  Both are worth it when size or generation memory matters (checkpoint 8).

**6.2 Second seeds and the combined "v2" model.** The three winners plus RMSNorm get a second seed (seed 2; the
baseline's seed-2 run is checkpoint 5's 0.7217). Then the Llama-style combination: RoPE + RMSNorm + SwiGLU + no
biases + QK-norm, two seeds, and the same with tied embeddings.

Predictions, before running:
- Second seeds: RoPE, QK-norm and SwiGLU stay at −0.007 to −0.010; RMSNorm lands within noise of the baseline.
- `cp6-v2` (Llama style): the gains overlap a bit (RoPE and QK-norm both change attention), so about −0.018:
  **0.702**, not 0.720 − 0.027.
- `cp6-v2-tied`: +0.003 on top of that, 0.705, with 1.32M parameters.

Results:

| Run | Seed 1337 | Seed 2 | Mean | Δ vs baseline 0.721 |
|---|---|---|---|---|
| baseline (GPT-2 style) | 0.7204 | 0.7217 (cp5) | 0.7211 | |
| RoPE | 0.7116 | 0.7108 | 0.7112 | **−0.010** |
| QK-norm | 0.7119 | 0.7124 | 0.7122 | **−0.009** |
| SwiGLU | 0.7129 | 0.7172 | 0.7151 | −0.006 (the seeds disagree by 0.004) |
| RMSNorm | 0.7189 | 0.7200 | 0.7195 | −0.002, about the noise |
| **v2** (RoPE + RMSNorm + SwiGLU + no bias + QK-norm) | **0.6997** | **0.7011** | **0.7004** | **−0.021** |
| **v2 + tied embeddings** (1.32M parameters) | **0.7004** | **0.7022** | **0.7013** | **−0.020** |

- Second seeds: as predicted. RoPE and QK-norm are solid; SwiGLU is real but noisier; RMSNorm is within noise.
- **v2: 0.7004, better than predicted (0.702).** The gains overlap less than I guessed: −0.021 out of a −0.027 sum.
  Below 0.70 for the first time.
- **Tied embeddings are free in v2**: 0.001 worse (inside the noise), with 28% fewer parameters (1.84M → 1.32M).
  Alone they cost 0.003; in v2 nothing. I predicted +0.003.
- The v2 sample keeps its characters through a whole story: "Billy ... the big bird ... became good friends ... And
  they played at the big tree until it was time to go home." Still repeats itself ("a big tree near a big tree").

![every architecture change vs the GPT-2 baseline](docs/media/cp6-architecture.png)

(Chart: `docs/media/cp6_charts.py`.)

Lessons:
- **The modern recipe is a sum of small wins.** No single change beat −0.010; together they make −0.021. Each one
  alone would be easy to dismiss as noise with a worse noise floor.
- **Some "standard" choices matter a lot only in the negative:** post-norm (+0.045) and no position (+0.017) are
  where the big numbers were. The modern defaults mostly avoid mistakes.
- **A third of the model was optional.** Tying the embeddings removes 524k parameters for nothing. At 1.3M, more
  than a third of the model is still the vocabulary table: something to remember when scaling in checkpoint 7.

**Decision:** v2 with tied embeddings is the new default in `train_mlx.py` (RoPE, RMSNorm, SwiGLU, no biases,
QK-norm, tied). 1,316,224 parameters, **0.701 bpb**. Baseline for checkpoint 7. GQA and the depth/width question are
revisited when the model grows (checkpoint 7) and when generation speed matters (checkpoint 8).

## Checkpoint 7: Scaling (2026-12-13)

Model: the checkpoint 6 v2 (RoPE, RMSNorm, SwiGLU, no bias, QK-norm, tied), training recipe from checkpoint 5.

**More data first.** The 5,000-step runs used 25M training tokens, not enough for long runs. `prepare_bpe.py` now
takes a size: `prepare_bpe.py 4096 1000` encodes 1B characters into `data/ts-bpe4096-1000M` (253M tokens, 48 s).
Same merges (learned on the same first 10M characters) and a byte-identical val set, so scores stay comparable.
(Fix on the way: the encoder collected all ids as Python ints, about 9 GB for 253M tokens; it now keeps uint16 arrays
per 10M-character chunk.)

**The sizes** (heads of 64 from 192 wide; measured over 80 steps, fp32, cool Mac):

| Name | Layers × width × heads | Parameters | Tokens/s | 5,000 steps |
|---|---|---|---|---|
| 1.3M | 4 × 128 × 4 | 1,316,224 | 176k | 2 min |
| 3.4M | 6 × 192 × 3 | 3,443,904 | 81k | 4 min |
| 7.4M | 8 × 256 × 4 | 7,378,176 | 45k | 8 min |
| 11M | 8 × 320 × 5 | 11,168,064 | 29k | 12 min |
| 19M | 10 × 384 × 6 | 19,276,928 | 20k | 17 min |
| 31M | 12 × 448 × 7 | 30,835,136 | 12k | 28 min |

(40M, 12 × 512, ran at 11k tokens/s: about 30 minutes per 20M tokens. Left out; 31M is the top.)

**7.1 Size at a fixed amount of data**: every size for 5,000 steps (20.5M tokens). Same recipe for every size
(Muon 0.02 is meant to carry over between widths; AdamW 6e-3 may be too high for the big ones, a caveat to check if
a point falls off the line).

**7.2 Size at a fixed amount of compute** (IsoFLOP): compute ≈ 6 × parameters × tokens. Budget = the 11M model on
20.5M tokens = 1.37e15 FLOPs. Every size gets that budget: the 1.3M model reads 174M tokens (42,400 steps), the 31M
model only 7.4M (1,810 steps). Chinchilla's rule (about 20 tokens per parameter) says the best size for this budget is
√(1.37e15 / 120) ≈ **3.4M parameters on 68M tokens**.

Predictions, before running:
- 7.1: bigger is better but with shrinking returns, because the big models see far too little data for their size
  (the 31M model gets 0.7 tokens per parameter): 1.3M 0.70 · 3.4M 0.64 · 7.4M 0.60 · 11M 0.59 · 19M 0.58 · 31M 0.58.
  On log-log axes: straight for the small ones, then bending flat.
- 7.2: a U-shape. Best at 3.4M or 7.4M (10-30 tokens per parameter, near Chinchilla), around 0.60. The 1.3M model
  is too small even with 174M tokens (~0.66) and the 31M model too undertrained (~0.66).
- Samples: characters keep their names for a whole story from about 7M parameters.

Results. (Runs paused once at 04:15 to let the Mac cool; the queue had slowed to 3.4k tokens/s from heat. The
half-started iso-19M was deleted, and iso-19M was skipped: the U is clear without it. `train_mlx.py` now prints
`step 3785/7570 (50%, ~6 min left)` so a queue can be watched live.)

**7.1 Same data (20.5M tokens each):**

| Size | bpb | Δ vs previous | Minutes (hot Mac) |
|---|---|---|---|
| 1.3M | 0.6987 | | 2.0 |
| 3.4M | 0.6442 | −0.055 | 4.9 |
| 7.4M | 0.6146 | −0.030 | 9.9 |
| 11M | 0.6034 | −0.011 | 16.3 |
| 19M | 0.5901 | −0.013 | 28.7 |
| 31M | **0.5808** | −0.009 | 57.3 |

Predictions (0.70 / 0.64 / 0.60 / 0.59 / 0.58 / 0.58): right to within 0.015 everywhere; the middle sizes were a
little worse than guessed. On log-log axes the points bend: the first doubling is worth −0.055, the last −0.009. A
straight power-law fit gives bpb ∝ params^−0.058, but it overshoots both ends. The bend is the data limit: every model
here reads the same 20.5M tokens, so the big ones are starved (31M: 0.66 tokens per parameter).

**7.2 Same compute (1.37e15 FLOPs each):**

| Size | Tokens | Tokens per parameter | bpb |
|---|---|---|---|
| 1.3M | 174M | 132 | 0.6292 |
| 3.4M | 66M | 19 | **0.5935** |
| 7.4M | 31M | 4.2 | **0.5924** |
| 11M | 20.5M | 1.8 | 0.6034 |
| 31M | 7.4M | 0.24 | 0.6548 |

A clear U. A parabola through the five points puts the bottom at **5.2M parameters, about 8.5 tokens per parameter**.
Chinchilla's 20 (3.4M) is on the flat floor, and so is 4 (7.4M): at this budget anything from 3.4M to 7.4M is equally
good, and 31M is 0.06 worse for the same compute. Prediction ("best at 3.4M or 7.4M, about 0.60"): right, slightly
better scores than guessed.

**Coherence by size** (the first sample of each, prompt "Once upon a time"):
- 1.3M: names hold, grammar slips ("She went to his friend", "scared ofDara"), plot jumps.
- 3.4M: one character, simple plot, but logic slips ("found some sweet honey for Timmy" said of Timmy himself).
- 11M: the first sample with a second named character used correctly through a dialogue ("Sally the squirrel ...
  that's not a fruit. It's not for eating."), and a cause → feeling → next try.
- 31M: a complete story with a beginning, a party, an ending and a (slightly odd) moral, then `<|endoftext|>`.
My prediction (names consistent from 7M) was too late for names, which hold at every size within one story. What
changes with size is *logic*: who does what to whom, and whether the story goes somewhere. That turns on around 11M.

![same data, more parameters](docs/media/cp7-scaling.png)
![same compute, different sizes](docs/media/cp7-isoflop.png)

(Charts: `docs/media/cp7_charts.py`.)

Lessons:
- **Scaling laws show up on a laptop**, with 2.5 hours of training: a smooth curve for size and a clean U for compute.
- **Our best ratio is lower than Chinchilla's**, about 8.5 tokens per parameter instead of 20. One budget and five
  points, so this is a hint, not a law. Possible reason: Muon and WSD may let bigger models learn faster per token.
- **More data still helps tiny models a lot**: the 1.3M model went from 0.699 (20.5M tokens) to 0.629 (174M tokens).
  It is just a worse use of compute than a bigger model.
- **The fanless Mac sets the budget.** A 31M model takes an hour per 20M tokens when hot. Beyond ~30M, training here
  means hours per run.

**Decision:** for checkpoint 8 the main model is the 31M `cp7-size-31M` (0.581, the best), with `cp7-size-3.4M` as a
draft model for speculative decoding. For a fixed compute budget, size models for roughly 5-20 tokens per parameter.

## Checkpoint 8: Inference and generation (2026-12-13)

Code: `model_mlx.py` (the model, now shared by training and generation, with a KV cache), `generate.py` (a usable
generator: sampling options, quantization, batches), `inference_lab.py` (one command per experiment, results in
`experiments/cp8/`). Commits `7c0433c` and the next one.

Checks before any experiment:
- **The refactor changed nothing:** the saved `cp6-v2-tied` weights, loaded into `model_mlx.py`, score **0.7004** on
  the whole val set, exactly their `final.json`. Training still runs (100-step smoke test).
- **The KV cache gives the same answer:** on the CPU, logits with and without the cache match to 0.00001. On the GPU
  they differ by up to 0.014 (logits are ~18 in size, top token identical): the GPU uses a different kernel for a
  single new token. Noted, not a bug.
- **Speculative decoding is exact:** with a model drafting for itself, every guess is accepted and the text is
  identical to plain greedy generation. This caught a bug first (52% acceptance): when all k guesses were accepted,
  the draft model never read its own last guess, so its cache was one token short.
- First taste: the 31M model writes ~514 tokens/s with the cache, ~331 without, at 150 tokens.

Models: main **31M** (`cp7-size-31M`, 0.581); draft **3.4M** (`cp7-iso-3.4M`, 0.594, the better 3.4M); judge for
sampling **19M** (`cp7-size-19M`); long-context models from checkpoint 6 (1.3M: RoPE, ALiBi, no position, learned).

Predictions, before running:
- **KV cache:** small win at 64 tokens (~1.3×, because at this size each step is mostly fixed overhead, not math),
  growing with length to ~10× at 2,048 tokens for 31M (without the cache, step n re-reads n tokens). The 1.3M model
  gains less (~3×). Cache memory at 2,048 tokens for 31M: 2 × 12 layers × 2,052 × 448 × 4 bytes = 88 MB.
- **Sampling:** greedy repeats itself most (~30% of 4-grams repeated) and the judge likes it best (lowest bpb);
  temperature 1.2 is the most diverse and the judge likes it least; top-p 0.9 and min-p 0.1 land between, near
  temperature 0.8. A repetition penalty of 1.3 cuts repetition sharply and costs a little judge score.
- **Quantization:** bf16 within 0.001; int8 +0.002; int4 +0.02 on 31M and worse (+0.04) on the small models. Size
  shrinks less than 8× because the SwiGLU output layer (1,200 or 344 inputs) doesn't split into MLX's groups of 64
  and stays full precision. Speed: at most ~1.3× faster, since these models are overhead-bound, not memory-bound.
- **Speculative decoding:** acceptance ~65% at k = 4, but little or no speedup (≤ 1.2×, maybe slower): at batch 1 on
  the Mac, the 3.4M draft costs nearly as much per token as the 31M target, because both are dominated by per-step
  overhead.
- **Batching:** total tokens/s grows almost linearly up to 16 stories (each step costs about the same), about 10× at
  32; the time per step barely grows.
- **Longer than training (128):** RoPE falls apart past 128 (> 1.0 bpb at 512-1,024); ALiBi holds steady (its
  distance penalty doesn't care about length); no position information degrades slowly; learned positions can't
  even try (only 128 rows).

**Incident: the first experiment queue froze the Mac.** The six experiments were started as one 30-40 minute queue
with no memory limits. During the first one (KV cache speed, up to 2,048 tokens on 31M) memory and CPU hit 100% and
the Mac froze; the terminal had to be force-quit. No results were saved.

Cause, confirmed with a capped 30-second test: MLX keeps freed GPU buffers for reuse, by default up to its memory limit
(1.5× the GPU's recommended working set, more than all 16 GB). Generation needs a new buffer size every step (the
text and the cache grow by one token), so the reuse pile grows with the square of the length: 0.02 → 0.08 → 0.17 →
0.30 GB at 64/128/192/256 tokens, about 19 GB by 2,048. Training never did this: every step has the same shapes.

Fix (in `generate.py`, used by everything that generates): `mx.set_memory_limit(3 GB)`, `mx.set_cache_limit(0.5 GB)`,
and our own check that stops the run above 3 GB (MLX's limit is only a guideline). With the limits the reuse pile
stops at 0.50 GB and working memory stays at 0.12-0.23 GB. The experiments were also shrunk (at most 512 tokens),
clear the cache between parts, and now run one at a time at background priority (`taskpolicy -b`).
Lesson: **a script that only reads a model can still eat the machine.** Cap memory first, then measure.

**Results so far** (run one at a time with the memory caps, at background priority via `taskpolicy -b`; that puts
Python on the efficiency cores, so speeds are ~3× lower than before and only ratios count):

KV cache (`experiments/cp8/cache.json`): 31M: 1.5× / 1.8× / 2.6× faster than recomputing at 64 / 256 / 512 tokens
(cache 2.9 / 11 / 22 MB). 1.3M: 1.4× / 1.3× / 2.3× (noisy). Prediction (~1.3× at 64, growing): right; the 2,048-token
point was dropped for safety.

Sampling (`sampling.json`, 20 stories × 124 tokens from 31M, judged by 19M): greedy wrote the same story 20 times and
looped inside it (repetition 13.6%), yet the judge liked it best (0.223 bpb). **min-p 0.1 is the best balance**
(distinct-2 0.628, repetition 0.7%, judge 0.311, vs temperature 0.8: 0.641 / 1.6% / 0.349). Temperature 1.2 falls
apart (judge 1.068). A repetition penalty of 1.3 removes repetition entirely but nearly doubles the judge's bpb.
Predictions: greedy most repetitive and best-judged right (13.6%, not ~30%); repetition penalty "costs a little" wrong.

Quantization (`quantize.json`, whole val set): bf16 and int8 are free (+0.0001 for every model). int4: **31M +0.003**,
3.4M +0.013, 1.3M +0.016: bigger models tolerate 4 bits better. Only 79% of the 31M model is quantized (the SwiGLU
output layers have 1,200 inputs, not divisible into MLX's groups of 64), so int4 is 41 MB instead of ~18 MB. int4 made
31M generate 1.8× faster (269 vs 151 tok/s), so at batch 1 that model is partly memory-bound; the small models didn't
speed up. Predictions: bf16/int8 right; int4 cost smaller than predicted (+0.02); speed "≤ 1.3×" wrong for 31M.

Not run yet: speculative decoding, batching, long context.

**Paper.** `paper/main.tex` (arXiv-style write-up of checkpoints 0-8, rendered with tectonic to `paper/main.pdf`),
figures redrawn in print style by `paper/figures.py`.

**The last three experiments** (same caps, background priority, one at a time; memory stayed at 62-63% free):

Speculative decoding (`speculative.json`; 3.4M drafts, 31M checks, greedy, 200 tokens): every run produced text
identical to the 31M model alone. Acceptance 84% / 75% / 68% / 64% / 53% / 47% at k = 1 / 2 / 3 / 4 / 6 / 8; speedup
0.93 / 1.05 / 1.07 / **1.19** / 1.06 / 0.82×. The draft is only 2.5× faster than the target at batch 1 (432 vs 174
tok/s): both are mostly per-step overhead, so guessing four tokens costs more than half a target step. Prediction
(~65% at k = 4, ≤ 1.2× speedup): right on both.

Batching (`batching.json`, 31M, 128 tokens): total 175 / 340 / 493 / 882 / 1,586 tok/s at 1 / 2 / 4 / 8 / 16 stories
(9.1× at 16); each step 5.7 → 10.1 ms; peak memory 136 → 290 MB. Prediction (almost linear to 16): right.

Long context (`context.json`, 1.3M CP6 models trained on 128-token windows, scored on 512-token windows, bpb by
position 0-127 / 128-255 / 256-511): **ALiBi 0.723 / 0.683 / 0.681** — it doesn't just hold, it gets *better*, using
context it never saw in training. RoPE 0.701 / 0.716 / 0.894: fine for one more training length, then breaks. No
position 0.740 / 0.775 / 1.149: worst. Learned positions can't run past 128. Prediction (RoPE breaks, ALiBi holds, no
position degrades slowly): half right; ALiBi improved, and no position degraded fastest, not slowest.

![checkpoint 8: quantization, speculative decoding, long context](docs/media/cp8-inference.png)

(Chart: `docs/media/cp8_charts.py`; paper figures: `paper/figures.py`.)

Lessons:
- **At this size, generation speed is overhead, not arithmetic.** That one fact explains the small KV-cache gain at
  short lengths, the weak speculative decoding, and why batching is nearly free.
- **Quantize big models, not small ones:** int4 cost the 31M model 0.003 and the 1.3M model 0.016. Choose hidden sizes
  that divide into 64 if the model will be quantized.
- **The best position encoding depends on the question:** RoPE won inside the training length (CP6); only ALiBi keeps
  working beyond it.
- **Sampling:** min-p 0.1 is the best default here; greedy loops; repetition penalties are blunt.
- **Cap memory before measuring** (the freeze above).

Not done: exporting v2 to the Hugging Face Llama format / GGUF (QK-norm and our tokenizer have no direct equivalent).
**Checkpoint 8 done.**

## Checkpoint 9: Evaluation beyond bits per byte (2026-12-13)

Code: `eval_lab.py` (commit above). Six models: the GPT-2-style 1.86M (CP6 baseline), and the v2 family at 1.3M,
1.3M with 8.5× more data (`cp7-iso-1.3M`), 3.4M, 11M and 31M.
- **30 fixed story openings**, one story each per model (min-p 0.1, temperature 1.0, ≤ 200 tokens, same seed per
  opening for every model).
  Generated with a sliding 128-token window (no KV cache): the length every model was trained on, and all the
  GPT-2 model's learned position table allows (the first attempt stopped on exactly that).
- **Metrics:** distinct-2, repetition (repeated word 4-grams), and **memorization**: the share of each story's
  8-token and 16-token windows that also appear in the first 100M training tokens, against real validation text as
  the control (TinyStories repeats itself, so some overlap is normal).
- **30 probes**, two answers each, scored by which one the model gives the higher log-probability: tracking colors and
  objects (5), names (6), pronouns (5), counting (4), cause and effect (6), world knowledge (4). Chance is 50%.
- **Judge: Claude (Opus 5.5), in this session**, on a blinded sheet: 10 openings × 6 models = 60 stories, shuffled,
  model names replaced by ids, scored 1-10 on grammar, consistency, creativity and plot (the TinyStories paper's
  rubric). The judge knows what the models are, so blinding is partial: style can give a model away.

Predictions, before running:
- **Judge:** scores rise with size; grammar is high everywhere (7+), consistency and plot separate the models most.
  31M averages about 7, 1.3M about 4.5. The 1.3M model with 8.5× more data lands between 1.3M and 3.4M.
- **Memorization:** generated stories overlap the training text a bit more than real validation text does at 8 tokens
  (stock phrases), and nearly the same at 16 tokens: the models write new stories, not copies.
- **Probes:** world knowledge and pronouns are easy (> 80% for every model); counting is hardest (near chance for
  small models). Overall accuracy rises with size, from ~65% (1.3M) to ~85% (31M).
- **Diversity:** similar across models (same sampling); smaller models repeat themselves a little more.

Results (`experiments/cp9/`):

| Model | Judge avg (± s.e.) | Grammar | Consistency | Creativity | Plot | Probes | 16-gram overlap | Repetition |
|---|---|---|---|---|---|---|---|---|
| GPT-2 style 1.86M | 5.15 ± 0.33 | 7.1 | 3.9 | 4.8 | 4.8 | 77% | 0.8% | 1.3% |
| v2 1.3M | **4.20** ± 0.20 | 6.4 | 2.9 | 3.8 | 3.7 | 77% | 0.9% | 1.5% |
| v2 1.3M, 8.5× data | 4.88 ± 0.30 | 7.1 | 3.7 | 4.5 | 4.2 | 77% | 0.9% | 1.1% |
| v2 3.4M | 4.70 ± 0.35 | 6.8 | 3.8 | 4.1 | 4.1 | 80% | 0.6% | 2.7% |
| v2 11M | 4.95 ± 0.30 | 6.9 | 4.5 | 4.0 | 4.4 | 83% | 0.4% | 1.8% |
| v2 31M | **5.50** ± 0.36 | 7.2 | 4.7 | 4.6 | 5.5 | 83% | 0.8% | 2.9% |
| validation text (control) | | | | | | | **7.3%** | |

- **Judge (Claude, blinded, 10 stories per model):** the 31M model is best (5.5) and the 1.3M v2 model worst (4.2), about
  4 standard errors apart. Everything in between is within noise at n = 10. Grammar is similar everywhere (6.4-7.2);
  **consistency and plot separate the models** (consistency 2.9 → 4.7, plot 3.7 → 5.5). The most common failure at
  every size is identity drift: characters change names mid-story (Sam → Ben → Tom), a turtle becomes a rabbit or "a
  small bird", and objects change color (a red balloon becomes blue, yellow and purple).
- **More data helps the tiny model:** the 1.3M model read 8.5× more text scores 4.88 vs 4.20, matching its bpb gain
  (0.699 → 0.629).
- **The GPT-2-style 1.86M model judged 5.15**, above v2 3.4M and level with 11M, despite a worse bpb (0.720). Within
  noise at n = 10, but a reminder that bpb and judged quality are not the same thing.
- **No copying:** only 0.4-0.9% of the stories' 16-token windows appear in the first 100M training tokens, against 7.3%
  for real validation stories (TinyStories reuses stock passages; the models remix rather than copy). At 8 tokens the
  generated text (32-35%) is close to validation text (36%): stock phrases, not memorized stories.
- **Probes:** 77% → 83% with size. Pronouns were easy for everyone (5/5), cause and effect nearly so (5-6/6); **tracking
  two objects at once was hardest** (2-4/5): "Lily had a red ball and Tom had a blue kite... The ball was" is right only
  half the time even at 31M. 30 two-choice questions is coarse: one question is 3.3 points.
- Diversity is similar across models (distinct-2 0.65-0.69); repetition is low everywhere (1-3%).

Predictions: judge rises with size, consistency and plot separate the models — right. 31M about 7 — wrong (5.5; the
judge was harsher than I expected). 1.3M with more data "between 1.3M and 3.4M" — it landed level with 3.4M.
Memorization "a bit more than validation text" — wrong in the good direction: less. Probes rise with size — right;
counting hardest — wrong (object tracking was). Smaller models repeat more — wrong (31M repeats most, in longer stories).

Lessons:
- **bpb ranks models well at the extremes but not in the middle.** A 0.12 bpb gap (1.3M → 31M) is a clear quality
  gap; 0.02-0.05 gaps are invisible to a 10-story judge.
- **Consistency is the bottleneck at this scale**, not grammar: the models write fluent sentences about characters
  they forget.
- **A memorization check needs a control.** 7% raw overlap sounds like copying until real held-out text scores 7.3%.
- Caveat: one judge (Claude), partial blinding, 10 stories per model. The scores and per-story notes are in
  `judge_scores.json`; the sheet the judge saw is `judge_sheet.md`.

**Checkpoint 9 done.**

## Checkpoint 10: Ship it (2026-12-13)

(Renumbered: the plan's optional instruction-tuning checkpoint was skipped, so "ship and write up" is checkpoint 10.)

- **`serve.py`**: a local story page in ~75 lines of standard-library Python. Loads a model once, listens on
  127.0.0.1 only, and generates with min-p 0.1 through `generate.py` (so the memory caps apply). First version used a
  threaded server and failed with "There is no Stream(cpu, 1) in current thread": MLX runs on the thread that loaded
  the model. A single-threaded server fixes it, and also means one story at a time. Tested: the 31M model writes
  ~100 tokens/s at background priority.
- **The write-up**: the paper (`paper/main.pdf`, "Predict, Then Measure"), the explainer and slide deck from earlier,
  and a blog post (`docs/blog.md`).
- Not done: publishing to the Hugging Face Hub (outward-facing; only if wanted), and Llama/GGUF export (QK-norm and
  our tokenizer have no direct equivalent).

**Checkpoint 10 done. The plan is complete.**
