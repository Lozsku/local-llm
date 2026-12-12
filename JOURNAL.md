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
