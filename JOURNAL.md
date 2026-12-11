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

**The fanless Air slows down when it gets hot.** In a 12-minute run (`config/thermal.py`):
full speed (~160k tokens/s) for the first 1.7 minutes, then steadily slower, down 19% (~129k) at 12.7 minutes.
- Lesson 1: compare speed with short runs and let the Mac cool down in between.
- Lesson 2: compare quality at the same number of steps, not the same amount of time.

**The very first steps are ~3× slower** while the GPU compiles its kernels. Ignore the first measurement.

**Simplified the code (Karpathy style).** The first version had a package, YAML configs, a logger class and tests:
about 900 lines in 8 files. Now it's 4 files and about 300 lines, with settings at the top of `train.py`.
The new version got a lower val loss (1.65 vs 1.72) with the same model. It changed three things at once
(AdamW's default beta2, weight decay on every parameter, random evaluation batches), so I can't say which one helped.
Exactly what rule 1 warns about.
