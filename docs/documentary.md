# Documentary notes

Raw material for a documentary video about this project, one chapter per checkpoint.
[`JOURNAL.md`](../JOURNAL.md) is the lab notebook; this file is the story told from it.

Each chapter has: **the hook** (the question that opens it), **what happened**, **the surprise**, **behind the scenes**
(mistakes and fixes, they make the best scenes), **numbers for the screen**, **visuals** (in [`media/`](media) and
[`../assets/`](../assets)) and **text samples** to show before and after.

## Timeline

| Date | Moment | Commit |
|---|---|---|
| 2026-12-01 | The idea: "build a local LLM on my MacBook Air, end to end" | |
| 2026-12-01 | First plan was fine-tuning existing models; changed to **building one from scratch** | `06ce878` |
| 2026-12-01 | README visuals made with Manim (animated banner, pipeline, architecture, roadmap) | `e83ac9a` |
| 2026-12-12 | Checkpoint 0: first training run, noise floor, heat test | `4dc53f9` |
| 2026-12-12 | Rewrite: 900 lines in 8 files → 300 lines in 4 files, "Karpathy style" | `c068403` |
| 2026-12-12 | Checkpoint 1: TinyStories explored, cleaned, 7 experiments | `d5cc918` |
| 2026-12-12 | Fix: evaluate every run on the same text | `5ea17e4` |
| 2026-12-12 | Noise floor re-measured: 0.017 → 0.003; old results re-graded | `9cb9933` |
| 2026-12-12 | Our own BPE tokenizer: the 35-character token | (this commit) |

---

## Chapter 0: Building the lab

**The hook.** Can you build a language model from nothing on a laptop with no fan?

**What happened.**
- The plan: don't aim for one big model. Change one thing at a time, measure it, write it down.
- The first model is tiny: 826,000 parameters, reading Shakespeare one character at a time.
- Before training it guesses every character equally. Its first loss, 4.24, matches the theory almost exactly:
  ln(65) = 4.17, for 65 possible characters.
- 56 seconds later it writes something that looks like a play.

**The surprise.** The laptop gets slower as it trains. Full speed for 1.7 minutes, then 19% slower by minute 12, and
macOS never reports it. From then on every comparison has to be made at the same number of steps, not the same time.

**Behind the scenes.**
- *A bug caught by a test:* the config file read the learning rate `3e-4` as the **text** "3e-4", not a number.
- *Too complicated to learn from:* the first version was 900 lines across 8 files, with a package, config system,
  logger and tests. Feedback: "keep it as simple as possible, like Karpathy teaches." It was rewritten into 4 files
  and 300 lines that read top to bottom.
- *Three changes at once:* the rewrite accidentally changed three settings, and the loss improved (1.72 → 1.65).
  Nobody can say which change helped. The project's first rule, "change one thing at a time", learned the hard way.
- *Shell trouble:* an experiment loop failed twice because the Mac's shell (zsh) treats variables differently from bash.

**Numbers for the screen.** 826,368 parameters · 56 seconds · loss 4.24 → 1.65 · 160,000 characters per second ·
19% slower after 12 minutes · ±0.001 noise between seeds.

**Visuals.**
- [`../assets/hero.gif`](../assets/hero.gif): animated banner, the model predicting "time" after "Once upon a"
- [`../assets/pipeline.png`](../assets/pipeline.png): the whole project in one picture
- [`media/cp0-thermal.png`](media/cp0-thermal.png): the speed curve dropping as the laptop heats up

**Before training** (random characters):
```
vzhDYqLMfJ
vdfCaN:-wP &yAU:YGdn.,tSzoWDnqyOnmc.G HVyke?YaXMENFd
```

**After 56 seconds:**
```
MARCIUS:
I have that haster one a kind of York with the cloam,
I dancountent of your soul appeacious:
I will broad our city, and more good pasself.

DUKE OF YORK:
O my lies night, 'tis him false you,
```

---

## Chapter 1: What should it read?

**The hook.** Shakespeare is only 1 MB. What happens when the model reads 2.7 million children's stories instead?

**What happened.**
- Before training anything, the data was examined: 2.7M stories, 2.2 billion characters, 228 different characters.
- Cleaning turned curly quotes and dashes into plain ones, and dropped broken stories. Vocabulary: 229 → 94 characters.
- Seven experiments, all with the same tiny model and the same 5,000 steps: three seeds, raw vs clean text, and
  training on only 1M, 5M or 20M characters.
- Predictions were written down **before** the results came in. Two of them were wrong.

**The surprises.**
- **10,285 stories stop mid-sentence**, hidden among normal-length ones, far more than the 33 short ones first noticed.
- **The measurements were wobbling.** Changing only the random seed moved the result by 0.017, 12× more than on
  Shakespeare. Most of the experiments' differences were smaller than that, so they couldn't be trusted.
  The cause: each run was graded on a different random sample of text. Fixed by grading every run on the same text.
- **Memorization, caught on a chart.** With only 1M characters, read 20 times, the training loss keeps falling while
  the validation loss stalls: the model starts memorizing instead of learning.
- **More data didn't help.** The tiny model only ever reads 20M of the 2.2 billion characters. The model is the
  bottleneck, not the data.

**Behind the scenes.**
- *Process slip:* the experiments were started without committing the code or writing predictions first. Asked
  "is the journaling happening correctly?", the honest answer was "partly". It was fixed before the results came in.
- *Proving the fix:* a model with learning rate 0 never changes, so it should get the same score every time. Old
  grading: 4.5778, 4.5777, 4.5778. New grading: 4.5775, 4.5775, 4.5775.
- *Was the wobble real?* With the fix, three new seeds spread by only 0.003 instead of 0.017. Then the old models
  were re-graded on the same text: the conclusions survived. Only the 1M-character model is really worse
  (0.911 vs about 0.874). Six models of the same recipe now define the "fog": anything closer than about 0.007 is noise.

**Numbers for the screen.** 2,717,495 stories · 2.2 billion characters · 229 → 94 characters ·
10,285 broken stories removed · noise 0.017 → 0.003 after fixing the grading · 1M data read 20×: train 0.815 vs val 0.900.

**Visuals.**
- [`media/cp1-data-size.png`](media/cp1-data-size.png): the 1M run's dashed train line pulling away from its val line
- [`media/cp1-noise-floor.png`](media/cp1-noise-floor.png): three runs that differ only by seed, ending at different losses
- [`media/cp1-noise-floor-fixed.png`](media/cp1-noise-floor-fixed.png): the same after fixing the grading, the lines end together

**Before training:**
```
Once upon a timewA5-"(	=enip;iP6d\&Sj:0nryHO5=zRa1wwY(.+|%\< @l8i)AgqTwna350=#$U'PO3%,Jw(]=7)
```

**After 2.4 minutes:**
```
Once upon a time, there was a little boy named Tim. Tim lived in a small house with his mom. Tim and Spot
loved to run and have something that they had been when they dreamed to join the car. They were all happy
and happy that it was so big and had been side better.
<|endoftext|>
```

---

## Chapter 2: Teaching it words (in progress)

**The hook.** The model reads one character at a time. Could it read in bigger pieces, the way we read words?

**What happened (2.1).** A BPE tokenizer written from scratch in about 50 lines. It starts with single bytes and keeps
gluing together the most common neighbouring pair: `e` + ` ` → `e `, `t` + `h` → `th`, then `the `, ` and `...

**The surprise.** On TinyStories it doesn't stop at words. After only 256 merges its longest token is a whole phrase,
35 characters long: `.\n<|endoftext|>\nOnce upon a time, `. The stories are so alike that "end of one story,
start of the next" becomes a single token.

**The flaw.** It glues across word boundaries:
```
Once upon a tim | e,  | there was a  | little  | g | ir | l  | named  | Lil | y | .
```
"time" gets cut in half. This is why real tokenizers (GPT-2) split text into words first.

**Numbers for the screen.** 50 lines of code · 17 seconds to learn · 256 merges · 2.43 characters per token ·
one token = 35 characters.

**Visual idea.** Animate the merges: letters sliding together into `th`, `the `, `there was a `, as a Manim scene.

---

## Ideas for the film

- **Running thread:** the same prompt, "Once upon a time", shown after every checkpoint, so viewers watch the stories get better.
- **Recurring graphic:** the noise floor as a "fog" band on the charts. Only results outside the fog count.
- **Honest moments:** the wrong predictions, the rewrite, the process slip. They show how real experiments go.
