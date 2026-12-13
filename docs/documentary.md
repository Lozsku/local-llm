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
| 2026-12-12 | Our own BPE tokenizer: the 35-character token | `76f367d` |
| 2026-12-12 | Split into words first; our 50 lines match Hugging Face's tokenizer | `a538115` |
| 2026-12-12 | Vocabulary size: 1.26 → 0.80 bits per byte, bigger keeps winning | `0dfad41` |
| 2026-12-12 | Checkpoint 3: the profiler's false alarm; longer context loses | `ef80435` |
| 2026-12-12 | Checkpoint 4: the same model in MLX learns the same, 1.7× faster | `11ebe03` |
| 2026-12-12 | Checkpoint 5: 24 training experiments; the Muon bug; 0.800 → 0.721 | `b6ab9e8` |
| 2026-12-13 | Checkpoint 6: GPT-2 → Llama style, one part at a time; 0.721 → 0.701 with 28% fewer parameters | `97d1773` |
| 2026-12-13 | Checkpoint 7: scaling to 31M; the compute U; the overheated night | `584749e` |
| 2026-12-13 | Checkpoint 8: making it talk; the frozen Mac; int4, min-p, ALiBi past its length | `965daa0` |
| 2026-12-13 | Checkpoint 9: a blinded judge; fluent sentences, forgetful stories; no copying | `6529804` |
| 2026-12-13 | Checkpoint 10: Tiny Storyteller, word by word; the paper and the blog post | `e319075` |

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

## Chapter 2: Teaching it words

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

**The fix (2.2).** Split the text into words before merging, like GPT-2. Now: `Once |  upon |  a |  time | , |  there`.
Then the homemade tokenizer was raced against the professionals: Hugging Face's (written in Rust) and OpenAI's
tiktoken. Ours produced **the same splits as Hugging Face**, and 415,708 vs 415,695 tokens on a megabyte of text.

**The speed twist.** Our Python encoder beat Hugging Face's Rust one (16 vs 5 MB/s). Not because Python is fast:
TinyStories uses only 4,632 different words per megabyte, so after the first few stories every word is already in a
lookup table. The data's simplicity made the slow language fast.

**The big experiment (2.4).** The same tiny model, the same 5,000 steps, only the tokenizer changes: characters, then
vocabularies of 512 up to 8,192 tokens. To compare them fairly a new ruler was needed: **bits per byte**, the cost of
the text itself, graded on the whole validation set. (Loss per token is useless here: it went *up* as the models got
*better*, because each token carries more text.)

**The surprise.** Bigger kept winning: 1.26 → 0.80 bits per byte, 37% better, just from the tokenizer. The prediction
was that 2,048 would be the sweet spot. Wrong. Even when 72% of the model is vocabulary, it still wins.

**The detective moment.** Was it only because bigger tokens let the model read 4× more text? A control: the character
model trained 4× longer, reading exactly the same text. It reached 1.08, still far behind 0.80, and took 2.5× longer.
The real gift of BPE: the same 128-token window holds 4× more of the story.

**Numbers for the screen.** 50 lines of code · our tokenizer = Hugging Face's within 13 tokens in 415,000 ·
1.26 → 0.80 bits per byte · loss per token went up while the model got better · 4× the training on characters
still loses.

**Visuals.**
- [`media/cp2-vocab-size.png`](media/cp2-vocab-size.png): six lines, one per tokenizer, stacked in order of vocabulary size
- [`../assets/tokenization.png`](../assets/tokenization.png): one sentence as characters, subwords and words

**Same prompt, same 5,000 steps, characters:**
```
Once upon a time, there was a little boy named Tim. Tim lived in a small cat named Max. Tim loved to play in the
water. Tom wanted to see the ball into a small house with him.
```

**BPE, 8,192 tokens:**
```
Once upon a time, there was a little bunny. The bunny loved to fly and play all day. One day, the bunny saw a big,
red ball. The bunny wanted to play with the ball, so he tried and tried again.
```

**Visual idea.** Animate the merges: letters sliding together into `th`, `the `, `there was a `, as a Manim scene.

---

## Chapter 3: Feeding the machine

**The hook.** The GPU can only learn as fast as it gets data. Is anything slowing it down? And how much of a story
should the model see at once?

**The false alarm.** Python's profiler pointed straight at the data loader: 16.6 seconds inside `get_batch`. Case
closed? No. Almost all of it was one line, the copy to the GPU, and that's simply where the CPU *waits* for the GPU
to finish its queue. Timed on its own, loading a batch takes 0.5 ms of a 36 ms step: 1.5%. A 15× faster loader was
written, measured, and thrown away, because it would save 0.4%.

**The surprise.** Giving the model more context made it *worse*. With the same number of tokens per step, windows of
128, 256, 512 and 1,024 tokens: every step up lost, and 1,024 was 55% slower and used 3× the memory.

**The detective moment.** Was long context bad, or was something else hiding behind it? Keeping tokens per step
fixed meant 32 windows became 4. A control run with short windows *and* only 8 of them did far worse (0.96). The
culprit was the batch: four stories per update isn't enough variety. Context wasn't harmful; it just wasn't worth
what it cost.

**Numbers for the screen.** profiler blamed loading: 16.6 s · really: 1.5% · context 128 → 1,024: 0.82 → 0.89 bits per
byte · 55% slower · 3× memory.

**Visuals.**
- [`media/cp3-context-length.png`](media/cp3-context-length.png): four lines, the longest window on top (worst)
- Idea: a split screen of a profiler table with the "guilty" line highlighted, then the stopwatch on the real cost

---

## Chapter 4: Two engines

**The hook.** The same model can be written in different frameworks. PyTorch is what the world uses; MLX is Apple's
own, built for this chip. Same math: do they really give the same model, and which is faster?

**What happened.** The whole model and training loop were rewritten in MLX: about 230 lines, side by side with the
PyTorch version. MLX works differently: it's lazy (it writes down the work and runs it only when asked) and it can
compile a whole training step into one program for the GPU.

**The gotcha.** Reading MLX's documentation turned up a trap: its AdamW optimizer skips "bias correction" by default,
which PyTorch always does. One flag, and without it the two models would have learned differently from step one.

**The result.** Four runs, two per framework: the loss curves lie on top of each other, and the final scores agree
within 0.002. Then the race: three model sizes, six settings. MLX: **1.7× faster at every size**. With 16-bit math,
up to 2.4×. PyTorch's own compiler barely helped (1.1×).

**The bonus.** Turning dropout off (needed for a fair comparison, because MLX's attention has no dropout) made the
model better: 0.822 → 0.800. When every sentence is read once, there's nothing to memorize, so dropout just slows learning.

**Numbers for the screen.** 230 lines · curves within 0.002 · 1.7× faster · 2.4× with bf16 · torch.compile 1.1× ·
dropout off: 0.822 → 0.800.

**Visuals.**
- [`media/cp4-torch-vs-mlx.png`](media/cp4-torch-vs-mlx.png): four curves, two frameworks, one line
- [`media/cp4-speed.png`](media/cp4-speed.png): the race, blue bars (PyTorch) vs amber bars (MLX)
- Idea: the two source files side by side, scrolling together, the same model in two languages

**After checkpoint 4** (BPE 4096, dropout 0, MLX, 2.3 minutes):
```
Once upon a time, there was a little bird named Timmy. Timmy was very excited to fly far away. He wanted to fly,
but he could not.
One day, Timmy saw a big tree. He thought, "Did I can whistle with this big, red ball?" He looked at the ball and
laughed.
```

---

## Chapter 5: Learning how to learn

**The hook.** The model stays exactly the same. Only *how* it is trained changes: how big the steps are, how they
shrink over time, which optimizer takes them. How much can that alone be worth?

**What happened.** 24 runs, each changing one thing: six learning rates, three schedules, three warmups, three
optimizers (AdamW, Lion, and the new Muon), four batch sizes, clipping, weight decay, initialization. A new number
was logged too: the size of the biggest gradient, to catch moments where training lurches.

**The surprise.** The learning rate used since the very first day, 1e-3, was simply too low. Never tested,
just inherited. Six times higher was 0.035 better, and even ten times higher worked: one violent jolt (the gradient
spiked 27× above normal), then it calmed down and won.

**The mystery.** Muon, the optimizer that has been breaking speed records on small GPTs, came out *worst* by far.
Instead of trusting the result, the library's source code was read line by line. Found: MLX mixes weight decay into
the gradient *before* Muon normalizes it, and in a tiny model that decay drowned the real signal. One setting
changed, and Muon went from worst to best.

**The payoff.** All the winners together: 0.800 → 0.721 bits per byte. 10% better, with the same model, the same
data and the same 2.5 minutes.

**Numbers for the screen.** 24 experiments · learning rate 1e-3 → 6e-3 · gradient spike 67 (normal 2.5) ·
Muon 1.16 → 0.748 after the fix · 0.800 → 0.721.

**Visuals.**
- [`media/cp5-experiments.png`](media/cp5-experiments.png): every experiment as a bar, winners in green
- [`media/cp5-lr-sweep.png`](media/cp5-lr-sweep.png): the learning-rate curve, a steep wall and a flat floor
- [`media/cp5-grad-norm.png`](media/cp5-grad-norm.png): the gradient spike at lr 1e-2
- [`media/cp5-optimizers.png`](media/cp5-optimizers.png): old baseline to new recipe
- Idea: the Muon fix as a scene: the source line highlighted, then the curve dropping

**After checkpoint 5** (same tiny model, new recipe, 2.5 minutes):
```
Once upon a time, there was a little bird named Bobo. Bobo loved to fly very high in the sky. He would fly high in
the sky and play.
One day, while Bobo was flying, he saw a big billboard. The billboard was standing in a tree.
```

---

## Chapter 6: Rebuilding the engine

**The hook.** The model so far is a 2019 design, GPT-2. Since then, every big model has quietly swapped its parts:
Llama, Mistral and others use different position tricks, norms and layers. Do those swaps matter for a model this
small, or are they only for giants?

**What happened.** The training recipe was frozen and the model was rebuilt one part at a time: 15 variants, from
how positions are encoded, to which normalization is used, to the shape of the layers. Every switch is one setting in
the training script, so each experiment is a single flag.

**The surprise.** No single modern part was a big win: the best three (RoPE, QK-norm, SwiGLU) each gave about
1%. But together they gave 3%, and pushed the score below 0.70 for the first time. The biggest numbers were on the
*other* side: putting the normalization in the old place cost 6%, and removing position information cost 2%.
Modern defaults are mostly mistakes avoided.

**The bonus.** Sharing one table between the input and the output removed 524,000 parameters, 28% of the model,
and cost nothing.

**Numbers for the screen.** 18 runs · RoPE −0.010 · QK-norm −0.009 · SwiGLU −0.006 · post-norm +0.045 ·
0.721 → 0.701 · 1.86M → 1.32M parameters.

**Visuals.**
- [`media/cp6-architecture.png`](media/cp6-architecture.png): every change as a bar, the combined model at the top
- The explainer page's two architecture slides (`docs/explainer.html`): the flow picture, then GPT-2 vs Llama style
- Idea: one block drawn on screen, each part swapping colour as its experiment result appears

**After checkpoint 6** (1.32M parameters, Llama style):
```
Once upon a time, there was a little bird named Billy. Billy was very hungry. He lived in a big tree near a big tree.
One day, a big bird came to the tree. [...] Billy and the big bird became good friends. They flew high and low, and
the big bird was happy.
```

---

## Chapter 7: Growing up

**The hook.** Big AI labs spend millions finding the "scaling laws": how much better a model gets when it grows, and
how to split a budget between a bigger model and more reading. Can a fanless laptop see the same laws overnight?

**What happened.** The v2 model was grown from 1.3M to 31M parameters, in two experiments. First, every size read the
same 20 million tokens. Second, every size got the *same compute*: the small models read up to 174 million tokens, the
biggest only 7 million.

**The surprise.** It worked like the textbook. Same data: a smooth curve, bigger always better but by less each
time (0.70 → 0.58). Same compute: a clear U. Too small, and the model can't hold what it reads; too big, and it
hasn't read enough. The bottom sat at about 5 million parameters, around 8 tokens per parameter, near DeepMind's
famous "20 tokens per parameter" but a bit lower.

**Behind the scenes.** The overnight queue cooked the Mac. Speed fell from 12,000 to 3,400 tokens per second, the
31M model took an hour, and the queue was paused at 4 a.m. to let the laptop cool. After a rest it ran at full speed
again. The machine sets the budget.

**The stories grow up.** Names hold even in the smallest model. What grows with size is *logic*: around 11M the
stories start having a second character who says the right things, and at 31M a whole story with a beginning, a
middle and an ending.

**Numbers for the screen.** 1.3M → 31M parameters · 0.699 → 0.581 · 31M: 57 minutes, 3,400 tokens/s when hot ·
best size for the budget: ~5M · 8.5 tokens per parameter (Chinchilla: 20).

**Visuals.**
- [`media/cp7-scaling.png`](media/cp7-scaling.png): bigger keeps winning, by less each time
- [`media/cp7-isoflop.png`](media/cp7-isoflop.png): the U at fixed compute, Chinchilla's line on the floor
- Idea: the same prompt answered by 1.3M, 11M and 31M side by side, the logic slips highlighted

**After checkpoint 7** (31M parameters):
```
Once upon a time, there was a little bird named Pippa. Pippa loved to fly high in the sky. [...]
One day, Pippa saw a big party coming. She had an idea. She wanted to decorate her party with all the pretty things
she could find. [...] Everyone was happy and having fun.
```

---

## Chapter 8: Making it talk

**The hook.** Training is half the story. A model is only useful when it writes, fast, and well. How do you make a
31-million-parameter storyteller quick, small and interesting to read, on the same laptop?

**What happened.** A proper text generator was built, with a "memory" of what the model has already read (the KV
cache), ten ways of choosing the next word, models squeezed from 32 bits per number down to 4, a small model guessing
ahead for a big one (speculative decoding), many stories at once, and stories longer than anything the models were
trained on.

**The crisis.** The first benchmark froze the Mac. Memory and CPU hit 100%, and the terminal had to be force-quit.
The cause was hidden in the framework: MLX keeps old GPU memory for reuse, and generation needs a slightly bigger
block for every new word, so the pile grew with the square of the story length, about 19 GB by 2,048 words. A
30-second test with hard caps proved it: with the caps, the pile stops at half a gigabyte. Everything after that ran
one small experiment at a time, at low priority.

**The surprises.**
- Squeezing the 31M model to 4 bits cost almost nothing (+0.003), while the small models lost five times more: big
  models are more robust.
- Greedy decoding (always the most likely word) wrote the same story twenty times, looping inside it, yet a judge model
  rated it the most natural. "Min-p" sampling gave the best balance.
- The small model guessed the big model's next word right 64% of the time, but that only made it 1.19× faster: at
  this size, every step costs the same fixed overhead, big model or small.
- Past its training length, ALiBi didn't just survive, it got *better*, while RoPE, the winner inside the training
  length, broke down.

**Numbers for the screen.** 19 GB → 0.5 GB · 123 MB → 41 MB at 4 bits, +0.003 · 64% of guesses accepted, 1.19× ·
16 stories at once: 9.1× · ALiBi past its length: 0.723 → 0.681.

**Visuals.**
- [`media/cp8-inference.png`](media/cp8-inference.png): quantization by size, speculative decoding, long context
- The paper's Figures 10-11 (`paper/main.pdf`)
- Idea: the frozen-Mac moment as a scene: the memory graph climbing, then the capped run flattening at 0.5 GB

**After checkpoint 8** (31M, min-p 0.1):
```
Once upon a time, there was a big dog named Max. Max had a favorite toy. He was a very flexible dog. He could bend and
twist in many ways. [...] Max said, "I want to play, Lily!" Lily smiled and said, "Okay, Max. Let's play!"
```

---

## Chapter 9: The judge

**The hook.** Every number so far measured how well the model *predicts* text. None of them measured whether its
stories are any good. Can a story be graded fairly, and does the number we've been chasing agree with a reader?

**What happened.** Six models wrote stories from the same 30 openings, with the same randomness for every model. Then
three kinds of test:
- **A judge.** Claude read 60 of the stories on a sheet with the model names hidden and the order shuffled, and scored
  each one from 1 to 10 for grammar, consistency, creativity and plot, with a one-line note, before the answer key
  was opened. This is the method of the TinyStories paper itself.
- **A copying check.** Does the model invent stories, or stitch together pieces of its training text? Every 16-word
  stretch was looked up in 100 million tokens of training data.
- **Thirty quiz questions.** "Lily had a red ball and Tom had a blue kite... The ball was" — red or blue?

**The surprise.** Grammar was nearly the same for every model, around 7 out of 10. What separated them was
*consistency*: the small models write fluent sentences about characters they forget. Sam becomes Ben becomes Tom.
A turtle climbing a hill turns into a rabbit halfway through, and that one was written by the biggest model. A red
balloon turns blue, then yellow, then purple. The 31M model scored 5.5, the 1.3M model 4.2.

**The twist.** The copying check almost told the wrong story. About 1 in 14 of the 16-word stretches in *real*
held-out stories also appear in the training data, because TinyStories reuses stock passages. The models scored
under 1 in 100. Without real stories as a control, the raw number would have looked like copying; with it, the models
are clearly remixing, not reciting.

**Behind the scenes.** The quiz was harder than expected in one specific place: keeping two objects apart. "The ball
was red" is right only about half the time, even for the 31M model. Pronouns, cause and effect and simple world
knowledge were easy for all of them.

**Numbers for the screen.** 60 blinded stories · judge 4.2 → 5.5 out of 10 · consistency 2.9 → 4.7 ·
copying 0.4-0.9% vs 7.3% for real stories · quiz 77% → 83%.

**Visuals.**
- [`media/cp9-evaluation.png`](media/cp9-evaluation.png): grammar, consistency and plot by model; the copying check
  against real stories
- The paper's Figure 12 (`paper/main.pdf`)
- Idea: the judging sheet on screen, a story with its model name hidden, then the reveal; the balloon changing
  colour word by word

**The judge's favourite** (31M, scored 8/8/5/7):
```
Max and his dog went on a trip to the forest. They found the big, red ball. They were happy and played with the big,
red ball. After they played, Max and his dog got hungry. They went to find some food. They saw a big tree with a lot
of red apples. They picked one and shared it.
```

---

## Chapter 10: Shipping it

**The hook.** A model that only lives in a training log isn't finished. The last step is to make it something a person
can sit down and use, and to tell the whole story.

**What happened.** Tiny Storyteller: a small web page, about 75 lines of plain Python, that runs only on the laptop.
You start a story, choose a storyteller size (1.3M, 3.4M or 31M), set the creativity and length, and watch the model
write it word by word as it generates. One switch shades every word by how sure the model was when it picked it:
amber for unsure, coral for a long shot.

**The surprise.** The shading explains the stories. The strange turns, the wrong names and odd objects are mostly coral
words: moments where the model rolled the dice on an unlikely word, and the story followed.

**Behind the scenes.** Two bugs, both caught by looking. The first server crashed on its first story: MLX only runs on
the thread that loaded the model, and the server answered every request on a new thread. And the first screenshot of
the finished page showed every *confident* word in tiny grey capitals: a style name clashed with the page's label
style. Neither would have shown up in a test that only checked the text.

**The write-up.** The project became a paper ("Predict, Then Measure", 21 pages, written without "we" or "I"), a
blog post, a slide deck and an animated explainer page, all built from the same logs.

**Numbers for the screen.** ~75 lines · 3 storytellers · ~100 tokens per second · 10 checkpoints · 100+ runs ·
1.258 → 0.581 bits per byte.

**Visuals.**
- [`media/storyteller.png`](media/storyteller.png): the page mid-story, with the confidence shading on
- Idea: a screen recording of a story being written, then the shading switched on; the coral words lighting up
  where the plot turns

**The last story** (31M, written live in Tiny Storyteller):
```
Once upon a time, there was a little girl named Mia who found a shiny key. She was very happy and excited to find
the key. She walked around her house and searched in her room. [...] They looked and looked, and finally, they found
the key under the bed.
```

---

## Ideas for the film

- **Running thread:** the same prompt, "Once upon a time", shown after every checkpoint, so viewers watch the stories get better.
- **Recurring graphic:** the noise floor as a "fog" band on the charts. Only results outside the fog count.
- **Honest moments:** the wrong predictions, the rewrite, the process slip. They show how real experiments go.
