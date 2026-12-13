# Predict, Then Measure: What I Learned Building a Language Model From Scratch on a MacBook Air

*A 31-million-parameter storyteller, more than 100 experiments, and a written prediction before every one of them.*

---

Most of what I knew about training language models came from reading papers about experiments I could never run.
So I set myself a different challenge: build a GPT from scratch on a MacBook Air (M5, 16 GB, no fan), and **measure**
the modern recipe instead of taking it on faith. One change at a time. The same evaluation for every run. And one
rule that turned out to matter more than any other:

> **Before every experiment, write down what you expect to happen, and commit it to git before you press run.**

That rule made it impossible to quietly revise what I "knew all along". It also turned out to be the most
interesting part of the project. My predictions were right about half the time, and the misses all had the same
shape.

Here is the whole journey in one table.

| Step | What changed | Bits per byte |
|---|---|---|
| Start | A character-level GPT-2-style model, 0.83M parameters | 1.258 |
| Tokenizer | My own byte-pair encoding, 4,096 tokens | 0.822 |
| Framework | Same model in Apple's MLX (1.7× faster), dropout off | 0.800 |
| Training recipe | Higher learning rate, WSD schedule, Muon optimizer, no weight decay | 0.721 |
| Architecture | Llama-style block, 28% fewer parameters | 0.701 |
| Scale | The same design at 31M parameters | 0.581 |

## The one number

Everything is scored in **bits per byte** on the full TinyStories validation set (22 million characters). Think of it
as: how many yes/no questions does the model need to guess each next letter? A plain text file uses 8. My first model
needed 1.26. The final one needs 0.58.

Why not just "loss"? Because loss per token can't compare tokenizers. When I made the vocabulary bigger, the loss
per token went *up* (from 0.87 to 2.25) while the model got clearly better: each token simply carried more text.
Bits per byte fixes that.

## Step 0: measure the noise before anything else

Before testing a single idea I trained the same model with different random seeds. Changing only the seed moved the
score by about 0.001. Later, on TinyStories, the spread jumped to 0.017, twelve times bigger, and I almost started
chasing ghosts. The cause wasn't training at all: every run was being graded on a different random 0.9% of the
validation text. Grading every run on the same text brought the noise down to 0.003.

**Lesson: the grader can be noisier than the model.** Measure your noise floor first, or you'll "discover" things
that are just dice rolls.

The other early lesson came from the laptop itself. With no fan, it runs at full speed for about 1.7 minutes and then
throttles, ending 19% slower. So every comparison uses the same number of *steps*, never the same wall-clock time.

## The tokenizer: 50 lines that beat Rust (sometimes)

I wrote a byte-pair-encoding tokenizer from scratch. Two surprises:

- Without splitting text into words first, the merges happily cross word boundaries. The longest token it learned
  was a 35-character string: `.\n<|endoftext|>\nOnce upon a time, `. Adding GPT-2's split pattern fixed that and,
  surprisingly, cost almost no compression.
- My pure-Python encoder ran faster than Hugging Face's Rust tokenizer on a single stream (16 vs 4.9 MB/s). Not because
  Python is fast: TinyStories has so few distinct words that, with a cache, encoding is mostly a dictionary lookup.

Then the vocabulary sweep. I predicted 2,048 tokens would be best. Wrong: bigger kept winning, all the way to 8,192.
A control run settled whether that was just "more text per step": a character model trained 4× longer, on exactly
the same amount of text, closed only 39% of the gap.

## Profilers lie (politely)

A profiler blamed the data loader for 16.6 seconds of a run. Timed on its own, loading a batch took 0.5 ms out of a
36 ms step: 1.5%. With a GPU, Python attributes time to wherever the CPU has to *wait*, not to what is slow.

And longer context windows lost every time, which I didn't expect. The control run explained it: with a fixed budget
of tokens per step, long windows mean few windows, and the small batch is what hurt.

## The training recipe was worth more than the architecture

This was the biggest surprise. With the model frozen, changing only *how* it trains took the score from 0.800 to
0.721, a 10% improvement in the same 2.5 minutes.

![Every training experiment against the baseline](media/cp5-experiments.png)

- **The learning rate I'd used since day one was simply too low.** Never tested, just inherited. Six times higher was
  0.035 better, and anything from 3e-3 to 1e-2 worked.
- **The WSD schedule** (warm up, hold, then decay at the end) beat cosine by 0.030. I predicted a tie.
- **Weight decay hurt.** I predicted no effect.

### The Muon mystery

Muon, an optimizer that has been setting speed records on small GPTs, came out *worst* of everything: 1.16 bits per
byte. Instead of trusting the result, I read the library's source. MLX's Muon adds weight decay to the gradient
*before* it orthogonalizes the update. Orthogonalization throws away the size of the update and keeps only its
direction, so in a tiny model the update became mostly "shrink the weights". One setting changed, and Muon went from
worst to best: 0.748, the biggest single win of the whole project.

**Lesson: when a famous method fails, suspect your setup before the method.**

## Rebuilding the engine: GPT-2 → Llama

With the training recipe frozen, I swapped one component at a time. RoPE, QK-norm and SwiGLU each gave about 1%.
Together, the Llama-style block reached 0.700, below 0.70 for the first time.

![Every architecture change against the GPT-2 baseline](media/cp6-architecture.png)

The biggest numbers, though, were on the *other* side. Putting the normalization after each sublayer (the original
2017 design) cost 6%, by far the largest effect. Removing position information cost 2%. **The modern defaults mostly
avoid mistakes.** And tying the input and output embeddings removed 28% of the parameters for free.

## Scaling laws, on a laptop

I grew the model from 1.3M to 31M parameters in two experiments.

With the same data for every size, bigger kept winning, but by less each time: 0.699 → 0.581. With the same
*compute* for every size, a clean U-shape appeared: too small and the model can't hold what it reads; too big and it
hasn't read enough.

![Fixed compute: too small or too big both lose](media/cp7-isoflop.png)

The bottom sat around 5 million parameters, about **8.5 tokens per parameter**, near DeepMind's famous "20 tokens per
parameter" but lower. One budget and five points, so I read it as a hint, not a law.

The overnight runs also cooked the Mac: throughput fell from 12,000 to 3,400 tokens per second, and the 31M model took
an hour. I paused the queue at 4 a.m. to let the laptop cool down.

## Making it talk, and freezing my Mac

The first inference benchmark froze the whole machine. The cause was hidden in the framework: MLX keeps freed GPU
memory for reuse, and generation needs a slightly bigger block for every new word, so that pile grows with the square
of the story length, about 19 GB by 2,048 words. A 30-second test with hard limits proved it. With the limits, the
pile stops at half a gigabyte. Everything after that ran one small experiment at a time.

**Lesson: a script that only *reads* a model can still eat the machine.**

Once it was safe:

- **4-bit quantization** cost the 31M model almost nothing (+0.003 bits per byte) and made it generate 1.8× faster.
  The small models lost five times more. Big models shrug off compression.
- **Greedy decoding** wrote the same story twenty times and looped inside it, yet a judge model rated it the most
  "natural". **Min-p sampling** gave the best balance of variety and fluency.
- **Speculative decoding** (a small model guesses, the big one checks) was right 64% of the time but only 1.19×
  faster. At this size every step is mostly fixed overhead, so the small model isn't much cheaper than the big one.
- **Past its training length, ALiBi got *better*,** while RoPE, the winner inside the training length, broke down.

![Quantization, speculative decoding and long context](media/cp8-inference.png)

## Is it actually any good?

Bits per byte is a likelihood, not a story. So I asked a judge: Claude read 60 stories from six models, with the model
names hidden and the order shuffled, and scored each one for grammar, consistency, creativity and plot.

| Model | Judge score (of 10) | Bits per byte |
|---|---|---|
| 1.3M | 4.2 | 0.699 |
| 1.3M, 8.5× more data | 4.9 | 0.629 |
| 3.4M | 4.7 | 0.644 |
| 11M | 5.0 | 0.603 |
| 31M | 5.5 | 0.581 |

Grammar was similar everywhere. What separated the models was **consistency**: the small ones write fluent sentences
about characters they forget. Sam becomes Ben becomes Tom; a turtle turns into a rabbit; a red balloon turns blue,
yellow and purple. The models also don't copy their training data: only 0.4-0.9% of their 16-token stretches appear in
the training text, against 7.3% for real held-out stories.

Here is the 31M model, unedited:

> Once upon a time, there was a big dog named Max. Max had a favorite toy. He was a very flexible dog. He could bend
> and twist in many ways. [...] Max said, "I want to play, Lily!" Lily smiled and said, "Okay, Max. Let's play!"

## How good were my predictions?

About half right. The misses all had the same shape: **I kept predicting that something wouldn't matter, and it
did.** Weight decay, the learning-rate schedule, QK-norm, the repetition penalty's cost, MLX's speed advantage at
larger sizes. Once the noise floor was small enough to see differences of 0.005, a lot of "details" turned out to be
real.

The predictions I got right were mostly about measurement itself (the noise, the frameworks agreeing) and about
directions rather than sizes.

## What I'd tell someone starting out

1. **Write the prediction first.** It's the cheapest way to find out what you actually believe.
2. **Measure the noise floor before you compare anything.**
3. **Test the settings you inherited.** My worst setting was one I never chose.
4. **Read the source when a famous method fails.**
5. **Cap memory before you measure speed.**
6. **One change at a time, always.** Every time I was tempted to change two things, the journal later showed why not.

Everything (code, logs, the journal and a paper-style write-up) is in the repository.

*Model: 31M parameters, trained in about an hour on a fanless MacBook Air. Data: TinyStories (Eldan & Li, 2023).
Tools: Python, MLX, PyTorch.*
