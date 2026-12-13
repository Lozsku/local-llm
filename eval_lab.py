"""
Checkpoint 9: evaluation beyond bits per byte. Each command writes experiments/cp9/<name>.json (or .md).

    uv run eval_lab.py stories      # every model writes a story for each of 30 fixed openings
    uv run eval_lab.py metrics      # diversity, repetition, and how much of each story copies the training text
    uv run eval_lab.py probes       # 30 two-choice questions: colors, names, pronouns, counting, cause and effect
    uv run eval_lab.py sheet        # a blinded judging sheet (shuffled, model names hidden) for a human/LLM judge
    uv run eval_lab.py unblind      # join experiments/cp9/judge_scores.json with the hidden key

Uses generate.py, so the same memory caps apply (3 GB, reuse cache 0.5 GB). Run one command at a time.
"""
import os
import sys
import json
import random
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from generate import load, generate, check_memory

MODELS = {
    'GPT-2 style 1.86M': 'experiments/cp6-baseline',
    'v2 1.3M': 'experiments/cp7-size-1.3M',
    'v2 1.3M, 8.5x data': 'experiments/cp7-iso-1.3M',
    'v2 3.4M': 'experiments/cp7-size-3.4M',
    'v2 11M': 'experiments/cp7-size-11M',
    'v2 31M': 'experiments/cp7-size-31M',
}
PROMPTS = [
    'Once upon a time, there was a little girl named Mia who found a shiny key.',
    'Tom wanted to build the biggest sandcastle on the beach.',
    'One day, a small turtle decided to climb a hill.',
    'Lily and her brother Sam were baking cookies with their mom.',
    'The old car in the garage could talk, but only at night.',
    'Ben lost his red balloon at the park.',
    'There was a cat named Whiskers who was afraid of the dark.',
    'Anna got a new bike for her birthday, but she did not know how to ride it.',
    'A little bird could not find its way home after the storm.',
    'Max and his dog went on a trip to the forest.',
    'The sun and the moon wanted to play together.',
    'Sara found a tiny door at the bottom of a tree.',
    'Jack did not want to share his toys with his friend.',
    'It was the first day of school, and Emma was scared.',
    'A big bear lived in a cave next to a river.',
    'Tim saw a rainbow and wanted to find where it ends.',
    'Lucy had a magic crayon that made her drawings come alive.',
    'The little fish wanted to see what was above the water.',
    'Grandpa told Ben a story about a brave knight.',
    'Mia and Leo planted a seed in the garden.',
    'One morning, all the toys in the room woke up.',
    'A frog wanted to sing like a bird.',
    'Lily broke her mom\'s favorite cup by accident.',
    'The wind blew Tom\'s hat into a tall tree.',
    'A kind dragon lived on top of a mountain.',
    'Sam and Zoe found a map in an old box.',
    'The snowman was sad because the sun was coming out.',
    'A puppy named Spot wanted to win the race.',
    'Molly heard a strange noise in the kitchen at night.',
    'The little star was too shy to shine.',
]
PROBES = [  # (context, right answer, wrong answer, category)
    ('Lily had a red ball and Tom had a blue kite. Lily threw her ball. The ball was', ' red', ' blue', 'tracking'),
    ('Ben wore a green hat. Mia wore a yellow hat. Ben\'s hat was', ' green', ' yellow', 'tracking'),
    ('The cat was black and the dog was white. The dog was', ' white', ' black', 'tracking'),
    ('Sam found a big box and a small box. He opened the small box and found a toy car. The toy car was in the',
     ' small', ' big', 'tracking'),
    ('Anna had a pink dress. Her sister had a purple dress. Anna\'s dress was', ' pink', ' purple', 'tracking'),
    ('Tom played on the swing and Lily played in the sand. In the sand, there was a shell. The shell was found by',
     ' Lily', ' Tom', 'names'),
    ('Max the dog loved bones. Bella the cat loved fish. Max ran to eat his', ' bone', ' fish', 'names'),
    ('Jack gave Sue a flower. Sue smiled and said, "Thank you,', ' Jack', ' Sue', 'names'),
    ('Mom made a cake for Tim. Tim smiled and said, "Thank you,', ' Mom', ' Tim', 'names'),
    ('The little bird could not fly, so the big bird helped it. The bird that helped was the', ' big', ' little',
     'names'),
    ('Lucy lost her doll. Her friend Ben found it and gave it back. Lucy said, "Thank you,', ' Ben', ' Lucy', 'names'),
    ('Lily was sad because', ' she', ' he', 'pronouns'),
    ('Tim was hungry, so', ' he', ' she', 'pronouns'),
    ('The girl looked at the sky. Then', ' she', ' he', 'pronouns'),
    ('Tom and Lily played all day. At night,', ' they', ' he', 'pronouns'),
    ('Mom hugged Lily and said, "I love', ' you', ' me', 'pronouns'),
    ('Tom had two apples. He gave one to Lily. Now Tom had', ' one', ' two', 'counting'),
    ('There were three birds on the tree. One bird flew away. Now there were', ' two', ' three', 'counting'),
    ('Sara had one cookie. Mom gave her one more. Now Sara had', ' two', ' one', 'counting'),
    ('The dog had four legs and the bird had', ' two', ' four', 'counting'),
    ('Lily dropped her ice cream on the ground. She felt', ' sad', ' happy', 'cause'),
    ('Tom got a new puppy for his birthday. He was very', ' happy', ' sad', 'cause'),
    ('It started to rain, so Lily opened her', ' umbrella', ' lunch', 'cause'),
    ('The glass fell off the table and', ' broke', ' flew', 'cause'),
    ('Tim was very tired after playing all day, so he went to', ' bed', ' school', 'cause'),
    ('The ice cream sat in the hot sun for a long time, and it', ' melted', ' grew', 'cause'),
    ('Fish live in the', ' water', ' sky', 'world'),
    ('Birds can', ' fly', ' read', 'world'),
    ('At night, the sky is', ' dark', ' bright', 'world'),
    ('In the winter, the snow is very', ' cold', ' hot', 'world'),
]
OUT = 'experiments/cp9'
os.makedirs(OUT, exist_ok=True)


def save(name, result):
    json.dump(result, open(f'{OUT}/{name}.json', 'w'), indent=2)
    print(f'saved {OUT}/{name}.json')


def stories():
    """One story per opening per model: min-p 0.1 at temperature 1.0 (checkpoint 8's best), up to 200 new tokens."""
    result = {}
    for name, run in MODELS.items():
        model, encode, decode, _ = load(run)
        result[name] = []
        for i, prompt in enumerate(PROMPTS):
            mx.random.seed(1000 + i)                      # the same seed for the same opening, for every model
            ids = mx.array([encode(prompt)])
            # no cache: a sliding 128-token window, the length every model was trained on (and all a learned
            # position table allows)
            text = decode(generate(model, ids, 200, use_cache=False, temperature=1.0, min_p=0.1)[0].tolist())
            result[name].append(text.split('<|endoftext|>')[0].strip())  # one story: stop at the end marker
        print(f'{name}: {len(result[name])} stories', flush=True)
        del model
        mx.clear_cache()
    save('stories', result)


def ngram_hashes(tokens, n):
    """A 64-bit hash for every n-token window (polynomial hash; overflow wraps around on purpose)."""
    t = tokens.astype(np.uint64)
    h = np.zeros(len(t) - n + 1, dtype=np.uint64)
    with np.errstate(over='ignore'):
        for j in range(n):
            h = h * np.uint64(1_000_003) + t[j:len(t) - n + 1 + j]
    return h


def metrics():
    """Diversity, repetition, and memorization: the share of each story's n-token windows that also appear in the
    first 100M training tokens (~1 GB of hashes in RAM). The CP6 model trained on the first 25M tokens, all inside
    this slice; the CP7 models sampled their windows from all 253M. Real validation text, never trained on, is the
    control: TinyStories repeats itself, so some overlap is normal."""
    data = json.load(open(f'{OUT}/stories.json'))
    _, encode, _, settings = load(MODELS['v2 31M'])
    train = np.memmap('data/ts-bpe4096-1000M/train.bin', dtype=np.uint16, mode='r')[:100_000_000]
    val = np.memmap('data/ts-bpe4096-1000M/val.bin', dtype=np.uint16, mode='r')
    rng = np.random.default_rng(0)
    val_stories = [val[s:s + 180] for s in rng.integers(0, len(val) - 180, 200)]
    result = {}
    for n in (8, 16):
        table = np.concatenate([ngram_hashes(train[i:i + 10_000_000 + n - 1], n)
                                for i in range(0, len(train), 10_000_000)])
        table.sort()
        seen = lambda h: np.searchsorted(table, h).clip(0, len(table) - 1)
        overlap = lambda toks: float(np.mean(table[seen(ngram_hashes(np.array(toks), n))] ==
                                             ngram_hashes(np.array(toks), n))) if len(toks) > n else np.nan
        result[f'validation text (control), {n}-gram overlap'] = round(float(np.nanmean([overlap(v) for v in val_stories])), 3)
        for name, texts in data.items():
            toks = [encode(t)[len(encode(p)):] for t, p in zip(texts, PROMPTS)]   # the generated part only
            result.setdefault(name, {})[f'{n}-gram overlap'] = round(float(np.nanmean([overlap(t) for t in toks])), 3)
        del table
        print(f'{n}-grams done', flush=True)
    from inference_lab import distinct_2, repetition
    for name, texts in data.items():
        result[name]['distinct_2'] = round(distinct_2(texts), 3)
        result[name]['repetition'] = round(float(np.mean([repetition(t) for t in texts])), 3)
        result[name]['words per story'] = round(float(np.mean([len(t.split()) for t in texts])), 1)
        print(name, result[name], flush=True)
    save('metrics', result)


def probes():
    """Two-choice questions: does the model give the right answer a higher log-probability than the wrong one?"""
    result = {}
    for name, run in MODELS.items():
        model, encode, _, _ = load(run)
        rows = []
        for context, right, wrong, cat in PROBES:
            scores = []
            for answer in (right, wrong):
                c, a = encode(context), encode(answer)
                logits, _ = model(mx.array([c + a]))
                logp = nn.log_softmax(logits[0, len(c) - 1:-1].astype(mx.float32), axis=-1)
                scores.append(sum(logp[i, t].item() for i, t in enumerate(a)))
            rows.append({'category': cat, 'correct': scores[0] > scores[1], 'margin': round(scores[0] - scores[1], 3)})
        check_memory()
        cats = sorted({r['category'] for r in rows})
        result[name] = {'accuracy': round(float(np.mean([r['correct'] for r in rows])), 3),
                        **{c: f"{sum(r['correct'] for r in rows if r['category'] == c)}/"
                              f"{sum(r['category'] == c for r in rows)}" for c in cats},
                        'details': rows}
        print(name, {k: v for k, v in result[name].items() if k != 'details'}, flush=True)
        del model
        mx.clear_cache()
    save('probes', result)


def sheet(n_prompts=10):
    """A blinded judging sheet: the first n openings, every model's story, shuffled, names replaced by ids."""
    data = json.load(open(f'{OUT}/stories.json'))
    items = [(name, i, data[name][i]) for name in data for i in range(n_prompts)]
    random.Random(7).shuffle(items)
    key = {}
    lines = ['# Judging sheet (blinded)', '',
             'Score each story 1-10 on grammar, consistency (characters, objects and logic stay coherent), '
             'creativity and plot (a beginning, a middle and an end). The opening sentence was given; judge the whole '
             'story. Stories stop at 200 tokens or at the end marker.', '']
    for k, (name, i, text) in enumerate(items):
        sid = f'S{k + 1:02d}'
        key[sid] = {'model': name, 'prompt': i}
        lines += [f'## {sid}', '', text, '']
    open(f'{OUT}/judge_sheet.md', 'w').write('\n'.join(lines))
    json.dump(key, open(f'{OUT}/judge_key.json', 'w'), indent=2)
    print(f'saved {OUT}/judge_sheet.md ({len(items)} stories) and the hidden key')


def unblind():
    key = json.load(open(f'{OUT}/judge_key.json'))
    scores = {k: v for k, v in json.load(open(f'{OUT}/judge_scores.json')).items() if not k.startswith('_')}
    dims = ['grammar', 'consistency', 'creativity', 'plot']
    result = {}
    for name in MODELS:
        rows = [scores[s] for s, k in key.items() if k['model'] == name]
        result[name] = {d: round(float(np.mean([r[d] for r in rows])), 2) for d in dims}
        result[name]['average'] = round(float(np.mean([result[name][d] for d in dims])), 2)
        print(name, result[name])
    save('judge', result)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
