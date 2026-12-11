# Checkpoint 1: the same tiny character-level model, now on TinyStories.
dataset = 'tinystories'
out_dir = 'experiments/tinystories'
max_iters = 5000       # 5000 steps x 32 x 128 = 20M tokens, about 2.5 minutes
eval_interval = 500
start = 'Once upon a time'
