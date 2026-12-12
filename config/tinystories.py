# The tiny model on TinyStories. Checkpoint 1 used characters (--dataset=tinystories); since checkpoint 2,
# our BPE with 4096 tokens (make it with: uv run data/tinystories/prepare_bpe.py 4096).
dataset = 'ts-bpe4096'
out_dir = 'experiments/tinystories'
max_iters = 5000       # 5000 steps x 32 x 128 = 20M tokens, about 3.5 minutes
eval_interval = 500
start = 'Once upon a time'
dropout = 0.0          # checkpoint 4: dropout only slowed learning when every token is read once
