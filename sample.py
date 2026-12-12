"""
Generate text from a trained model.

    uv run sample.py experiments/smoke "ROMEO:"
"""
import sys
import json
import torch
from model import GPT, GPTConfig
from bpe import Tokenizer

out_dir = sys.argv[1] if len(sys.argv) > 1 else 'experiments/smoke'
prompt = sys.argv[2] if len(sys.argv) > 2 else '\n'

checkpoint = torch.load(f'{out_dir}/model.pt', map_location='cpu')
model = GPT(GPTConfig(**checkpoint['config']))
model.load_state_dict(checkpoint['model'])
model.eval()

dataset = json.load(open(f'{out_dir}/settings.json'))['dataset']
meta = json.load(open(f'data/{dataset}/meta.json'))
if 'chars' in meta:  # one token per character
    chars = meta['chars']
    stoi = {ch: i for i, ch in enumerate(chars)}
    encode, decode = lambda s: [stoi[ch] for ch in s], lambda ids: ''.join(chars[i] for i in ids)
else:                # our BPE
    tok = Tokenizer(meta['pattern'], meta['merges'])
    encode, decode = tok.encode, tok.decode
idx = torch.tensor([encode(prompt)])
print(decode(model.generate(idx, 500, temperature=0.8)[0].tolist()))
