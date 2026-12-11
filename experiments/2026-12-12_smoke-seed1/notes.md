# 2026-12-12_smoke-seed1

- **Date:** 2026-12-12
- **Commit:** `8746971`
- **Config:** [`config.yaml`](config.yaml) · **Metrics:** [`metrics.json`](metrics.json) · **Samples:** [`samples.txt`](samples.txt)
- **Seed:** 1337 (the config default; "seed1" just means the first seed)

## Hypothesis
The harness works end to end. An untrained model is close to uniform over the 65 characters, so the starting
val loss should be ≈ ln(65) = 4.17 and drop to about 1.5–2.0 within 2000 steps.

## Change
None. This is the first run: char-level GPT, 4 layers × 128 dim × 4 heads, 826k params, context 128,
batch 32 (4,096 tokens/step), AdamW lr 1e-3 with cosine decay, 2000 steps (8.2M tokens ≈ 8 epochs).

## Result
| Metric | Value |
|---|---|
| Starting val loss | 4.2396 (expected 4.1744, +0.065) |
| Final val loss | **1.7184** (train 1.5286) |
| Final val bpb | 2.4791 |
| Throughput | ~162k tokens/s on MPS |
| Peak memory (MPS driver) | 290 MB |
| Wall time | 56 s |

Samples already look like a play: character names in capitals (KING RICHARD III, ROMEO, MENENIUS), line breaks,
mostly real short words, but the sentences don't mean anything.

## Explanation
- Starting loss is slightly above ln(65): random init gives small but non-zero logits, so the predictions are close to,
  but not exactly, uniform. 0.065 nats is within normal range, so nothing is broken.
- The train/val gap (1.53 vs 1.72) is already visible after 8 epochs of a 1 MB dataset. That's memorization starting,
  a reason to move to the much larger TinyStories.

## Next
- Same seed again: are MPS runs bitwise reproducible? → `smoke-seed1-repeat`
- Spread across seeds → `smoke-seed2`, `smoke-seed3`
- Does a long run slow down from heat? → `thermal-12min`
