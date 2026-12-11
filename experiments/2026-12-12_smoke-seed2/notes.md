# 2026-12-12_smoke-seed2

- **Date:** 2026-12-12
- **Commit:** `8746971`
- **Config:** [`config.yaml`](config.yaml) · **Metrics:** [`metrics.json`](metrics.json) · **Samples:** [`samples.txt`](samples.txt)

## Hypothesis
A different seed changes final val loss only slightly.

## Change
`train.seed=2` (init and batch order).

## Result
Final val loss 1.7198, bpb 2.4811, starting loss 4.2404, 162,695 tok/s, 54 s.

## Explanation
See the noise floor summary in JOURNAL.md.

## Next
Re-measure the noise floor on the TinyStories baseline: bigger data and models may vary more.
