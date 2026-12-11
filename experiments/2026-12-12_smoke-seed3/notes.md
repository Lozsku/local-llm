# 2026-12-12_smoke-seed3

- **Date:** 2026-12-12
- **Commit:** `8746971`
- **Config:** [`config.yaml`](config.yaml) · **Metrics:** [`metrics.json`](metrics.json) · **Samples:** [`samples.txt`](samples.txt)

## Hypothesis
A different seed changes final val loss only slightly.

## Change
`train.seed=3` (init and batch order).

## Result
Final val loss 1.7192, bpb 2.4802, starting loss 4.2122, 159,830 tok/s, 55 s.

## Explanation
See the noise floor summary in JOURNAL.md.

## Next
Re-measure the noise floor on the TinyStories baseline: bigger data and models may vary more.
