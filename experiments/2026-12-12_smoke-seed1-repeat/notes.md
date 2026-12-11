# 2026-12-12_smoke-seed1-repeat

- **Date:** 2026-12-12
- **Commit:** `8746971`
- **Config:** [`config.yaml`](config.yaml) · **Metrics:** [`metrics.json`](metrics.json) · **Samples:** [`samples.txt`](samples.txt)

## Hypothesis
Re-running seed 1337 gives an identical result.

## Change
Nothing. Exact repeat of `smoke-seed1` (seed 1337).

## Result
Final val loss identical to 4 decimals (1.7184), but the curves are **not bitwise identical**: 34 of 89 logged values differ, by at most 2.4e-7.

## Explanation
MPS GPU kernels don't guarantee the same floating-point summation order between runs, so tiny rounding differences appear. They are about 3,000× smaller than the seed-to-seed spread, so they don't matter for comparisons.

## Next
Is the difference bigger with bf16? Check in checkpoint 4.
