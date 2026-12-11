# Findings

Lessons that hold beyond a single run. Each links to the evidence.

## Measurement

1. **MPS runs are nearly, not exactly, reproducible.** The same seed gives differences up to ~2e-7 in loss, about
   3,000× smaller than the seed-to-seed spread. Safe to ignore. ([smoke-seed1-repeat](experiments/2026-12-12_smoke-seed1-repeat/notes.md))
2. **Noise floor (char-level Shakespeare, 0.8M params, 2000 steps): ±0.0007 val loss.** Fixed evaluation batches
   help keep it this low. To re-measure on the TinyStories baseline. ([JOURNAL](JOURNAL.md))
3. **The fanless Air throttles after ~1.7 minutes, losing ~19% speed by 12.7 minutes.** Speed benchmarks need short
   runs with cool-downs; quality comparisons need fixed token budgets. ([thermal-12min](experiments/2026-12-12_thermal-12min/notes.md))
4. **The first steps on MPS are ~3× slower** because of one-off kernel compilation. Exclude them from throughput numbers.

## Tooling

5. **YAML reads `3e-4` as a string.** Configs must check types, or a typo silently becomes a bug.
