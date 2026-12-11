# Journal

One line per experiment: date · run · question → result → takeaway. Details live in each run's `notes.md`.

## Checkpoint 0: Setup and baseline instrumentation

| Date | Run | Question | Result | Takeaway |
|---|---|---|---|---|
| 2026-12-12 | (tests) | Do the sanity tests catch real bugs? | Yes: YAML read `lr: 3e-4` as the **string** "3e-4" | Config now converts and checks every value's type. Write `3.0e-4` or rely on the check |
| 2026-12-12 | [smoke-seed1](experiments/2026-12-12_smoke-seed1/notes.md) | Does the harness work end to end? | Start loss 4.240 (expected ln 65 = 4.174); final val **1.7184**, bpb 2.479; 162k tok/s; 290 MB; 56 s | It works. Samples look like a play after 1 minute |
| 2026-12-12 | [smoke-seed1-repeat](experiments/2026-12-12_smoke-seed1-repeat/notes.md) | Is the same seed reproducible on MPS? | Same final val to 4 decimals, but 34/89 logged values differ by ≤ 2.4e-7 | Nearly but **not bitwise** reproducible. The difference is negligible |
| 2026-12-12 | [smoke-seed2](experiments/2026-12-12_smoke-seed2/notes.md), [smoke-seed3](experiments/2026-12-12_smoke-seed3/notes.md) | How big is the noise floor? | Val loss 1.7184 / 1.7198 / 1.7192 across 3 seeds: **std 0.0007, range 0.0014** | For this setup, differences under ~0.002 aren't real |
| 2026-12-12 | (all smoke runs) | Is throughput steady from the first step? | First 25 steps run at ~55k tok/s vs ~163k afterwards | MPS compiles kernels on first use. Warm-up is now excluded from average tok/s |
| 2026-12-12 | [thermal-12min](experiments/2026-12-12_thermal-12min/notes.md) | Does heat slow down long runs? | Full speed for ~1.7 min, then **−19% after 12.7 min**, still falling | Benchmark speed in short runs with cool-downs; compare quality at fixed tokens, not fixed time |

**Noise floor plot:** [`experiments/2026-12-12_noise-floor.png`](experiments/2026-12-12_noise-floor.png)
