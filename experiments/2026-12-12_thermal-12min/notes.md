# 2026-12-12_thermal-12min

- **Date:** 2026-12-12
- **Commit:** `8746971`
- **Config:** [`config.yaml`](config.yaml) · **Metrics:** [`metrics.json`](metrics.json) · **Samples:** [`samples.txt`](samples.txt) · **Plot:** [`thermal.png`](thermal.png)

## Hypothesis
The MacBook Air has no fan, so a long run should slow down as the chip heats up.

## Change
`train.max_iters=26000` (13× the smoke run, ~12.8 min) and `train.eval_interval=2000`. Same model as `smoke-seed1`.

## Result
Throughput (tokens/s, averaged per time segment, first warm-up interval excluded):

| Minutes | tok/s | vs start |
|---|---|---|
| 0.0–1.4 | 160,375 | — |
| 1.4–2.9 | 150,755 | −6% |
| 2.9–4.4 | 142,637 | −11% |
| 6.0–7.6 | 137,126 | −14% |
| 9.3–11.0 | 133,223 | −17% |
| 11.0–12.7 | 129,180 | **−19%** |

Full speed lasts about **1.7 minutes**, then drops steadily and was still falling at the end.
`pmset -g therm` recorded no thermal warning: macOS lowers clocks quietly without reporting it.

Side result: best val loss 1.4430 (step 24k) vs train 1.1089. 106M tokens is ~100 passes over 1 MB of text,
so the model is memorizing; val loss stopped improving after about step 20k.

## Explanation
Passive cooling can't remove heat as fast as the GPU produces it, so macOS reduces clock speed to stay within
its temperature limit. Even this tiny 0.8M model is enough to trigger it.

## Next
- Speed comparisons (framework, dtype, compile) must use **short runs with a cool-down in between**, or measure
  in the first ~1.5 minutes. Otherwise whichever run goes second looks slower.
- Quality comparisons should use a **fixed token budget**, not a fixed time budget, so heat doesn't change results.
- Does a laptop stand or a cooling pad change the curve? (cheap experiment)
