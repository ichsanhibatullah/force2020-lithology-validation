# FORCE 2020 lithology: final model, test results and SHAP

Run 2026-12-14/15. This follows `SUMMARY_baseline.md`. All model choices were made on blind-well 5-fold CV over the 98 training wells. Each test set was scored once, after the choice was fixed.

## 1. Model selection on blind-well CV (s4)

| Variant | Blind-well penalty (mean ± std over 5 folds) | Accuracy | Macro F1 | Halite recall |
|---|---|---|---|---|
| A baseline (51 features) | -0.688 ± 0.049 | 73.7% | 0.405 | 0.10 |
| **B: no X/Y location or drilling features** | **-0.688 ± 0.055** | 73.5% | 0.414 | **0.20** |
| C: B without FORMATION | -0.720 ± 0.054 | 72.3% | 0.371 | 0.20 |
| D: C with class weights | -0.726 ± 0.071 | 71.9% | 0.469 | 0.30 |
| E: D with per-well log normalisation | -0.710 ± 0.080 | 72.4% | 0.421 | 0.04 |

All scores use penalty-aware decoding, which picks the label with the lowest expected penalty. It added only about 0.002 to every variant.

- No fix clearly beat the baseline. A and B differ by 0.0005, while the fold-to-fold spread is about 0.05.
- I picked **B** with a tie-break set before any test scoring: drop the features that let the model recognise *which well* it is in. B also doubles halite recall in CV.
- Class weights helped the rare classes a lot (anhydrite recall 0.09 to 0.71, macro F1 0.37 to 0.47). But they cost more on shale than they gained, so the penalty score got worse.

## 2. Test results (s5)

| Model | Hidden test penalty | Hidden accuracy | Open test penalty | Open accuracy |
|---|---|---|---|---|
| Baseline (s3) | -0.718 | 74.0% | -0.560 | 78.5% |
| **Final (B + penalty decoding)** | **-0.530** | **78.2%** | -0.656 | 74.7% |

- **Hidden test (the official ranking):** the score improved from -0.718 to -0.530. That moves the model from the bottom to just behind the main pack. It's 13th of 15, but only 0.004 behind 12th, and the winner scored -0.470. Almost all of the gain comes from well 17/4-1, which went from -2.24 to -0.73 once its halite was recognised.
- **Open test:** the score got *worse*, from -0.560 to -0.656. The losses are mainly in wells 29/3-1 (-0.48 to -0.81) and 35/6-2 S (-0.85 to -1.11). I haven't diagnosed them yet.
- **What this means:** each test set has only 10 wells, so one or two wells decide the result. A and B were tied in CV, and the test sets disagree on which one is better. This is the second part of the honesty story. Even honest validation has wide error bars when the unit of independence is the well, and a leaderboard position from 10 wells is partly luck. Report CV mean ± std alongside any single test score.

## 3. SHAP (s6)

**Halite in well 17/4-1 (400 true-halite samples).** See `s6_shap/halite_17_4-1_baseline.png` and `_final.png`.
- **Baseline:** P(halite) averaged 0.01 and P(shale) 0.88. Both models start from the same class prior of about -14.7 log-odds for halite against shale. The baseline's features added only +10.0 of evidence, so it still predicted shale. Location and drilling features pushed directly towards shale by just -1.0 in total. Their bigger effect was indirect: with X/Y and mud weight available, the trees could separate the three halite wells by where they are, so they learned little from the logs. (Corrected 2026-12-15 from the full SHAP vectors in `s6_shap/halite_margin_all_features.csv`.)
- **Final model (location and drilling features removed):** feature evidence rose to +21.2, mostly from GR, deep resistivity (rolling mean) and GROUP. P(halite) averaged 0.92.

**Global importance (final model).** See `s6_shap/global_importance.png`.
- FORMATION and GROUP are still the top two features, above GR, DTC and RHOB. They are interpreted stratigraphic labels that correlate strongly with lithology, so part of the model's skill comes from the stratigraphic interpretation rather than from the logs. That is worth saying in the post; a logs-only model would be a fair comparison.
- Beeswarm plots for sandstone, shale, limestone, halite and marl are in `s6_shap/`.

## Possible next steps

1. Find out why the open-test wells 29/3-1 and 35/6-2 S got worse.
2. Run a logs-only model (no GROUP or FORMATION) to show how much the stratigraphic labels contribute.
3. Write the draft Medium/LinkedIn post.

Scripts: `scripts/s4_model_selection.py`, `s5_final_test.py`, `s6_shap.py`. Stage reports are in `outputs/s4..s6`.
