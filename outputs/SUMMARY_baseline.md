# FORCE 2020 lithology: baseline and leaky vs honest validation

Run 2026-12-14. Model: one LightGBM multiclass classifier (250 trees, no tuning, no class weights) with 51 features: raw logs, log resistivities, depth-context features per well, and GROUP/FORMATION. Scored with the official penalty-matrix metric (0 is perfect, higher is better).

## Headline: the same model, three ways of measuring it

| How it was measured | Penalty score | Accuracy | Macro F1 |
|---|---|---|---|
| Leaky 5-fold CV (random rows) | -0.165 ± 0.001 | 93.8% | 0.916 |
| Honest 5-fold CV (whole wells held out) | -0.690 ± 0.048 | 73.7% | 0.403 |
| **Truth: official hidden-test wells** | **-0.718** | **74.0%** | 0.491 |
| Open (leaderboard) test wells | -0.560 | 78.5% | 0.463 |

- The random split overstates accuracy by about 20 points and makes the penalty score look 4x better than it is. Nearby samples from the same well land in both train and validation, so the model is mostly interpolating within wells.
- Blind-well CV landed within one standard deviation of the real hidden-test score. It is the estimate to trust.
- The leakage is worst on the rare lithologies. Under the random split, halite recall is 99.5%, anhydrite 94% and dolomite 65%. Holding out whole wells drops them to 10.5%, 9.7% and 1.4%. The random split hides the fact that the model can't recognise these rocks in a new well.

## Where the baseline stands

On the hidden test, this untuned baseline ranks 13th of 14 against the 13 published finalist submissions, which I rescored with the same function. The winner scored -0.470 with 80.5% accuracy; most finalists scored between -0.50 and -0.53.

## Failure analysis (hidden test)

- **One well dominates the error.** Well 17/4-1 scores -2.24 (32.7% accuracy), while the other nine wells range from -0.27 to -0.67. Its Zechstein evaporites are the problem: 6,318 halite samples are predicted as shale. Halite appears in only 3 of the 98 training wells. These rows alone cost about 0.2 of the overall score, roughly the whole gap between this baseline and the top-12 finalists. I haven't checked which logs are present in that interval yet; that's the next diagnostic.
- **Lithologies with no usable predictions:** dolomite (F1 0.00) and halite (F1 0.00).
- **Weak:** marl (F1 0.22) and sandstone/shale (0.33), which are mostly confused with shale.
- **Good:** shale (0.86), sandstone (0.76), coal (0.72), limestone (0.69), tuff (0.68).

## Files

- `outputs/s2_validation/` holds the CV results, out-of-fold predictions, per-well gaps and per-class recall.
- `outputs/s3_blind_test/` holds the open and hidden test scores, per-well and per-class results, confusion matrices, the rescored leaderboard and the model file.
- Scripts are `scripts/s1_prepare.py`, `s2_validation.py` and `s3_blind_test.py`. Run them with `.venv\Scripts\python`.

## Next steps

1. Find out why 17/4-1's halite is called shale, and test fixes such as class weighting, well-wise log normalisation and evaporite features.
2. Tune the model against blind-well CV only, never against the test sets.
3. Add SHAP explanations, globally and for the failure intervals.
