# s4 model selection (blind-well 5-fold CV only)

Variants:

- **A_baseline**: all 51 features (as s2/s3)
- **B_no_loc_drill**: drop X/Y location and drilling/well-identity features (mud weight, bit size, ROP, missing count)
- **C_no_formation**: B + drop FORMATION (keep GROUP only)
- **D_class_weights**: C + sqrt-balanced class weights
- **E_wellnorm**: D + per-well normalised GR, RHOB, NPHI, DTC, PEF, log RDEP

| variant         | decode         |   penalty_fold_mean |   penalty_fold_std |   accuracy |   macro_f1 |
|:----------------|:---------------|--------------------:|-------------------:|-----------:|-----------:|
| A_baseline      | penalty_decode |             -0.6876 |             0.0488 |     0.7369 |     0.4051 |
| B_no_loc_drill  | penalty_decode |             -0.6881 |             0.055  |     0.7353 |     0.4137 |
| B_no_loc_drill  | argmax         |             -0.6902 |             0.0524 |     0.7363 |     0.4111 |
| A_baseline      | argmax         |             -0.6904 |             0.0484 |     0.7373 |     0.4023 |
| E_wellnorm      | penalty_decode |             -0.7097 |             0.0798 |     0.7239 |     0.4214 |
| E_wellnorm      | argmax         |             -0.7121 |             0.076  |     0.725  |     0.4192 |
| C_no_formation  | penalty_decode |             -0.7201 |             0.0535 |     0.7232 |     0.3708 |
| C_no_formation  | argmax         |             -0.7218 |             0.0514 |     0.7246 |     0.3694 |
| D_class_weights | penalty_decode |             -0.7255 |             0.0711 |     0.7192 |     0.4689 |
| D_class_weights | argmax         |             -0.7269 |             0.0674 |     0.7213 |     0.4676 |

Selected: **A_baseline + penalty_decode** (highest mean blind-well penalty score).

Recall per lithology:

|                                  |   Sandstone |   Sandstone/Shale |   Shale |   Marl |   Dolomite |   Limestone |   Chalk |   Halite |   Anhydrite |   Tuff |   Coal |   Basement |
|:---------------------------------|------------:|------------------:|--------:|-------:|-----------:|------------:|--------:|---------:|------------:|-------:|-------:|-----------:|
| A_baseline / argmax              |       0.737 |             0.185 |   0.902 |  0.245 |      0.014 |       0.665 |   0.465 |    0.105 |       0.097 |  0.482 |  0.481 |          0 |
| A_baseline / penalty_decode      |       0.729 |             0.208 |   0.897 |  0.277 |      0.014 |       0.654 |   0.464 |    0.105 |       0.093 |  0.484 |  0.477 |          0 |
| B_no_loc_drill / argmax          |       0.721 |             0.21  |   0.901 |  0.237 |      0.007 |       0.644 |   0.486 |    0.206 |       0.103 |  0.405 |  0.508 |          0 |
| B_no_loc_drill / penalty_decode  |       0.713 |             0.235 |   0.895 |  0.266 |      0.005 |       0.633 |   0.485 |    0.203 |       0.103 |  0.408 |  0.502 |          0 |
| C_no_formation / argmax          |       0.715 |             0.195 |   0.892 |  0.245 |      0.011 |       0.656 |   0.224 |    0.203 |       0.087 |  0.235 |  0.507 |          0 |
| C_no_formation / penalty_decode  |       0.707 |             0.219 |   0.887 |  0.267 |      0.011 |       0.643 |   0.223 |    0.202 |       0.085 |  0.234 |  0.497 |          0 |
| D_class_weights / argmax         |       0.721 |             0.264 |   0.857 |  0.314 |      0.012 |       0.715 |   0.414 |    0.309 |       0.715 |  0.283 |  0.608 |          0 |
| D_class_weights / penalty_decode |       0.715 |             0.288 |   0.85  |  0.339 |      0.012 |       0.7   |   0.415 |    0.304 |       0.713 |  0.283 |  0.598 |          0 |
| E_wellnorm / argmax              |       0.725 |             0.28  |   0.863 |  0.332 |      0.043 |       0.705 |   0.303 |    0.038 |       0.542 |  0.313 |  0.599 |          0 |
| E_wellnorm / penalty_decode      |       0.719 |             0.3   |   0.858 |  0.358 |      0.041 |       0.691 |   0.304 |    0.038 |       0.542 |  0.315 |  0.591 |          0 |
**Final choice: B_no_loc_drill + penalty_decode.** A and B are tied (difference 0.0005, fold std about 0.05). By a tie-break fixed before touching any test set, I prefer the model that cannot memorise wells through X/Y location and drilling features; it also doubles blind-well halite recall.
