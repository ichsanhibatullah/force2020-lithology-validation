# s2 validation: leaky vs honest

5-fold CV on the 98 training wells, identical LightGBM and features. Leaky = random rows into folds (neighbouring samples from the same well sit in train and validation). Honest = whole wells held out (GroupKFold by WELL).

| Scheme | Penalty score (0 = perfect) | Accuracy | Macro F1 |
|---|---|---|---|
| leaky_random_rows | -0.1649 ± 0.0010 | 0.938 ± 0.000 | 0.916 ± 0.004 |
| honest_blind_wells | -0.6904 ± 0.0484 | 0.737 ± 0.024 | 0.403 ± 0.041 |

Accuracy inflation from leakage: 20.1 points.

Per-class recall (out-of-fold):

|                 |   leaky_random_rows |   honest_blind_wells |
|:----------------|--------------------:|---------------------:|
| Sandstone       |               0.914 |                0.737 |
| Sandstone/Shale |               0.822 |                0.185 |
| Shale           |               0.977 |                0.902 |
| Marl            |               0.911 |                0.245 |
| Dolomite        |               0.645 |                0.014 |
| Limestone       |               0.827 |                0.665 |
| Chalk           |               0.979 |                0.465 |
| Halite          |               0.995 |                0.105 |
| Anhydrite       |               0.944 |                0.097 |
| Tuff            |               0.971 |                0.482 |
| Coal            |               0.838 |                0.481 |
| Basement        |               0.981 |                0     |

Wells where leakage flatters most (penalty score gap):

| WELL        |     n |   leaky_random_rows |   honest_blind_wells |    gap |
|:------------|------:|--------------------:|---------------------:|-------:|
| 16/1-2      |  1734 |             -0.0575 |              -2.3873 | 2.3298 |
| 34/2-4      | 23403 |             -0.2254 |              -1.9518 | 1.7264 |
| 31/5-4 S    | 11314 |             -0.0545 |              -1.7106 | 1.6561 |
| 16/11-1 ST3 | 14938 |             -0.0267 |              -1.6743 | 1.6476 |
| 25/5-1      | 18473 |             -0.1533 |              -1.5418 | 1.3885 |
| 34/10-35    | 20619 |             -0.2116 |              -1.5699 | 1.3583 |
| 17/11-1     | 20099 |             -0.1633 |              -1.4412 | 1.2779 |
| 35/11-15 S  |  2596 |             -0.116  |              -1.3163 | 1.2002 |
| 36/7-3      |  3628 |             -0.2452 |              -1.2851 | 1.0399 |
| 25/6-1      |  6209 |             -0.0894 |              -1.1144 | 1.025  |