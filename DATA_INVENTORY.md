# FORCE 2020 Lithology: data inventory

Downloaded 2026-12-14 from GitHub `bolgebrygg/Force-2020-Machine-Learning-competition` (commit `c8d01ee`), sparse checkout of `lithology_competition/` without the teams' code and model files. Total on disk: about 1.4 GB (well under the 50 GB rule, so it lives on C:).

Data root: `data/raw/force2020_repo/lithology_competition/data/` (all CSVs are `;`-separated)

| File | Rows | Wells | Labels | Role |
|---|---|---|---|---|
| `train.csv` (unzipped from `train.zip`) | 1,170,511 | 98 | yes, plus confidence | Training |
| `leaderboard_test_features.csv` + `leaderboard_test_target.csv` | 136,786 | 10 | yes (separate file, joined on WELL+DEPTH_MD) | Open test |
| `hidden_test.csv` | 122,397 | 10 | yes, plus confidence | Final blind test (official ranking) |
| `penalty_matrix.npy` | 12x12 | | | Official scoring matrix |
| `test_code.py` | | | | Official score function and label-to-index mapping |
| `las_files_Lithostrat_data/` | 118 LAS | | | Raw LAS with lithostratigraphy |

Other material:
- `lithology_competition/final_scoring/<team>/` has the 13 finalist teams' hidden-test predictions per well, so we can rescore the leaderboard ourselves.
- Two PDFs: the geological summary blog post and the technical retrospective.

Columns: WELL, DEPTH_MD, X/Y/Z_LOC, GROUP, FORMATION, CALI, RSHA, RMED, RDEP, RHOB, GR, SGR, NPHI, PEF, DTC, SP, BS, ROP, DTS, DCAL, DRHO, MUDWEIGHT, RMIC, ROPA, RXO, FORCE_2020_LITHOFACIES_LITHOLOGY, FORCE_2020_LITHOFACIES_CONFIDENCE.

12 lithology codes: 30000 Sandstone, 65030 Sandstone/Shale, 65000 Shale, 80000 Marl, 74000 Dolomite, 70000 Limestone, 70032 Chalk, 88000 Halite, 86000 Anhydrite, 99000 Tuff, 90000 Coal, 93000 Basement. Shale is 62% of training rows; Basement has only 103 rows in train and none in either test set.

Scoring: score = -mean(penalty[true, pred]), so 0 is perfect and higher (closer to 0) is better.

Reproduce: `python -I scripts/s0_inventory.py data/raw/force2020_repo/lithology_competition/data`
