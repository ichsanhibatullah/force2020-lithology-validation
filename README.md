# FORCE 2020 lithology: honest vs leaky validation

This project predicts lithology from well logs on the public FORCE 2020 dataset (Norwegian North Sea, 98 training wells, 12 classes). It measures how much a random row split inflates accuracy compared with validation that holds out whole wells.

## Headline

| Same LightGBM model, scored by | Penalty score (0 = perfect) | Accuracy |
|---|---|---|
| Random-row 5-fold CV (leaky) | -0.165 | 93.8% |
| Blind-well 5-fold CV (GroupKFold by well) | -0.690 ± 0.048 | 73.7% |
| Official hidden-test wells | -0.718 | 74.0% |

- **Leakage:** a random split overstated accuracy by 20 points. Blind-well CV landed within one standard deviation of the real blind-test score.
- **Failure and fix:** one hidden well (17/4-1) dominated the error, with its halite predicted as shale. SHAP showed the model was learning too little from the logs. Removing X/Y location and drilling features, plus penalty-aware decoding, improved the hidden-test score to **-0.530** (78.2% accuracy). That ranks 13th of 15 against the rescored finalists, 0.004 behind 12th.
- **Caveats:** the open test got worse with the same change (-0.560 to -0.656), and FORMATION/GROUP remain the top SHAP features.

Full write-ups: [`outputs/SUMMARY_baseline.md`](outputs/SUMMARY_baseline.md) and [`outputs/SUMMARY_final.md`](outputs/SUMMARY_final.md). Each stage also writes `outputs/<stage>/report.md`.

## Pipeline

| Stage | Script | What it does |
|---|---|---|
| s0 | `scripts/s0_download.sh` | Downloads the competition data (about 1.4 GB) into `data/raw/` |
| s1 | `scripts/s1_prepare.py` | Cleans the data and builds 51 features (logs, log resistivities, per-well depth context, GROUP/FORMATION) |
| s2 | `scripts/s2_validation.py` | Leaky random-row CV vs blind-well GroupKFold |
| s3 | `scripts/s3_blind_test.py` | Trains on all 98 wells, scores the open and hidden tests, and rescores the 13 finalists |
| s4 | `scripts/s4_model_selection.py` | Compares 5 variants on blind-well CV only |
| s5 | `scripts/s5_final_test.py` | Trains the chosen variant and scores each test set once |
| s6 | `scripts/s6_shap.py` | Global SHAP, per-class beeswarms, and the halite case in well 17/4-1 |

## Run it

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # .venv/bin/python on Linux/macOS
bash scripts/s0_download.sh
.venv/Scripts/python scripts/s1_prepare.py
.venv/Scripts/python scripts/s2_validation.py
# ...through s6_shap.py
```

The whole run takes about 2.5 hours on a laptop, mostly the 35 cross-validation fits in s2 and s4. Model files, predictions and processed parquet files are not committed; the scripts regenerate them.

## Data and citation

The data is not included in this repository. It is downloaded from the official competition repository:

Bormann P., Aursand P., Dilib F., Dischington P., Manral S. 2020. FORCE Machine Learning Competition. https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition ([Zenodo DOI 10.5281/zenodo.4351156](https://doi.org/10.5281/zenodo.4351156))

Check the source for the data's terms of use before redistributing it.

## License

The code is released under the [MIT License](LICENSE). The FORCE 2020 data is not covered by it and keeps its own terms.
