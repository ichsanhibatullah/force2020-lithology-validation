"""Shared paths, label mapping and the official FORCE 2020 penalty score."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "force2020_repo" / "lithology_competition"
RAW_DATA = RAW / "data"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"

TARGET = "FORCE_2020_LITHOFACIES_LITHOLOGY"

# Official code -> index mapping (from test_code.py)
CODE2IDX = {30000: 0, 65030: 1, 65000: 2, 80000: 3, 74000: 4, 70000: 5,
            70032: 6, 88000: 7, 86000: 8, 99000: 9, 90000: 10, 93000: 11}
IDX2NAME = ["Sandstone", "Sandstone/Shale", "Shale", "Marl", "Dolomite", "Limestone",
            "Chalk", "Halite", "Anhydrite", "Tuff", "Coal", "Basement"]
N_CLASSES = 12

PENALTY = np.load(RAW_DATA / "penalty_matrix.npy")


def penalty_score(y_true, y_pred):
    """Official metric: -mean(A[true, pred]). 0 is perfect, higher is better."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    return float(-PENALTY[y_true, y_pred].mean())


def metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, f1_score
    return {
        "penalty_score": penalty_score(y_true, y_pred),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro",
                                   labels=sorted(set(np.unique(y_true)))))
    }


def stage_dir(name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))


LGB_PARAMS = dict(
    objective="multiclass", n_estimators=250, learning_rate=0.08, num_leaves=63,
    min_child_samples=50, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
    reg_lambda=1.0, n_jobs=8, verbose=-1, random_state=42,
)
