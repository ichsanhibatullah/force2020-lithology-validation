"""Feature-set variants and helpers shared by s4 (selection on blind-well CV) and s5 (final test)."""
import json
import numpy as np
import pandas as pd
from common import PROC, PENALTY, N_CLASSES

BASE = json.loads((PROC / "features.json").read_text())["features"]

# Features that identify *where/how a well was drilled* rather than the rock:
LOCATION = ["X_LOC", "Y_LOC"]
DRILLING = ["MUDWEIGHT", "BS", "ROP", "ROPA", "N_MISSING", "CALI_MINUS_BS"]
NORM_LOGS = ["GR", "RHOB", "NPHI", "DTC", "PEF", "LOG_RDEP"]


def add_wellnorm(df):
    """Per-well robust scaling: (x - p5) / (p95 - p5). Removes tool/calibration offsets between wells."""
    g = df.groupby("WELL")
    for c in NORM_LOGS:
        lo, hi = g[c].transform(lambda s: s.quantile(0.05)), g[c].transform(lambda s: s.quantile(0.95))
        df[c + "_WN"] = ((df[c] - lo) / (hi - lo).replace(0, np.nan)).astype("float32")
    return df


def variant(name):
    """Return (features, categorical, use_class_weights) for a named variant."""
    feats = list(BASE)
    cats = ["GROUP_CAT", "FORMATION_CAT"]
    cw = False
    if name == "A_baseline":
        pass
    elif name.startswith(("B", "C", "D", "E")):
        feats = [f for f in feats if f not in LOCATION + DRILLING]
        if name >= "C":
            feats.remove("FORMATION_CAT")
            cats = ["GROUP_CAT"]
        if name >= "D":
            cw = True
        if name >= "E":
            feats += [c + "_WN" for c in NORM_LOGS]
    else:
        raise ValueError(name)
    return feats, cats, cw


VARIANTS = {
    "A_baseline": "all 51 features (as s2/s3)",
    "B_no_loc_drill": "drop X/Y location and drilling/well-identity features (mud weight, bit size, ROP, missing count)",
    "C_no_formation": "B + drop FORMATION (keep GROUP only)",
    "D_class_weights": "C + sqrt-balanced class weights",
    "E_wellnorm": "D + per-well normalised GR, RHOB, NPHI, DTC, PEF, log RDEP",
}


def class_weights(y):
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    w = np.sqrt(counts.max() / np.maximum(counts, 1))
    w = np.minimum(w, 10.0)
    return w[y]


def penalty_decode(proba, classes):
    """Pick the class with the lowest expected penalty instead of the most likely class."""
    A = PENALTY[np.ix_(classes, classes)]  # A[true, pred]
    exp_pen = proba @ A                     # [n, pred]
    return np.asarray(classes)[exp_pen.argmin(1)]
