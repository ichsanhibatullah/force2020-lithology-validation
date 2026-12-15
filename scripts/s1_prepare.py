"""s1: load train / open test / hidden test, clean, engineer features, save parquet."""
import time
import numpy as np
import pandas as pd
from common import RAW_DATA, PROC, TARGET, CODE2IDX, IDX2NAME, stage_dir, write_json

t0 = time.time()
PROC.mkdir(parents=True, exist_ok=True)
out = stage_dir("s1_prepare")

train = pd.read_csv(RAW_DATA / "train.csv", sep=";")
open_x = pd.read_csv(RAW_DATA / "leaderboard_test_features.csv", sep=";")
open_y = pd.read_csv(RAW_DATA / "leaderboard_test_target.csv", sep=";")
assert (open_x["WELL"].values == open_y["WELL"].values).all()
assert np.allclose(open_x["DEPTH_MD"].values, open_y["DEPTH_MD"].values)
open_x[TARGET] = open_y[TARGET].values
hidden = pd.read_csv(RAW_DATA / "hidden_test.csv", sep=";")

sets = {"train": train, "open_test": open_x, "hidden_test": hidden}

LOGS = ["CALI", "RSHA", "RMED", "RDEP", "RHOB", "GR", "SGR", "NPHI", "PEF", "DTC",
        "SP", "BS", "ROP", "DTS", "DCAL", "DRHO", "MUDWEIGHT", "RMIC", "ROPA", "RXO"]
RES = ["RSHA", "RMED", "RDEP", "RMIC", "RXO"]
CTX = ["GR", "RHOB", "NPHI", "DTC", "PEF", "LOG_RDEP"]  # logs that get depth-context features

# Category vocab from training only (unseen test categories become NaN)
cat_vocab = {c: sorted(train[c].dropna().unique()) for c in ["GROUP", "FORMATION"]}


def engineer(df):
    df = df.sort_values(["WELL", "DEPTH_MD"]).reset_index(drop=True)
    for c in RES:
        df["LOG_" + c] = np.log10(df[c].clip(lower=1e-3))
    df["N_MISSING"] = df[LOGS].isna().sum(axis=1)
    df["CALI_MINUS_BS"] = df["CALI"] - df["BS"]
    g = df.groupby("WELL", sort=False)
    for c in CTX:
        df[c + "_DIFF"] = g[c].diff()
        df[c + "_RMEAN9"] = g[c].transform(lambda s: s.rolling(9, center=True, min_periods=1).mean())
        df[c + "_RSTD9"] = g[c].transform(lambda s: s.rolling(9, center=True, min_periods=2).std())
    for c, vocab in cat_vocab.items():
        df[c + "_CAT"] = pd.Categorical(df[c], categories=vocab).codes.astype("float32")
        df.loc[df[c + "_CAT"] < 0, c + "_CAT"] = np.nan
    if TARGET in df:
        df["y"] = df[TARGET].map(CODE2IDX).astype(int)
    return df


summary = {}
for name, df in sets.items():
    df = engineer(df)
    num = df.select_dtypes("number").columns
    df[num] = df[num].astype("float32")
    if "y" in df:
        df["y"] = df["y"].astype(int)
    df.to_parquet(PROC / f"{name}.parquet", index=False)
    sets[name] = df
    summary[name] = {"rows": len(df), "wells": int(df["WELL"].nunique()),
                     "class_counts": {IDX2NAME[k]: int(v) for k, v in df["y"].value_counts().sort_index().items()}}

FEATURES = (["DEPTH_MD", "X_LOC", "Y_LOC", "Z_LOC"] + LOGS + ["LOG_" + c for c in RES]
            + ["N_MISSING", "CALI_MINUS_BS"]
            + [c + s for c in CTX for s in ["_DIFF", "_RMEAN9", "_RSTD9"]]
            + ["GROUP_CAT", "FORMATION_CAT"])
write_json({"features": FEATURES, "categorical": ["GROUP_CAT", "FORMATION_CAT"]}, PROC / "features.json")

miss = (sets["train"][LOGS].isna().mean() * 100).round(1).sort_values()
unseen = {s: {c: int((sets[s][c].notna() & sets[s][c + "_CAT"].isna()).sum()) for c in cat_vocab}
          for s in ["open_test", "hidden_test"]}
write_json({"sets": summary, "n_features": len(FEATURES), "unseen_category_rows": unseen,
            "train_missing_pct": miss.to_dict()}, out / "summary.json")

lines = ["# s1 prepare", "",
         f"Features: {len(FEATURES)} (raw logs, log10 resistivities, missing count, caliper minus bit size, "
         "per-well depth-context features (diff, 9-sample rolling mean and std) for GR, RHOB, NPHI, DTC, PEF, log RDEP, "
         "and GROUP / FORMATION as categories with a train-only vocabulary).", "",
         "| Set | Rows | Wells |", "|---|---|---|"]
lines += [f"| {k} | {v['rows']:,} | {v['wells']} |" for k, v in summary.items()]
lines += ["", "Rows whose GROUP/FORMATION is unseen in train (set to missing): " + str(unseen), "",
          "Train missing % per log:", "", "| Log | Missing % |", "|---|---|"]
lines += [f"| {k} | {v} |" for k, v in miss.items()]
lines += ["", f"Runtime: {time.time() - t0:.0f} s"]
(out / "report.md").write_text("\n".join(lines))
print("\n".join(lines))
