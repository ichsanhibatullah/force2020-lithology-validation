"""s2: leaky (random row K-fold) vs honest (grouped-by-well K-fold) cross-validation on train.

Same model, same features, same folds count. The only difference is how rows are split.
"""
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold, GroupKFold
from common import PROC, LGB_PARAMS, N_CLASSES, IDX2NAME, metrics, penalty_score, stage_dir, write_json

N_FOLDS = 5
out = stage_dir("s2_validation")
feat = json.loads((PROC / "features.json").read_text())
df = pd.read_parquet(PROC / "train.parquet")
X, y, wells = df[feat["features"]], df["y"].values, df["WELL"].values

schemes = {
    "leaky_random_rows": KFold(N_FOLDS, shuffle=True, random_state=42).split(X),
    "honest_blind_wells": GroupKFold(N_FOLDS).split(X, y, groups=wells),
}

results, oof_all = {}, {}
for name, splits in schemes.items():
    oof = np.full(len(df), -1)
    folds = []
    for k, (tr, va) in enumerate(splits):
        t0 = time.time()
        m = lgb.LGBMClassifier(**LGB_PARAMS)
        m.fit(X.iloc[tr], y[tr], categorical_feature=feat["categorical"])
        proba = m.predict_proba(X.iloc[va])
        pred = m.classes_[proba.argmax(1)]
        oof[va] = pred
        r = metrics(y[va], pred)
        r.update(fold=k, n_val=len(va), n_val_wells=int(pd.unique(wells[va]).size), secs=round(time.time() - t0))
        folds.append(r)
        print(name, r, flush=True)
    fold_df = pd.DataFrame(folds)
    results[name] = {"overall_oof": metrics(y, oof),
                     "fold_mean": fold_df[["penalty_score", "accuracy", "macro_f1"]].mean().to_dict(),
                     "fold_std": fold_df[["penalty_score", "accuracy", "macro_f1"]].std().to_dict(),
                     "folds": folds}
    oof_all[name] = oof

write_json(results, out / "results.json")
pd.DataFrame({"WELL": wells, "DEPTH_MD": df["DEPTH_MD"].values, "y": y,
              **{f"pred_{k}": v for k, v in oof_all.items()}}).to_parquet(out / "oof_predictions.parquet", index=False)

# Per-well penalty score under each scheme: where does leakage flatter most?
pw = pd.DataFrame({"WELL": wells, "y": y, **oof_all})
rows = []
for w, g in pw.groupby("WELL"):
    rows.append({"WELL": w, "n": len(g),
                 **{k: penalty_score(g["y"], g[k]) for k in oof_all}})
per_well = pd.DataFrame(rows)
per_well["gap"] = per_well["leaky_random_rows"] - per_well["honest_blind_wells"]
per_well.sort_values("gap", ascending=False).to_csv(out / "per_well_scores.csv", index=False)

# Per-class recall under each scheme
from sklearn.metrics import recall_score
present = sorted(np.unique(y))
rec = pd.DataFrame({k: recall_score(y, v, labels=present, average=None, zero_division=0) for k, v in oof_all.items()},
                   index=[IDX2NAME[i] for i in present])
rec.to_csv(out / "per_class_recall.csv")

L, H = results["leaky_random_rows"], results["honest_blind_wells"]
lines = ["# s2 validation: leaky vs honest", "",
         f"{N_FOLDS}-fold CV on the 98 training wells, identical LightGBM and features. "
         "Leaky = random rows into folds (neighbouring samples from the same well sit in train and validation). "
         "Honest = whole wells held out (GroupKFold by WELL).", "",
         "| Scheme | Penalty score (0 = perfect) | Accuracy | Macro F1 |", "|---|---|---|---|"]
for k, r in results.items():
    m, s = r["fold_mean"], r["fold_std"]
    lines.append(f"| {k} | {m['penalty_score']:.4f} ± {s['penalty_score']:.4f} | "
                 f"{m['accuracy']:.3f} ± {s['accuracy']:.3f} | {m['macro_f1']:.3f} ± {s['macro_f1']:.3f} |")
lines += ["", f"Accuracy inflation from leakage: {(L['fold_mean']['accuracy'] - H['fold_mean']['accuracy']) * 100:.1f} points.", "",
          "Per-class recall (out-of-fold):", "", rec.round(3).to_markdown(), "",
          "Wells where leakage flatters most (penalty score gap):", "",
          per_well.sort_values("gap", ascending=False).head(10).round(4).to_markdown(index=False)]
(out / "report.md").write_text("\n".join(lines))
print("\n".join(lines))
