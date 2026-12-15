"""s4: compare fixes using blind-well 5-fold CV only (the test sets are never touched here).

Each variant is scored with argmax and with penalty-aware decoding.
Usage: python s4_model_selection.py [variant ...]   (default: all)
"""
import json
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import recall_score
from common import PROC, LGB_PARAMS, IDX2NAME, metrics, penalty_score, stage_dir, write_json
from featuresets import VARIANTS, variant, add_wellnorm, class_weights, penalty_decode

out = stage_dir("s4_model_selection")
df = add_wellnorm(pd.read_parquet(PROC / "train.parquet"))
y, wells = df["y"].values, df["WELL"].values
folds = list(GroupKFold(5).split(df, y, groups=wells))  # same folds as s2

names = sys.argv[1:] or list(VARIANTS)
for name in names:
    if (out / f"{name}.json").exists():
        print("skip", name); continue
    feats, cats, cw = variant(name)
    oof_arg, oof_pen = np.full(len(df), -1), np.full(len(df), -1)
    t0 = time.time()
    for k, (tr, va) in enumerate(folds):
        m = lgb.LGBMClassifier(**LGB_PARAMS)
        m.fit(df[feats].iloc[tr], y[tr], categorical_feature=cats,
              sample_weight=class_weights(y[tr]) if cw else None)
        p = m.predict_proba(df[feats].iloc[va])
        oof_arg[va] = m.classes_[p.argmax(1)]
        oof_pen[va] = penalty_decode(p, m.classes_)
        print(name, k, round(penalty_score(y[va], oof_arg[va]), 4), round(penalty_score(y[va], oof_pen[va]), 4), flush=True)
    res = {"variant": name, "desc": VARIANTS[name], "n_features": len(feats), "secs": round(time.time() - t0)}
    for tag, oof in [("argmax", oof_arg), ("penalty_decode", oof_pen)]:
        per_fold = [penalty_score(y[va], oof[va]) for _, va in folds]
        res[tag] = {**metrics(y, oof), "fold_mean": float(np.mean(per_fold)), "fold_std": float(np.std(per_fold, ddof=1)),
                    "recall": dict(zip([IDX2NAME[i] for i in range(12)],
                                       recall_score(y, oof, labels=list(range(12)), average=None, zero_division=0).round(3).tolist()))}
    write_json(res, out / f"{name}.json")
    np.save(out / f"oof_{name}.npy", np.stack([oof_arg, oof_pen]))

# Report over all variants run so far
rows, rec = [], {}
for name in VARIANTS:
    f = out / f"{name}.json"
    if not f.exists():
        continue
    r = json.loads(f.read_text())
    for tag in ["argmax", "penalty_decode"]:
        rows.append({"variant": name, "decode": tag, "penalty_fold_mean": r[tag]["fold_mean"], "penalty_fold_std": r[tag]["fold_std"],
                     "accuracy": r[tag]["accuracy"], "macro_f1": r[tag]["macro_f1"]})
        rec[f"{name} / {tag}"] = r[tag]["recall"]
tab = pd.DataFrame(rows).sort_values("penalty_fold_mean", ascending=False)
best = tab.iloc[0]
write_json({"best_variant": best["variant"], "best_decode": best["decode"]}, out / "best.json")
lines = ["# s4 model selection (blind-well 5-fold CV only)", "", "Variants:", ""]
lines += [f"- **{k}**: {v}" for k, v in VARIANTS.items()]
lines += ["", tab.round(4).to_markdown(index=False), "",
          f"Selected: **{best['variant']} + {best['decode']}** (highest mean blind-well penalty score).", "",
          "Recall per lithology:", "", pd.DataFrame(rec).T.to_markdown()]
(out / "report.md").write_text("\n".join(lines))
print("\n".join(lines))
