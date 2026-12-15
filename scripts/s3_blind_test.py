"""s3: train on all 98 training wells, score the open test and the hidden (final) test,
then rescore the 13 published finalist submissions with the same function."""
import json
import time
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import confusion_matrix, classification_report
from common import (PROC, RAW, LGB_PARAMS, IDX2NAME, metrics, penalty_score, stage_dir, write_json)

out = stage_dir("s3_blind_test")
feat = json.loads((PROC / "features.json").read_text())
train = pd.read_parquet(PROC / "train.parquet")

t0 = time.time()
model = lgb.LGBMClassifier(**LGB_PARAMS)
model.fit(train[feat["features"]], train["y"], categorical_feature=feat["categorical"])
fit_secs = round(time.time() - t0)
joblib.dump(model, out / "lgbm_all_train.joblib")

results, per_well_all = {"fit_secs": fit_secs}, []
for name in ["open_test", "hidden_test"]:
    df = pd.read_parquet(PROC / f"{name}.parquet")
    pred = model.predict(df[feat["features"]])
    y = df["y"].values
    results[name] = metrics(y, pred)
    pd.DataFrame({"WELL": df["WELL"], "DEPTH_MD": df["DEPTH_MD"], "y": y, "pred": pred}) \
        .to_parquet(out / f"pred_{name}.parquet", index=False)
    for w, g in pd.DataFrame({"WELL": df["WELL"], "y": y, "pred": pred}).groupby("WELL"):
        per_well_all.append({"set": name, "WELL": w, "n": len(g), **metrics(g["y"], g["pred"])})
    present = sorted(np.unique(np.concatenate([y, pred])))
    rep = classification_report(y, pred, labels=present, target_names=[IDX2NAME[i] for i in present],
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(out / f"per_class_{name}.csv")
    cm = confusion_matrix(y, pred, labels=list(range(12)))
    pd.DataFrame(cm, index=IDX2NAME, columns=IDX2NAME).to_csv(out / f"confusion_{name}.csv")
pd.DataFrame(per_well_all).to_csv(out / "per_well_scores.csv", index=False)

# Rescore the published finalist predictions on the hidden test
board = []
fs = RAW / "final_scoring"
for team in sorted(p.name for p in fs.iterdir() if p.is_dir()):
    d = pd.concat([pd.read_csv(f) for f in (fs / team).glob("*.csv")])
    board.append({"team": team, "rows": len(d),
                  "penalty_score": penalty_score(d["FORCE_2020_LITHOFACIES_LITHOLOGY"], d["prediction"]),
                  "accuracy": float((d["FORCE_2020_LITHOFACIES_LITHOLOGY"] == d["prediction"]).mean())})
board.append({"team": "THIS BASELINE", "rows": int(results["hidden_test"].get("n", 0)) or None,
              **{k: results["hidden_test"][k] for k in ["penalty_score", "accuracy"]}})
board = pd.DataFrame(board).sort_values("penalty_score", ascending=False).reset_index(drop=True)
board.index += 1
board.to_csv(out / "hidden_test_leaderboard.csv")
results["leaderboard_rank"] = int(board.index[board["team"] == "THIS BASELINE"][0])
write_json(results, out / "results.json")

pw = pd.DataFrame(per_well_all)
lines = ["# s3 blind test", "",
         f"LightGBM trained on all 98 training wells ({fit_secs} s), scored on wells it has never seen.", "",
         "| Set | Penalty score | Accuracy | Macro F1 |", "|---|---|---|---|"]
for name in ["open_test", "hidden_test"]:
    r = results[name]
    lines.append(f"| {name} | {r['penalty_score']:.4f} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
lines += ["", "Hidden test leaderboard, finalists rescored with the official function:", "",
          board.drop(columns="rows").round(4).to_markdown(), "",
          "Per-well (hidden test):", "",
          pw[pw.set == "hidden_test"].drop(columns="set").sort_values("penalty_score").round(3).to_markdown(index=False), "",
          "Per-class (hidden test):", "",
          pd.read_csv(out / "per_class_hidden_test.csv", index_col=0).round(3).to_markdown()]
(out / "report.md").write_text("\n".join(lines))
print("\n".join(lines))
