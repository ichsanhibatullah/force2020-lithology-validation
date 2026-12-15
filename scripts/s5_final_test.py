"""s5: train the variant chosen in s4 on all 98 wells and score open + hidden test once."""
import json
import time
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import classification_report, confusion_matrix
from common import PROC, RAW, OUT, LGB_PARAMS, IDX2NAME, metrics, penalty_score, stage_dir, write_json
from featuresets import variant, add_wellnorm, class_weights, penalty_decode

out = stage_dir("s5_final_test")
best = json.loads((OUT / "s4_model_selection" / "best.json").read_text())
name, decode = best["best_variant"], best["best_decode"]
feats, cats, cw = variant(name)

train = add_wellnorm(pd.read_parquet(PROC / "train.parquet"))
t0 = time.time()
model = lgb.LGBMClassifier(**LGB_PARAMS)
model.fit(train[feats], train["y"], categorical_feature=cats,
          sample_weight=class_weights(train["y"].values) if cw else None)
joblib.dump({"model": model, "features": feats, "variant": name, "decode": decode}, out / "final_model.joblib")
res = {"variant": name, "decode": decode, "fit_secs": round(time.time() - t0)}

s3 = json.loads((OUT / "s3_blind_test" / "results.json").read_text())
per_well = []
for s in ["open_test", "hidden_test"]:
    df = add_wellnorm(pd.read_parquet(PROC / f"{s}.parquet"))
    p = model.predict_proba(df[feats])
    pred_arg = model.classes_[p.argmax(1)]
    pred_pen = penalty_decode(p, model.classes_)
    pred = pred_pen if decode == "penalty_decode" else pred_arg
    y = df["y"].values
    res[s] = {"selected": metrics(y, pred), "argmax": metrics(y, pred_arg),
              "penalty_decode": metrics(y, pred_pen), "baseline_s3": s3[s]}
    pd.DataFrame({"WELL": df["WELL"], "DEPTH_MD": df["DEPTH_MD"], "y": y, "pred": pred}).to_parquet(out / f"pred_{s}.parquet", index=False)
    base = pd.read_parquet(OUT / "s3_blind_test" / f"pred_{s}.parquet")
    for w, g in pd.DataFrame({"WELL": df["WELL"], "y": y, "pred": pred}).groupby("WELL"):
        b = base[base.WELL == w]
        per_well.append({"set": s, "WELL": w, "n": len(g), "baseline_penalty": penalty_score(b["y"], b["pred"]),
                         "final_penalty": penalty_score(g["y"], g["pred"]), "final_accuracy": float((g["y"] == g["pred"]).mean())})
    present = sorted(np.unique(np.concatenate([y, pred])))
    pd.DataFrame(classification_report(y, pred, labels=present, target_names=[IDX2NAME[i] for i in present],
                                       output_dict=True, zero_division=0)).T.to_csv(out / f"per_class_{s}.csv")
    pd.DataFrame(confusion_matrix(y, pred, labels=list(range(12))), index=IDX2NAME, columns=IDX2NAME).to_csv(out / f"confusion_{s}.csv")
pw = pd.DataFrame(per_well)
pw.to_csv(out / "per_well_scores.csv", index=False)

board = pd.read_csv(OUT / "s3_blind_test" / "hidden_test_leaderboard.csv", index_col=0)
board = board[board.team != "THIS BASELINE"][["team", "penalty_score", "accuracy"]]
board = pd.concat([board, pd.DataFrame([
    {"team": "OUR BASELINE (s3)", "penalty_score": s3["hidden_test"]["penalty_score"], "accuracy": s3["hidden_test"]["accuracy"]},
    {"team": f"OUR FINAL ({name}, {decode})", **{k: res["hidden_test"]["selected"][k] for k in ["penalty_score", "accuracy"]}}])])
board = board.sort_values("penalty_score", ascending=False).reset_index(drop=True)
board.index += 1
board.to_csv(out / "hidden_test_leaderboard.csv")
res["leaderboard_rank"] = int(board.index[board.team.str.startswith("OUR FINAL")][0])
write_json(res, out / "results.json")

lines = [f"# s5 final test: {name} + {decode}", "", f"Trained once on all 98 wells ({res['fit_secs']} s). Test sets scored once.", "",
         "| Set | Model | Penalty | Accuracy | Macro F1 |", "|---|---|---|---|---|"]
for s in ["open_test", "hidden_test"]:
    for tag in ["baseline_s3", "argmax", "penalty_decode"]:
        r = res[s][tag]
        lines.append(f"| {s} | {tag} | {r['penalty_score']:.4f} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} |")
lines += ["", f"Hidden-test rank: {res['leaderboard_rank']} of {len(board)}", "", board.round(4).to_markdown(), "",
          "Per well:", "", pw.round(3).to_markdown(index=False), "", "Per class (hidden test):", "",
          pd.read_csv(out / "per_class_hidden_test.csv", index_col=0).round(3).to_markdown()]
(out / "report.md").write_text("\n".join(lines))
print("\n".join(lines))
