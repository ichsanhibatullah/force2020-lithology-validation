"""s6: SHAP explanations.
1. Global importance of the final model (mean |SHAP| over classes) on a stratified hidden-test sample.
2. Per-class beeswarms for key lithologies.
3. The halite case in well 17/4-1: why the baseline said shale vs what the final model uses.
"""
import json
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import PROC, OUT, IDX2NAME, stage_dir, write_json
from featuresets import add_wellnorm

out = stage_dir("s6_shap")
final = joblib.load(OUT / "s5_final_test" / "final_model.joblib")
fm, ff = final["model"], final["features"]
bm = joblib.load(OUT / "s3_blind_test" / "lgbm_all_train.joblib")
bf = json.loads((PROC / "features.json").read_text())["features"]

h = add_wellnorm(pd.read_parquet(PROC / "hidden_test.parquet"))
sample = h.groupby("y", group_keys=False).apply(lambda g: g.sample(min(len(g), 400), random_state=0))


def shap3d(model, X):
    sv = np.asarray(shap.TreeExplainer(model).shap_values(X))
    return sv if sv.shape[0] == len(X) else np.moveaxis(sv, 0, -1)  # -> [n, features, classes]


sv = shap3d(fm, sample[ff])
cls = list(fm.classes_)
imp = pd.Series(np.abs(sv).mean(axis=(0, 2)), index=ff).sort_values(ascending=False)
imp.to_csv(out / "global_importance.csv", header=["mean_abs_shap"])
fig, ax = plt.subplots(figsize=(7, 7))
imp.head(20)[::-1].plot.barh(ax=ax, color="#3b6ea5")
ax.set_xlabel("mean |SHAP| (averaged over lithology classes)"); ax.set_title("Final model: top 20 features (hidden-test sample)")
fig.tight_layout(); fig.savefig(out / "global_importance.png", dpi=150); plt.close(fig)

for name in ["Sandstone", "Shale", "Limestone", "Halite", "Marl"]:
    k = cls.index(IDX2NAME.index(name))
    shap.summary_plot(sv[:, :, k], sample[ff], max_display=12, show=False)
    plt.title(f"SHAP for class: {name}"); plt.tight_layout()
    plt.savefig(out / f"beeswarm_{name.lower()}.png", dpi=150); plt.close()

# Halite in 17/4-1: compare what pushes the prediction towards Shale vs Halite
hal = h[(h.WELL == "17/4-1") & (h.y == IDX2NAME.index("Halite"))].sample(400, random_state=0)
case = {}
for tag, model, feats in [("baseline", bm, bf), ("final", fm, ff)]:
    s = shap3d(model, hal[feats])
    c = list(model.classes_)
    p = model.predict_proba(hal[feats])
    margin = (s[:, :, c.index(7)] - s[:, :, c.index(2)]).mean(0)  # + favours Halite, - favours Shale
    m = pd.Series(margin, index=feats).sort_values()
    case[tag] = {"mean_p_halite": float(p[:, c.index(7)].mean()), "mean_p_shale": float(p[:, c.index(2)].mean()),
                 "top_towards_shale": m.head(6).round(3).to_dict(), "top_towards_halite": m.tail(6)[::-1].round(3).to_dict()}
    fig, ax = plt.subplots(figsize=(7, 5))
    top = pd.concat([m.head(6), m.tail(6)])
    top.plot.barh(ax=ax, color=["#c0504d" if v < 0 else "#4f81bd" for v in top])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("mean SHAP(Halite) - SHAP(Shale)   (left = pushes to Shale)")
    ax.set_title(f"{tag} model on true halite, well 17/4-1 (mean P(halite) = {case[tag]['mean_p_halite']:.2f})")
    fig.tight_layout(); fig.savefig(out / f"halite_17_4-1_{tag}.png", dpi=150); plt.close(fig)
write_json(case, out / "halite_case.json")

lines = ["# s6 SHAP", "", "Global importance (top 15, final model):", "", imp.head(15).round(4).to_frame("mean |SHAP|").to_markdown(), "",
         "Halite in well 17/4-1 (400 true-halite samples):", ""]
for tag, r in case.items():
    lines += [f"**{tag}**: mean P(halite) {r['mean_p_halite']:.2f}, mean P(shale) {r['mean_p_shale']:.2f}",
              f"- pushes towards shale: {r['top_towards_shale']}", f"- pushes towards halite: {r['top_towards_halite']}", ""]
lines += ["Plots: global_importance.png, beeswarm_*.png, halite_17_4-1_baseline.png, halite_17_4-1_final.png"]
(out / "report.md").write_text("\n".join(lines))
print("\n".join(lines))
