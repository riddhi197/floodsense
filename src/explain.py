import numpy as np, pandas as pd, shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBClassifier

df = pd.read_parquet("data/processed/master2.parquet")
feats = [c for c in df.columns if c not in ("date", "block_id", "label")]
sample = df[df["date"].dt.year >= 2015].sample(5000, random_state=0)

model = XGBClassifier()
model.load_model("models/xgb_ifi.json")
sv = shap.TreeExplainer(model).shap_values(sample[feats])

plt.figure()
shap.summary_plot(sv, sample[feats], show=False)
plt.tight_layout(); plt.savefig("reports/shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()

imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
print("Mean |SHAP| (how much each feature moves the prediction):")
print(imp.round(3).to_string())

names = ["Naive rule\n(7-day rain)", "Logistic\nRegression", "LSTM\n(sequence only)", "LSTM\n(hybrid)", "XGBoost", "Ensemble"]
vals = [0.0606, 0.0827, 0.0944, 0.1168, 0.1291, 0.1320]
plt.figure(figsize=(9, 5))
bars = plt.bar(names, vals, color=["#9aa5b1"] * 3 + ["#3b82f6", "#1f3864", "#1f3864"])
plt.axhline(0.0227, color="red", ls="--", label="Random guessing (0.0227)")
for b, v in zip(bars, vals):
    plt.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center")
plt.ylabel("PR-AUC on test years 2015-2021"); plt.title("FloodSense: model comparison")
plt.legend(); plt.tight_layout(); plt.savefig("reports/model_comparison.png", dpi=150); plt.close()
print("\nsaved: reports/shap_summary.png and reports/model_comparison.png")