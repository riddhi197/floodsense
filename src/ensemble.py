import numpy as np, pandas as pd
from scipy.stats import rankdata
from xgboost import XGBClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score)

rows = pd.read_parquet("models/lstm_rows.parquet")
master = pd.read_parquet("data/processed/master2.parquet")
feats = [c for c in master.columns if c not in ("date", "block_id", "label")]
m = rows.merge(master, on=["date", "block_id", "label"], how="left")   # keeps the LSTM row order

yr = m["date"].dt.year.values
va, te = (yr >= 2008) & (yr <= 2014), yr >= 2015
y = m["label"].values

xgb = XGBClassifier()
xgb.load_model("models/xgb_ifi.json")
px = xgb.predict_proba(m[feats])[:, 1]
pl_v, pl_t = np.load("models/pred_B_hybrid_val.npy"), np.load("models/pred_B_hybrid_test.npy")

rk = lambda a: rankdata(a) / len(a)           # put both models on the same 0-1 scale
sets = {
    "XGBoost": (px[va], px[te]),
    "LSTM hybrid": (pl_v, pl_t),
    "Ensemble (average)": ((rk(px[va]) + rk(pl_v)) / 2, (rk(px[te]) + rk(pl_t)) / 2),
}
print(f"random guessing = {y[te].mean():.4f}\n")
for name, (pv, pt) in sets.items():
    pr, rc, th = precision_recall_curve(y[va], pv)
    thr = th[np.argmax((2 * pr * rc / (pr + rc + 1e-9))[:-1])]
    pred = pt >= thr
    print(f"{name:20s} PR-AUC {average_precision_score(y[te], pt):.4f} | ROC-AUC {roc_auc_score(y[te], pt):.3f} | "
          f"precision {precision_score(y[te], pred):.3f} | recall {recall_score(y[te], pred):.3f} | F1 {f1_score(y[te], pred):.3f}")