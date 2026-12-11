import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score)
from xgboost import XGBClassifier

df = pd.read_parquet("data/processed/master2.parquet")
feats = [c for c in df.columns if c not in ("date", "block_id", "label")]
yr = df["date"].dt.year
tr, va, te = df[yr <= 2007], df[(yr >= 2008) & (yr <= 2014)], df[yr >= 2015]
Xtr, ytr, Xva, yva, Xte, yte = tr[feats], tr["label"], va[feats], va["label"], te[feats], te["label"]

def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / (pr + rc + 1e-9)
    return th[np.argmax(f1[:-1])]

def evaluate(name, p_val, p_test):
    thr = best_threshold(yva, p_val)          # threshold chosen on VALIDATION only
    pred = p_test >= thr
    print(f"\n{name}")
    print(f"  PR-AUC  : {average_precision_score(yte, p_test):.4f}   (random guessing = {yte.mean():.4f})")
    print(f"  ROC-AUC : {roc_auc_score(yte, p_test):.3f}")
    print(f"  at the chosen threshold -> precision {precision_score(yte, pred):.3f} | "
          f"recall {recall_score(yte, pred):.3f} | F1 {f1_score(yte, pred):.3f}")

# 0. naive rule: higher 7-day rain = higher risk
evaluate("Naive rule (rain_7d only)", Xva["rain_7d"].values, Xte["rain_7d"].values)

# 1. Logistic Regression
lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
lr.fit(Xtr, ytr)
evaluate("Logistic Regression", lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1])

# 2. XGBoost
spw = (ytr == 0).sum() / (ytr == 1).sum()
xgb = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
                    early_stopping_rounds=30, n_jobs=-1, random_state=42)
xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
evaluate("XGBoost", xgb.predict_proba(Xva)[:, 1], xgb.predict_proba(Xte)[:, 1])
xgb.save_model("models/xgb_ifi.json")
print("\nXGBoost feature importance:")
print(pd.Series(xgb.feature_importances_, index=feats).sort_values(ascending=False).round(3).to_string())

te = te.assign(p=xgb.predict_proba(Xte)[:, 1])
print("\nXGBoost PR-AUC per test year (flood rows, score):")
for y, gdf in te.groupby(te["date"].dt.year):
    print(y, int(gdf["label"].sum()), round(average_precision_score(gdf["label"], gdf["p"]), 3))