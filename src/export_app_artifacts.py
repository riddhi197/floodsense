import os, json, shutil
import pandas as pd
from xgboost import XGBClassifier

os.makedirs("app/artifacts", exist_ok=True)
model = XGBClassifier()
model.load_model("models/xgb_exp_b8_t1_u1.json")
feats = model.get_booster().feature_names
json.dump(feats, open("app/artifacts/features.json", "w"))
shutil.copy("models/xgb_exp_b8_t1_u1.json", "app/artifacts/final_model.json")

bl = pd.read_csv("data/processed/exp_blocks_b8.csv").merge(pd.read_csv("data/processed/elev_b8.csv"), on="block_id")
bl.to_csv("app/artifacts/blocks.csv", index=False)

f = pd.read_parquet("data/processed/exp_feat_b8.parquet", columns=["date", "block_id", "rain_3d", "rain_7d"])
f["month"] = f["date"].dt.month
tr = f[f["date"].dt.year <= 2007]
out = None
for col in ("rain_3d", "rain_7d"):
    s = tr.groupby(["block_id", "month"])[col].agg(["mean", "std"]).reset_index()
    s.columns = ["block_id", "month", f"{col}_mu", f"{col}_sd"]
    out = s if out is None else out.merge(s, on=["block_id", "month"])
out.to_csv("app/artifacts/rain_normals.csv", index=False)

print("features:", len(feats), feats)
print("blocks:", bl.shape, "| normals:", out.shape)
print(bl.head(3).to_string())