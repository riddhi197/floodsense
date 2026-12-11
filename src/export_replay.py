import json
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import precision_recall_curve

def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2))
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))

f = pd.read_parquet("data/processed/exp_feat_b8.parquet")
bl = pd.read_csv("data/processed/exp_blocks_b8.csv").sort_values("block_id").reset_index(drop=True)
f = f.merge(pd.read_csv("data/processed/elev_b8.csv"), on="block_id", how="left")
feats = json.load(open("app/artifacts/features.json"))
model = XGBClassifier()
model.load_model("app/artifacts/final_model.json")

# labels: same rules as run_experiment.py
em = pd.read_csv("data/processed/event_district_points.csv", parse_dates=["start", "end"])
em["end"] = em["end"].fillna(em["start"])
D = hav(em["lat"].values[:, None], em["lon"].values[:, None], bl["lat"].values[None, :], bl["lon"].values[None, :])
em["blk"], em["dist"] = D.argmin(1), D.min(1)
em = em[em["dist"] <= 150].drop_duplicates(["ev", "blk"])
dates = np.sort(f["date"].unique())
nd, nb = len(dates), len(bl)
pos, excl = np.zeros((nd, nb), np.int8), np.zeros((nd, nb), np.int8)
for s, e, j in zip(em["start"].values, em["end"].values, em["blk"].values):
    b0 = np.searchsorted(dates, s)
    en = np.searchsorted(dates, e, side="right") - 1
    pos[max(0, b0 - 3):b0, j] = 1
    excl[b0:min(nd, max(en, b0) + 4), j] = 1
d_idx = np.searchsorted(dates, f["date"].values)
f["label"] = pos[d_idx, f["block_id"].values]
f["skip"] = excl[d_idx, f["block_id"].values]
f["p"] = model.predict_proba(f[feats])[:, 1].astype("float32")

yr = f["date"].dt.year
scored = (f["skip"] == 0) | (f["label"] == 1)
va = scored & (yr >= 2008) & (yr <= 2014)
te = scored & (yr >= 2015)
pr, rc, th = precision_recall_curve(f.loc[va, "label"], f.loc[va, "p"])
thr = float(th[np.argmax((2 * pr * rc / (pr + rc + 1e-9))[:-1])])

edges = [float(x) for x in f.loc[te, "p"].quantile([0.5, 0.8, 0.95, 0.99])]
names = ["Very low", "Low", "Moderate", "High", "Very high"]
bk = np.searchsorted(edges, f.loc[te, "p"].values, side="right")
lab = f.loc[te, "label"].values
rates = [float(lab[bk == i].mean()) for i in range(5)]
counts = [int((bk == i).sum()) for i in range(5)]
meta = {"edges": edges, "names": names, "rates": rates, "counts": counts,
        "base_rate": float(lab.mean()), "thr": thr}
json.dump(meta, open("app/artifacts/meta.json", "w"), indent=1)

print(f"average chance a flood starts within 3 days (test years): {lab.mean() * 100:.2f}%\n")
print("score level | share of days | flood really started within 3 days")
for i in range(5):
    print(f"{names[i]:10s} | {counts[i] / len(lab) * 100:5.1f}%       | {rates[i] * 100:5.1f}%")

f.loc[yr >= 2015, ["date", "block_id", "p", "label", "skip"]].to_parquet("app/artifacts/replay_2015_2021.parquet")
print("\nsaved replay file and meta.json")