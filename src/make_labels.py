import numpy as np, pandas as pd

EXCL_AFTER = 3
def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2))
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))

f = pd.read_parquet("data/processed/features.parquet")
bl = pd.read_csv("data/processed/blocks.csv").sort_values("block_id").reset_index(drop=True)
em = pd.read_csv("data/processed/event_district_points.csv", parse_dates=["start", "end"])
em["end"] = em["end"].fillna(em["start"])

D = hav(em["lat"].values[:, None], em["lon"].values[:, None], bl["lat"].values[None, :], bl["lon"].values[None, :])
em["blk"], em["dist"] = D.argmin(1), D.min(1)
print("district points further than 150 km from any block (dropped):", (em["dist"] > 150).sum(), "of", len(em))
em = em[em["dist"] <= 150].drop_duplicates(["ev", "blk"])

dates = np.sort(f["date"].unique())
nd, nb = len(dates), len(bl)
pos, excl = np.zeros((nd, nb), np.int8), np.zeros((nd, nb), np.int8)
for s, e, j in zip(em["start"].values, em["end"].values, em["blk"].values):
    b = np.searchsorted(dates, s)
    en = np.searchsorted(dates, e, side="right") - 1
    pos[max(0, b - 3):b, j] = 1
    excl[b:min(nd, max(en, b) + EXCL_AFTER + 1), j] = 1

d_idx = np.searchsorted(dates, f["date"].values)
f["label"] = pos[d_idx, f["block_id"].values]
f["skip"] = excl[d_idx, f["block_id"].values]
out = f[(f["skip"] == 0) | (f["label"] == 1)].drop(columns="skip").reset_index(drop=True)
out.to_parquet("data/processed/master2.parquet")

print("\nrows:", len(out), "| flood-warning rows:", int(out.label.sum()), f"| rate: {out.label.mean()*100:.2f}%")
yr = out["date"].dt.year
per = pd.cut(yr, [1984, 2007, 2014, 2021], labels=["train 1985-2007", "val 2008-2014", "test 2015-2021"])
print(out.groupby(per, observed=True)["label"].agg(["size", "sum"]))
feats = [c for c in out.columns if c not in ("date", "block_id", "label")]
print("\ncorrelation with label:")
print(out[feats].corrwith(out["label"]).round(3).to_string())