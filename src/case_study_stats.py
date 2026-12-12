import json, numpy as np, pandas as pd

rp = pd.read_parquet("app/artifacts/replay_2015_2021.parquet")
bl = pd.read_csv("app/artifacts/blocks.csv").sort_values("block_id").reset_index(drop=True)
meta = json.load(open("app/artifacts/meta.json"))
hi, mod = meta["edges"][2], meta["edges"][1]       # High+ and Moderate+ score cut-offs
rp = rp[(rp["skip"] == 0) | (rp["label"] == 1)]

def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2))
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))

places = {"Mumbai/Konkan": (19.07, 72.88), "Chennai": (13.08, 80.27), "Guwahati": (26.14, 91.74),
          "Patna": (25.59, 85.14), "Kolkata": (22.57, 88.36), "Jaisalmer (desert)": (26.92, 70.92)}
rows = []
for name, (la, lo) in places.items():
    b = int(hav(la, lo, bl["lat"].values, bl["lon"].values).argmin())
    d = rp[rp["block_id"] == bl.block_id[b]]
    fl = d[d["label"] == 1]
    sel = d[d["p"] >= hi]
    rows.append({"place": name, "days": len(d), "flood-start days": len(fl),
                 "flood rate %": round(100 * len(fl) / len(d), 1),
                 "caught (High+) %": round(100 * (fl["p"] >= hi).mean(), 0) if len(fl) else np.nan,
                 "caught (Moderate+) %": round(100 * (fl["p"] >= mod).mean(), 0) if len(fl) else np.nan,
                 "days flagged High+ %": round(100 * len(sel) / len(d), 1),
                 "precision when High+ %": round(100 * sel["label"].mean(), 1) if len(sel) else np.nan,
                 "mean score flood days": round(fl["p"].mean(), 2) if len(fl) else np.nan,
                 "mean score other days": round(d[d["label"] == 0]["p"].mean(), 2)})
print(pd.DataFrame(rows).set_index("place").T.to_string())