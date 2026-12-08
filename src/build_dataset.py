import numpy as np, pandas as pd, xarray as xr, imdlib as imd

Y0, Y1 = 1985, 2021
BLOCK = 8            # 8 grid cells x 0.25 deg = about 200 km wide blocks
MAX_R, EXCL_AFTER = 300, 7

# ---------- 1. Rainfall: grid -> 200 km blocks (one year at a time) ----------
parts = []
for y in range(Y0, Y1 + 1):
    rain = imd.open_data("rain", y, y, "yearwise", "data/raw").get_xarray()["rain"].astype("float32")
    c = rain.coarsen(lat=BLOCK, lon=BLOCK, boundary="trim")
    d = xr.Dataset({"rain_mean": c.mean(), "rain_max": c.max()}).to_dataframe().reset_index()
    parts.append(d)
    print(y, end=" ", flush=True)
df = pd.concat(parts).rename(columns={"time": "date"})
df = df[df.groupby(["lat", "lon"])["rain_mean"].transform("count") > 0]   # keep blocks inside India
df = df.sort_values(["lat", "lon", "date"]).reset_index(drop=True)
df["block_id"] = df.groupby(["lat", "lon"]).ngroup()
print("\nblocks:", df.block_id.nunique(), " rows:", len(df))

# ---------- 2. Features (only use rain up to and including today) ----------
g = df.groupby("block_id")
df["rain_1d"] = df["rain_mean"]
for w in (3, 7, 14, 30):
    df[f"rain_{w}d"] = g["rain_mean"].transform(lambda s: s.rolling(w).sum())
df["max_cell_7d"] = g["rain_max"].transform(lambda s: s.rolling(7).max())
heavy = (df["rain_max"] >= 64.5).astype(float)       # IMD "heavy rain" level
vheavy = (df["rain_max"] >= 115.6).astype(float)     # IMD "very heavy rain" level
df["heavy_days_7d"] = heavy.groupby(df["block_id"]).transform(lambda s: s.rolling(7).sum())
df["vheavy_days_3d"] = vheavy.groupby(df["block_id"]).transform(lambda s: s.rolling(3).sum())
m = df["date"].dt.month
df["month_sin"] = np.sin(2 * np.pi * m / 12)
df["month_cos"] = np.cos(2 * np.pi * m / 12)
feats = ["rain_1d", "rain_3d", "rain_7d", "rain_14d", "rain_30d", "max_cell_7d",
         "heavy_days_7d", "vheavy_days_3d", "month_sin", "month_cos", "lat", "lon"]

# ---------- 3. Flood events ----------
ev = pd.read_csv("data/raw/dfo_events_india_region.csv")
def to_dt(s):
    return pd.to_datetime(s, unit="ms") if pd.api.types.is_numeric_dtype(s) else pd.to_datetime(s, errors="coerce")
ev["BEGAN"], ev["ENDED"] = to_dt(ev["BEGAN"]), to_dt(ev["ENDED"])
is_ind = ev["COUNTRY"].str.contains("India", case=False, na=False)
is_oth = ev["OTHERCOUNT"].astype(str).str.contains("India", case=False, na=False)
print("events: India main =", is_ind.sum(), "| extra from OTHERCOUNT =", (is_oth & ~is_ind).sum())
ev = ev[is_ind | is_oth].copy()
ev = ev[(ev["BEGAN"] >= f"{Y0}-01-05") & (ev["BEGAN"] <= f"{Y1}-12-31")].dropna(subset=["BEGAN", "LAT", "LONG", "AREA"])
ev["ENDED"] = ev["ENDED"].fillna(ev["BEGAN"]).clip(lower=ev["BEGAN"])
ev["radius_km"] = np.minimum(np.sqrt(ev["AREA"] / np.pi), MAX_R)   # assumes AREA is in sq km
print("events used:", len(ev))
ev.to_csv("data/processed/dfo_events_used.csv", index=False)

# ---------- 4. Label: will a flood BEGIN in this block in the next 1-3 days? ----------
bl = df.drop_duplicates("block_id").sort_values("block_id")[["block_id", "lat", "lon"]]
dates = np.sort(df["date"].unique())
nd, nb = len(dates), len(bl)
pos, excl = np.zeros((nd, nb), np.int8), np.zeros((nd, nb), np.int8)
def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2))
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))
for _, e in ev.iterrows():
    dist = hav(e["LAT"], e["LONG"], bl["lat"].values, bl["lon"].values)
    cols = np.unique(np.append(np.where(dist <= e["radius_km"])[0], dist.argmin()))  # always include nearest block
    b = np.searchsorted(dates, np.datetime64(e["BEGAN"]))
    en = np.searchsorted(dates, np.datetime64(e["ENDED"]), side="right") - 1
    pos[np.ix_(range(max(0, b - 3), b), cols)] = 1                      # 1-3 days before the flood starts
    excl[np.ix_(range(b, min(nd, en + EXCL_AFTER + 1)), cols)] = 1      # flood ongoing / just ended: skip
d_idx = np.searchsorted(dates, df["date"].values)
df["label"] = pos[d_idx, df["block_id"].values]
df["skip"] = excl[d_idx, df["block_id"].values]

# ---------- 5. Clean, check, save ----------
df = df.dropna(subset=feats)
df = df[(df["skip"] == 0) | (df["label"] == 1)]
out = df[["date", "block_id"] + feats + ["label"]].reset_index(drop=True)
out.to_parquet("data/processed/master.parquet")
bl.to_csv("data/processed/blocks.csv", index=False)
print("\nFINAL rows:", len(out), "| flood-warning rows:", int(out.label.sum()), f"| rate: {out.label.mean()*100:.3f}%")
print("positives per year:\n", out[out.label == 1].groupby(out.date.dt.year).size().to_string())
print("\nLEAKAGE CHECK: correlation of each feature with the label (should all be small)")
print(out[feats].corrwith(out["label"]).round(3).to_string())
