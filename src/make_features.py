import numpy as np, pandas as pd, xarray as xr, imdlib as imd

Y0, Y1, BLOCK, TRAIN_END = 1985, 2021, 8, 2007

def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2))
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))

parts = []
for y in range(Y0, Y1 + 1):
    rain = imd.open_data("rain", y, y, "yearwise", "data/raw").get_xarray()["rain"].astype("float32")
    c = rain.coarsen(lat=BLOCK, lon=BLOCK, boundary="trim")
    parts.append(xr.Dataset({"rain_mean": c.mean(), "rain_max": c.max()}).to_dataframe().reset_index())
    print(y, end=" ", flush=True)
df = pd.concat(parts).rename(columns={"time": "date"})
df = df[df.groupby(["lat", "lon"])["rain_mean"].transform("count") > 0]
df = df.sort_values(["lat", "lon", "date"]).reset_index(drop=True)
df["block_id"] = df.groupby(["lat", "lon"]).ngroup()

g = df.groupby("block_id")
df["rain_1d"] = df["rain_mean"]
for w in (3, 7, 14, 30, 60):
    df[f"rain_{w}d"] = g["rain_mean"].transform(lambda s: s.rolling(w).sum())
df["max_cell_7d"] = g["rain_max"].transform(lambda s: s.rolling(7).max())
df["heavy_days_7d"] = (df["rain_max"] >= 64.5).astype(float).groupby(df["block_id"]).transform(lambda s: s.rolling(7).sum())
df["vheavy_days_3d"] = (df["rain_max"] >= 115.6).astype(float).groupby(df["block_id"]).transform(lambda s: s.rolling(3).sum())
df["month"], df["year"] = df["date"].dt.month, df["date"].dt.year
df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

# rain compared with this block's own normal (normal learned from TRAIN years only)
tr = df[df["year"] <= TRAIN_END]
for col in ("rain_3d", "rain_7d"):
    st = tr.groupby(["block_id", "month"])[col].agg(["mean", "std"]).reset_index()
    st.columns = ["block_id", "month", "mu", "sd"]
    df = df.merge(st, on=["block_id", "month"], how="left")
    df[f"z_{col}"] = (df[col] - df["mu"]) / (df["sd"] + 1.0)
    df = df.drop(columns=["mu", "sd"])

# average 3-day rain of neighbouring blocks (within 300 km)
bl = df.drop_duplicates("block_id").sort_values("block_id")[["block_id", "lat", "lon"]].reset_index(drop=True)
D = hav(bl["lat"].values[:, None], bl["lon"].values[:, None], bl["lat"].values[None, :], bl["lon"].values[None, :])
W = ((D <= 300) & (D > 0)).astype(float)
W = W / np.maximum(W.sum(1, keepdims=True), 1)
R = df.pivot(index="date", columns="block_id", values="rain_3d").fillna(0)
N = pd.DataFrame(R.values @ W.T, index=R.index, columns=R.columns).stack().rename("nb_rain_3d").reset_index()
df = df.merge(N, on=["date", "block_id"], how="left")

feats = ["rain_1d", "rain_3d", "rain_7d", "rain_14d", "rain_30d", "rain_60d", "max_cell_7d",
         "heavy_days_7d", "vheavy_days_3d", "z_rain_3d", "z_rain_7d", "nb_rain_3d",
         "month_sin", "month_cos", "lat", "lon"]
out = df.dropna(subset=feats)[["date", "block_id"] + feats].reset_index(drop=True)
out.to_parquet("data/processed/features.parquet")
bl.to_csv("data/processed/blocks.csv", index=False)
print("\nfeatures saved:", out.shape, "| blocks:", len(bl))