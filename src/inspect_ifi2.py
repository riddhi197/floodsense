import pandas as pd

df = pd.read_csv("data/raw/ifi/India_Flood_Inventory_v3.csv", encoding="utf-8-sig")
df["start"] = pd.to_datetime(df["Start Date"], dayfirst=True, errors="coerce")
d = df[(df["start"] >= "1985-01-05") & (df["start"] <= "2021-12-31")].copy()

print("events 1985-2021:", len(d))
print("with lat/lon:", d[["Latitude", "Longitude"]].notna().all(axis=1).sum())
print("with district names:", d["Districts"].notna().sum())
print("state only (no lat/lon, no district):", (d["Latitude"].isna() & d["Districts"].isna()).sum())
print("\nby source:\n", d["Event Source"].value_counts())
print("\nmain cause:\n", d["Main Cause"].value_counts().head(8))

t = pd.DataFrame({"all": d.groupby(d.start.dt.year).size(),
                  "latlon": d[d.Latitude.notna()].groupby(d.start.dt.year).size()}).fillna(0).astype(int)
print("\nevents per year:\n", t.to_string())
print("\nsample rows with districts:")
print(d[d["Districts"].notna()][["start", "Districts", "State", "Latitude", "Longitude", "Main Cause"]].head(8).to_string())
print("\nduration (days):\n", d["Duration(Days)"].describe())