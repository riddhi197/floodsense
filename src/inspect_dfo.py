import pandas as pd
df = pd.read_csv("data/raw/dfo_events_india_region.csv")
print(df["COUNTRY"].value_counts().head(8))

def to_dt(s):
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s, unit="ms")
    return pd.to_datetime(s, errors="coerce")

df["BEGAN"] = to_dt(df["BEGAN"])
df["ENDED"] = to_dt(df["ENDED"])
ind = df[df["COUNTRY"].str.contains("India", case=False, na=False)].copy()
ind = ind[(ind["BEGAN"] >= "2000-01-01") & (ind["BEGAN"] < "2024-01-01")]
print("India events 2000-2023:", len(ind))
print(ind["BEGAN"].dt.year.value_counts().sort_index())
print(ind[["LAT", "LONG", "AREA", "DEAD", "DISPLACED"]].describe())
print(ind[["ID", "BEGAN", "ENDED", "LAT", "LONG", "AREA", "MAINCAUSE"]].head(8))
ind.to_csv("data/processed/dfo_india_2000_2023.csv", index=False)
