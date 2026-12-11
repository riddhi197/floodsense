import re, difflib
import pandas as pd

norm = lambda s: re.sub(r"[^a-z]", "", str(s).lower())
ALIAS = {
 "bengalururural": "bangalorerural", "bengaluruurban": "bangaloreurban", "belagavi": "belgaum",
 "ballari": "bellary", "mysuru": "mysore", "kalaburagi": "gulbarga", "beedar": "bidar",
 "beed": "bid", "dharashiv": "osmanabad", "ayodhya": "faizabad", "prayagraj": "allahabad",
 "hooghly": "hugli", "howrah": "haora", "coochbehar": "kochbihar", "boudh": "baudh",
 "newnewdelhi": "newdelhi", "gangtok": "eastsikkim", "gyalshing": "westsikkim",
 "namchi": "southsikkim", "mangan": "northsikkim",
 "biswanath": "sonitpur", "majuli": "jorhat", "charaideo": "sivasagar", "hojai": "nagaon",
}

pts = pd.read_csv("data/processed/district_points.csv")
pts["dn"], pts["sn"] = pts["district"].map(norm), pts["state"].map(norm)

ifi = pd.read_csv("data/raw/ifi/India_Flood_Inventory_v3.csv", encoding="utf-8-sig")
ifi["start"] = pd.to_datetime(ifi["Start Date"], dayfirst=True, errors="coerce")
ifi["end"] = pd.to_datetime(ifi["End Date"], dayfirst=True, errors="coerce")
d = ifi[(ifi["start"] >= "1985-01-05") & (ifi["start"] <= "2021-12-31") & ifi["Districts"].notna()]

# one row per (event, district name)
m = d[["start", "end", "State", "Districts"]].copy()
m["ev"] = m.index
m["raw"] = m["Districts"].astype(str).str.split(",")
m = m.explode("raw")
m["raw"] = m["raw"].str.strip()
m = m[m["raw"] != ""].reset_index(drop=True)

def best(n, cand, cutoff):
    names = cand["dn"].tolist()
    if n in names:
        return cand.index[names.index(n)], "exact"
    sub = [x for x in names if len(x) >= 5 and (x in n or n in x)]
    if sub and len(n) >= 5:
        x = max(sub, key=len)
        return cand.index[names.index(x)], "contains"
    h = difflib.get_close_matches(n, names, n=1, cutoff=cutoff)
    if h:
        return cand.index[names.index(h[0])], "fuzzy"
    return None, None

cache = {}
def match(state, raw):
    key = (state, raw)
    if key in cache:
        return cache[key]
    n = norm(raw)
    n = ALIAS.get(n, n)
    sset = {norm(x) for x in str(state).split(",")}
    idx, how = best(n, pts[pts["sn"].isin(sset)], 0.8)
    if idx is None:                              # fallback: search all of India, stricter
        idx, how = best(n, pts, 0.9)
        how = "fallback" if idx is not None else None
    cache[key] = (idx, how)
    return cache[key]

res = [match(s, r) for s, r in zip(m["State"], m["raw"])]
m["pt"] = [r[0] for r in res]
m["how"] = [r[1] for r in res]
m["lat"] = m["pt"].map(pts["lat"])
m["lon"] = m["pt"].map(pts["lon"])
m["matched_district"] = m["pt"].map(pts["district"])

print("district mentions:", len(m))
print("matched:", m["pt"].notna().sum(), f"({m['pt'].notna().mean()*100:.1f}%)")
print(m["how"].value_counts(dropna=False).to_string())
print("\nevents with at least one matched district:", m[m.pt.notna()]["ev"].nunique(), "of", m["ev"].nunique())
print("\nTop unmatched names:")
print(m[m.pt.isna()].groupby(["State", "raw"]).size().sort_values(ascending=False).head(25).to_string())
print("\nSample matches (check these look right):")
print(m[m.pt.notna()].sample(12, random_state=1)[["State", "raw", "matched_district", "how"]].to_string())

m[m.pt.notna()][["ev", "start", "end", "State", "raw", "matched_district", "lat", "lon"]].to_csv(
    "data/processed/event_district_points.csv", index=False)