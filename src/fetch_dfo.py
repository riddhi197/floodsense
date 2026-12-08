import requests, pandas as pd
base = "https://services1.arcgis.com/AXaYBvnJsB5Q7sDF/ArcGIS/rest/services/Global_Archive_of_large_flood_events/FeatureServer"
info = requests.get(base, params={"f": "json"}, timeout=60).json()
print("layers:", [(l["id"], l["name"]) for l in info.get("layers", [])])
layer = info["layers"][0]["id"]
url = f"{base}/{layer}/query"
rows, offset = [], 0
while True:
    r = requests.get(url, params={
        "where": "1=1", "outFields": "*", "returnGeometry": "false",
        "geometry": "66.5,6.5,100,38.5", "geometryType": "esriGeometryEnvelope",
        "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
        "resultOffset": offset, "resultRecordCount": 1000, "f": "json"}, timeout=120).json()
    if "error" in r:
        print("ERROR:", r["error"]); break
    feats = r.get("features", [])
    if not feats: break
    rows += [f["attributes"] for f in feats]
    offset += len(feats)
    if not r.get("exceededTransferLimit"): break
df = pd.DataFrame(rows)
print(df.shape)
print(df.columns.tolist())
df.to_csv("data/raw/dfo_events_india_region.csv", index=False)
