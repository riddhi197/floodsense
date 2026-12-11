import requests, zipfile, io, os
import pandas as pd, geopandas as gpd

url = "https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_IND_2.json.zip"
os.makedirs("data/raw/districts", exist_ok=True)
r = requests.get(url, timeout=600)
r.raise_for_status()
zipfile.ZipFile(io.BytesIO(r.content)).extractall("data/raw/districts")
print("files:", os.listdir("data/raw/districts"))

g = gpd.read_file("data/raw/districts/gadm41_IND_2.json")
pt = g.geometry.representative_point()        # a point guaranteed to lie inside each district
out = pd.DataFrame({"state": g["NAME_1"], "district": g["NAME_2"], "lat": pt.y, "lon": pt.x})
out.to_csv("data/processed/district_points.csv", index=False)
print(len(out), "districts")
print(out.head())