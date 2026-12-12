import pandas as pd

df = pd.read_csv("data/raw/ifi/India_Flood_Inventory_v3.csv", encoding="utf-8-sig")
df.columns = df.columns.str.strip()
df["start"] = pd.to_datetime(df["Start Date"], dayfirst=True, errors="coerce")
d = df[(df["start"] >= "1985-01-05") & (df["start"] <= "2021-12-31")].copy()
print("events 1985-2021:", len(d))

text_cols = ["Main Cause", "Location", "Description of Casualties/injured", "Extent of damage"]
num_cols = ["Severity", "Human fatality", "Human injured", "Human Displaced", "Animal Fatality", "Area Affected"]
print("\nfilled (not empty) per column:")
for c in text_cols + num_cols:
    print(f"  {c:38s} {d[c].notna().sum():5d}")

for c in num_cols:
    d[c + "_n"] = pd.to_numeric(d[c], errors="coerce")
print("\nnumbers:")
print(d[["Human fatality_n", "Human injured_n", "Human Displaced_n", "Area Affected_n"]].describe().round(1).to_string())
print("\nSeverity values:\n", d["Severity"].value_counts(dropna=False).head(8).to_string())

for c in ["Description of Casualties/injured", "Extent of damage"]:
    t = d[c].dropna().astype(str)
    print(f"\n=== {c}: {len(t)} filled | average length {t.str.len().mean():.0f} characters")
    for x in t.sample(min(6, len(t)), random_state=1):
        print("  -", x[:230].replace("\n", " "))