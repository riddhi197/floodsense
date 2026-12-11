import pandas as pd

df = pd.read_parquet("data/processed/master.parquet")
print(df.shape)

feats = [c for c in df.columns if c not in ("date", "block_id", "label")]
print("\nCorrelation of each feature with the label:")
print(df[feats].corrwith(df["label"]).round(3).to_string())

period = pd.cut(df["date"].dt.year, [1984, 2007, 2014, 2021],
                labels=["train 1985-2007", "val 2008-2014", "test 2015-2021"])
print("\nRows and flood warnings per period:")
print(df.groupby(period, observed=True)["label"].agg(["size", "sum"]))