import pandas as pd, glob

for f in sorted(glob.glob("data/raw/ifi/*.csv")):
    df = pd.read_csv(f, encoding="latin-1")
    print("\n=====", f)
    print("shape:", df.shape)
    print("columns:", df.columns.tolist())
    print(df.head(3).to_string())
    