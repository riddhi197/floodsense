import argparse, os, time
import numpy as np, pandas as pd, xarray as xr, imdlib as imd, requests
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score)
from xgboost import XGBClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--block", type=int, default=8)    # 8 = 200 km blocks, 4 = 100 km blocks
ap.add_argument("--terrain", type=int, default=0)  # 1 = add elevation features
ap.add_argument("--tune", type=int, default=0)     # 1 = try several XGBoost settings
a = ap.parse_args()
B, Y0, Y1, TRAIN_END = a.block, 1985, 2021, 2007

def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2))
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))

# ---------------- rainfall features (cached per block size) ----------------
def build_features():
    fp, bp = f"data/processed/exp_feat_b{B}.parquet", f"data/processed/exp_blocks_b{B}.csv"
    if os.path.exists(fp):
        return pd.read_parquet(fp), pd.read_csv(bp)
    parts = []
    for y in range(Y0, Y1 + 1):
        rain = imd.open_data("rain", y, y, "yearwise", "data/raw").get_xarray()["rain"].astype("float32")
        c = rain.coarsen(lat=B, lon=B, boundary="trim")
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
    tr = df[df["year"] <= TRAIN_END]
    for col in ("rain_3d", "rain_7d"):
        st = tr.groupby(["block_id", "month"])[col].agg(["mean", "std"]).reset_index()
        st.columns = ["block_id", "month", "mu", "sd"]
        df = df.merge(st, on=["block_id", "month"], how="left")
        df[f"z_{col}"] = (df[col] - df["mu"]) / (df["sd"] + 1.0)
        df = df.drop(columns=["mu", "sd"])
    bl = df.drop_duplicates("block_id").sort_values("block_id")[["block_id", "lat", "lon"]].reset_index(drop=True)
    D = hav(bl["lat"].values[:, None], bl["lon"].values[:, None], bl["lat"].values[None, :], bl["lon"].values[None, :])
    W = ((D <= 300) & (D > 0)).astype(float)
    W = W / np.maximum(W.sum(1, keepdims=True), 1)
    R = df.pivot(index="date", columns="block_id", values="rain_3d").fillna(0)
    N = pd.DataFrame(R.values @ W.T, index=R.index, columns=R.columns).stack().rename("nb_rain_3d").reset_index()
    df = df.merge(N, on=["date", "block_id"], how="left")
    feats = ["rain_1d", "rain_3d", "rain_7d", "rain_14d", "rain_30d", "rain_60d", "max_cell_7d", "heavy_days_7d",
             "vheavy_days_3d", "z_rain_3d", "z_rain_7d", "nb_rain_3d", "month_sin", "month_cos", "lat", "lon"]
    out = df.dropna(subset=feats)[["date", "block_id"] + feats].reset_index(drop=True)
    out[feats] = out[feats].astype("float32")
    out.to_parquet(fp); bl.to_csv(bp, index=False)
    return out, bl

# ---------------- terrain (elevation) features ----------------
def terrain(bl):
    path = f"data/processed/elev_b{B}.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    off = np.array([-1, 0, 1]) * (B * 0.25) / 3          # 3 x 3 sample points inside each block
    P = pd.DataFrame([(b, la + dy, lo + dx) for b, la, lo in zip(bl.block_id, bl.lat, bl.lon) for dy in off for dx in off],
                     columns=["block_id", "plat", "plon"])
    el = []
    for i in range(0, len(P), 100):
        ch = P.iloc[i:i + 100]
        for attempt in range(5):
            try:
                r = requests.get("https://api.open-meteo.com/v1/elevation", timeout=60, params={
                    "latitude": ",".join(f"{x:.4f}" for x in ch.plat),
                    "longitude": ",".join(f"{x:.4f}" for x in ch.plon)})
                r.raise_for_status()
                el += r.json()["elevation"]
                break
            except Exception as e:
                print("retry", i, e); time.sleep(3 * (attempt + 1))
        else:
            raise SystemExit("Elevation download failed. Run the same command again in a few minutes.")
        time.sleep(0.3)
    assert len(el) == len(P)
    P["elev"] = el
    t = P.groupby("block_id")["elev"].agg(elev_mean="mean", elev_std="std", elev_min="min", elev_max="max").reset_index()
    t["elev_range"] = t["elev_max"] - t["elev_min"]
    t = t.drop(columns="elev_max")
    t.to_csv(path, index=False)
    return t

f, bl = build_features()
feats = [c for c in f.columns if c not in ("date", "block_id")]
if a.terrain:
    t = terrain(bl)
    f = f.merge(t, on="block_id", how="left")
    feats += [c for c in t.columns if c != "block_id"]
print(f"\nblocks: {len(bl)} | features: {len(feats)}")

# ---------------- labels from IFI districts ----------------
em = pd.read_csv("data/processed/event_district_points.csv", parse_dates=["start", "end"])
em["end"] = em["end"].fillna(em["start"])
D = hav(em["lat"].values[:, None], em["lon"].values[:, None], bl["lat"].values[None, :], bl["lon"].values[None, :])
em["blk"], em["dist"] = D.argmin(1), D.min(1)
em = em[em["dist"] <= 18.75 * B].drop_duplicates(["ev", "blk"])
dates = np.sort(f["date"].unique())
nd, nb = len(dates), len(bl)
pos, excl = np.zeros((nd, nb), np.int8), np.zeros((nd, nb), np.int8)
for s, e, j in zip(em["start"].values, em["end"].values, em["blk"].values):
    b0 = np.searchsorted(dates, s)
    en = np.searchsorted(dates, e, side="right") - 1
    pos[max(0, b0 - 3):b0, j] = 1
    excl[b0:min(nd, max(en, b0) + 4), j] = 1
d_idx = np.searchsorted(dates, f["date"].values)
f["label"] = pos[d_idx, f["block_id"].values]
f["skip"] = excl[d_idx, f["block_id"].values]
m = f[(f["skip"] == 0) | (f["label"] == 1)].reset_index(drop=True)

# ---------------- train and evaluate ----------------
yr = m["date"].dt.year.values
tr, va, te = yr <= TRAIN_END, (yr >= 2008) & (yr <= 2014), yr >= 2015
X, y = m[feats], m["label"].values
spw = (y[tr] == 0).sum() / (y[tr] == 1).sum()

def fit(p):
    mdl = XGBClassifier(n_estimators=500, learning_rate=p[0], max_depth=p[1], min_child_weight=p[2],
                        subsample=0.8, colsample_bytree=p[3], scale_pos_weight=spw, eval_metric="aucpr",
                        early_stopping_rounds=30, n_jobs=-1, random_state=42, tree_method="hist")
    mdl.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return mdl, average_precision_score(y[va], mdl.predict_proba(X[va])[:, 1])

grid = [(0.05, 4, 1, 0.8)]
if a.tune:
    grid += [(0.03, 6, 5, 0.7), (0.05, 6, 10, 0.8), (0.03, 8, 20, 0.7), (0.05, 5, 5, 0.6),
             (0.1, 4, 1, 0.8), (0.03, 7, 10, 0.6), (0.05, 3, 1, 1.0)]
best = None
for p in grid:
    mdl, v = fit(p)
    print(f"  settings (lr, depth, min_child, colsample) = {p} -> validation PR-AUC {v:.4f}", flush=True)
    if best is None or v > best[0]:
        best = (v, p, mdl)
v, p, mdl = best
pv, pt = mdl.predict_proba(X[va])[:, 1], mdl.predict_proba(X[te])[:, 1]
pr, rc, th = precision_recall_curve(y[va], pv)
thr = th[np.argmax((2 * pr * rc / (pr + rc + 1e-9))[:-1])]
pred = pt >= thr
base = y[te].mean()
ap_t = average_precision_score(y[te], pt)
print(f"\n===== RESULT: block={B} (~{B * 25} km) | terrain={a.terrain} | tune={a.tune} =====")
print(f"rows {len(m)} | flood rate {y.mean() * 100:.2f}% | test flood rate (random level) {base:.4f}")
print(f"test PR-AUC {ap_t:.4f} | LIFT = {ap_t / base:.2f}x random | ROC-AUC {roc_auc_score(y[te], pt):.3f}")
print(f"precision {precision_score(y[te], pred):.3f} | recall {recall_score(y[te], pred):.3f} | F1 {f1_score(y[te], pred):.3f}")
print("top features:", ", ".join(pd.Series(mdl.feature_importances_, index=feats).sort_values(ascending=False).index[:6]))
mdl.save_model(f"models/xgb_exp_b{B}_t{a.terrain}_u{a.tune}.json")