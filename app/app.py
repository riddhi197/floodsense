import json, time, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, requests, streamlit as st, pydeck as pdk, shap
from xgboost import XGBClassifier

ART = Path(__file__).parent / "artifacts"
st.set_page_config(page_title="FloodSense India", layout="wide")
COLORS = [[70, 170, 90], [160, 205, 80], [250, 205, 50], [240, 125, 40], [200, 30, 30]]
OFFS = [(-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5)]   # 4 sample points per 200 km block


@st.cache_resource
def load():
    model = XGBClassifier()
    model.load_model(str(ART / "final_model.json"))
    feats = json.load(open(ART / "features.json"))
    blocks = pd.read_csv(ART / "blocks.csv").sort_values("block_id").reset_index(drop=True)
    normals = pd.read_csv(ART / "rain_normals.csv")
    meta = json.load(open(ART / "meta.json"))
    return model, feats, blocks, normals, meta, shap.TreeExplainer(model)


@st.cache_resource
def load_replay():
    return pd.read_parquet(ART / "replay_2015_2021.parquet")


def hav(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2))
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(h))


def bucket(p, meta):
    return np.searchsorted(meta["edges"], p, side="right")


def nearest_block(blocks, lat, lon):
    d = hav(lat, lon, blocks["lat"].values, blocks["lon"].values)
    return int(d.argmin()), float(d.min())


def say_risk(p, meta):
    i = int(bucket(p, meta))
    return (f"**{meta['names'][i]}** risk. In 2015-2021, when a block scored at this level, a flood started "
            f"within 3 days in about **{meta['rates'][i] * 100:.0f}%** of cases "
            f"(average block-day: {meta['base_rate'] * 100:.1f}%).")


def draw_map(df, ring=None):
    d = df.copy()
    d["color"] = d["bucket"].map(lambda i: COLORS[int(i)])
    layers = [pdk.Layer("ScatterplotLayer", data=d.to_dict("records"), get_position="[lon, lat]",
                        get_fill_color="color", get_radius=100000, opacity=0.6, pickable=True)]
    if ring is not None and len(ring):
        layers.append(pdk.Layer("ScatterplotLayer", data=ring[["lat", "lon"]].to_dict("records"),
                                get_position="[lon, lat]", get_radius=105000, stroked=True, filled=False,
                                get_line_color=[0, 0, 0], line_width_min_pixels=3))
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=22.5, longitude=80, zoom=3.4),
                             tooltip={"text": "{name}\nrisk: {level}"}))


# ---------------- live data ----------------
@st.cache_data(ttl=3 * 3600, show_spinner=False)
def fetch_live(coords):
    pts = [(la + dy, lo + dx) for la, lo in coords for dy, dx in OFFS]
    series, days = [], None
    for i in range(0, len(pts), 50):
        ch = pts[i:i + 50]
        for attempt in range(4):
            try:
                r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=60, params={
                    "latitude": ",".join(f"{a:.3f}" for a, _ in ch), "longitude": ",".join(f"{b:.3f}" for _, b in ch),
                    "daily": "precipitation_sum", "past_days": 60, "forecast_days": 1, "timezone": "Asia/Kolkata"})
                r.raise_for_status()
                js = r.json()
                break
            except Exception:
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError("Could not reach the weather service (Open-Meteo). Wait a minute and try again.")
        js = js if isinstance(js, list) else [js]
        series += [np.array([v if v is not None else 0.0 for v in x["daily"]["precipitation_sum"]], float) for x in js]
        days = js[0]["daily"]["time"]
        time.sleep(0.4)
    arr = np.array(series).reshape(len(coords), 4, -1)
    return days[:-1], arr[:, :, :-1]          # drop today (incomplete day)


def live_features(blocks, normals, rm, rx, asof):
    f = pd.DataFrame({"block_id": blocks["block_id"].values})
    f["rain_1d"] = rm[:, -1]
    for w in (3, 7, 14, 30, 60):
        f[f"rain_{w}d"] = rm[:, -w:].sum(1)
    f["max_cell_7d"] = rx[:, -7:].max(1)
    f["heavy_days_7d"] = (rx[:, -7:] >= 64.5).sum(1)
    f["vheavy_days_3d"] = (rx[:, -3:] >= 115.6).sum(1)
    mo = asof.month
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)
    f["lat"], f["lon"] = blocks["lat"].values, blocks["lon"].values
    nm = normals[normals["month"] == mo].set_index("block_id").reindex(blocks["block_id"])
    f["z_rain_3d"] = (f["rain_3d"].values - nm["rain_3d_mu"].values) / (nm["rain_3d_sd"].values + 1.0)
    f["z_rain_7d"] = (f["rain_7d"].values - nm["rain_7d_mu"].values) / (nm["rain_7d_sd"].values + 1.0)
    D = hav(blocks["lat"].values[:, None], blocks["lon"].values[:, None], blocks["lat"].values[None, :], blocks["lon"].values[None, :])
    W = ((D <= 300) & (D > 0)).astype(float)
    W = W / np.maximum(W.sum(1, keepdims=True), 1)
    f["nb_rain_3d"] = W @ f["rain_3d"].values
    for c in ("elev_mean", "elev_std", "elev_min", "elev_range"):
        f[c] = blocks[c].values
    return f


model, feats, blocks, normals, meta, explainer = load()

st.title("FloodSense India")
st.caption("Research prototype: flood-onset risk per 200 km block of India, from rainfall patterns (XGBoost, trained on IMD rainfall 1985-2007).")
st.info("This is not an official warning system. Flood labels come from IMD's India Flood Inventory (district-level reports), "
        "so small or unreported floods are missing. Live rain comes from the Open-Meteo weather service, "
        "which differs from the IMD grid the model learned from, so live scores are rougher than Replay scores.")
tab1, tab2, tab3, tab4, tab5 = st.tabs(["Live forecast", "Replay a past date", "Mumbai / Konkan case study", "Satellite flood map", "Damage report severity (NLP)"])# ---------------- TAB 1: live ----------------
with tab1:
    st.write("Pulls the last 60 days of rain for all of India and scores the chance that a flood starts in each block within the next 1-3 days.")
    if st.button("Fetch live rainfall and score India"):
        try:
            with st.spinner("Downloading rainfall (about 1 minute)..."):
                days, arr = fetch_live(tuple(zip(blocks["lat"].round(4), blocks["lon"].round(4))))
            asof = pd.Timestamp(days[-1])
            F = live_features(blocks, normals, arr.mean(1), arr.max(1), asof)
            X = F[feats]
            st.session_state["live"] = (asof, X, model.predict_proba(X)[:, 1])
        except Exception as e:
            st.error(str(e))
    if "live" in st.session_state:
        asof, X, p = st.session_state["live"]
        out = blocks[["block_id", "lat", "lon"]].copy()
        out["score"], out["bucket"] = p, bucket(p, meta)
        out["level"] = out["bucket"].map(lambda i: meta["names"][int(i)])
        out["name"] = out.apply(lambda r: f"block near {r.lat:.1f}N, {r.lon:.1f}E", axis=1)
        st.success(f"Rain data up to {asof.date()}. Risk is for a flood starting in the 3 days after that.")
        draw_map(out)
        c1, c2 = st.columns([1, 1])
        with c1:
            st.subheader("Check a place")
            lat = st.number_input("Latitude", value=19.07, format="%.2f", key="llat")
            lon = st.number_input("Longitude", value=72.88, format="%.2f", key="llon")
            i, km = nearest_block(blocks, lat, lon)
            st.write(f"Nearest block centre: {blocks.lat[i]:.2f}N, {blocks.lon[i]:.2f}E ({km:.0f} km away)")
            st.write(say_risk(p[i], meta))
            r = X.iloc[i]
            st.write(f"Last 3 days rain: {r.rain_3d:.0f} mm | heaviest 7-day cell rain: {r.max_cell_7d:.0f} mm/day | elevation: {r.elev_mean:.0f} m")
        with c2:
            st.subheader("Why this score?")
            sv = explainer.shap_values(X.iloc[[i]])[0]
            contrib = pd.Series(sv, index=feats)
            contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)
            st.bar_chart(contrib)
            st.caption("Bars to the right push the risk up, to the left push it down.")
        st.subheader("Top 10 blocks right now")
        top = out.sort_values("score", ascending=False).head(10)[["name", "level", "score"]]
        st.dataframe(top.reset_index(drop=True))

# ---------------- TAB 2: replay ----------------
with tab2:
    rp = load_replay()
    st.write("Pick any date in 2015-2021 (these years were never used for training). Colours show what the model predicted that day; black rings show blocks where a flood **actually started within the next 3 days**.")
    d = st.date_input("Date", value=dt.date(2019, 8, 8), min_value=dt.date(2015, 1, 1), max_value=dt.date(2021, 12, 31))
    day = rp[rp["date"] == pd.Timestamp(d)].merge(blocks[["block_id", "lat", "lon"]], on="block_id")
    if day.empty:
        st.warning("No data for this date.")
    else:
        day["bucket"] = bucket(day["p"].values, meta)
        day["level"] = day["bucket"].map(lambda i: meta["names"][int(i)])
        day["name"] = day.apply(lambda r: f"block near {r.lat:.1f}N, {r.lon:.1f}E", axis=1)
        hit = day[day["label"] == 1]
        draw_map(day, ring=hit)
        top10 = day.sort_values("p", ascending=False).head(10)
        st.write(f"Flood started within 3 days in **{len(hit)}** blocks. The model rated **{int((hit['bucket'] >= 3).sum())}** of them High or Very high. "
                 f"Of its 10 highest-scored blocks, **{int((top10['label'] == 1).sum())}** really had a flood start.")
        st.dataframe(top10[["name", "level", "p", "label"]].rename(columns={"p": "score", "label": "flood started (1=yes)"}).reset_index(drop=True))

# ---------------- TAB 3: case study ----------------
with tab3:
    rp = load_replay()
    st.write("How well did the model follow real flood reports around one place? Default is Mumbai (the block also covers part of the Konkan coast).")
    c1, c2, c3 = st.columns(3)
    lat = c1.number_input("Latitude", value=19.07, format="%.2f", key="clat")
    lon = c2.number_input("Longitude", value=72.88, format="%.2f", key="clon")
    yr = c3.selectbox("Year", list(range(2015, 2022)), index=4)
    i, km = nearest_block(blocks, lat, lon)
    st.write(f"Block centred at {blocks.lat[i]:.2f}N, {blocks.lon[i]:.2f}E ({km:.0f} km from your point). It is about 200 km wide, so it holds many districts.")
    ts = rp[(rp["block_id"] == blocks.block_id[i]) & (rp["date"].dt.year == yr) & (rp["date"].dt.month.between(6, 10))].sort_values("date")
    if ts.empty:
        st.warning("No data for this block and year.")
    else:
        ts = ts.assign(level=bucket(ts["p"].values, meta))
        st.line_chart(ts.set_index("date")["p"].rename("model score"))
        flagged = ts[ts["label"] == 1]
        if flagged.empty:
            st.write(f"No flood-start reports in this block for June-October {yr}.")
        else:
            st.write(f"Days when a flood started within the next 3 days (from IMD reports), June-October {yr}:")
            show = flagged[["date", "p", "level"]].copy()
            show["level"] = show["level"].map(lambda k: meta["names"][int(k)])
            show["date"] = show["date"].dt.date
            st.dataframe(show.rename(columns={"p": "model score", "level": "model rated it"}).reset_index(drop=True))
        st.caption(f"The model scored {int((ts['level'] >= 3).sum())} of {len(ts)} days in this period High or Very high.")

        # ---------------- TAB 4: satellite flood map ----------------
SAT = ART / "app_sat"


@st.cache_resource
def load_unet():
    import torch, torch.nn as nn

    class Block(nn.Module):
        def __init__(s, i, o):
            super().__init__()
            s.f = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
        def forward(s, x):
            return s.f(x)

    class UNet(nn.Module):
        def __init__(s, cin, base=32):
            super().__init__()
            c = [base, base * 2, base * 4, base * 8]
            s.e1, s.e2, s.e3, s.b = Block(cin, c[0]), Block(c[0], c[1]), Block(c[1], c[2]), Block(c[2], c[3])
            s.pool = nn.MaxPool2d(2)
            s.u3, s.d3 = nn.ConvTranspose2d(c[3], c[2], 2, 2), Block(c[3], c[2])
            s.u2, s.d2 = nn.ConvTranspose2d(c[2], c[1], 2, 2), Block(c[2], c[1])
            s.u1, s.d1 = nn.ConvTranspose2d(c[1], c[0], 2, 2), Block(c[1], c[0])
            s.out = nn.Conv2d(c[0], 1, 1)
        def forward(s, x):
            e1 = s.e1(x); e2 = s.e2(s.pool(e1)); e3 = s.e3(s.pool(e2)); b = s.b(s.pool(e3))
            d3 = s.d3(torch.cat([s.u3(b), e3], 1))
            d2 = s.d2(torch.cat([s.u2(d3), e2], 1))
            d1 = s.d1(torch.cat([s.u1(d2), e1], 1))
            return s.out(d1).squeeze(1)

    model = UNet(2)
    model.load_state_dict(torch.load(SAT / "unet_best.pt", map_location="cpu"))
    model.eval()
    return model, torch


@st.cache_data
def load_samples():
    z = np.load(SAT / "samples.npz")
    return z["X"].astype("float32"), z["Y"], [str(n) for n in z["names"]]


def gray_img(v):
    lo, hi = np.percentile(v, [2, 98])
    g = np.clip((v - lo) / (hi - lo + 1e-6), 0, 1)
    return (np.stack([g, g, g], -1) * 255).astype("uint8")


def paint(water, nolabel=None):
    img = np.full(water.shape + (3,), 255, "uint8")
    img[water] = [8, 48, 107]
    if nolabel is not None:
        img[nolabel] = [107, 174, 214]
    return img


with tab4:
    st.write("A second module: a U-Net neural network that reads a **Sentinel-1 radar image** and draws the water on it pixel by pixel. "
             "It is separate from the flood-onset forecaster: the forecaster says where a flood may start, this one maps where water is.")
    try:
        unet, torch = load_unet()
        SX, SY, snames = load_samples()
    except Exception as e:
        st.error(f"Could not load the satellite model ({e}). Check that app/artifacts/app_sat has unet_best.pt and samples.npz, and that PyTorch is installed.")
    else:
        pick = st.selectbox("Choose a radar image (all are test images the model never trained on)", snames)
        i = snames.index(pick)
        with torch.no_grad():
            pred = (torch.sigmoid(unet(torch.from_numpy(SX[i:i + 1]))) > 0.5).numpy()[0]
        y = SY[i]
        v = y >= 0
        tp = int((pred & (y == 1) & v).sum()); fp = int((pred & (y == 0) & v).sum()); fn = int((~pred & (y == 1) & v).sum())
        c1, c2, c3 = st.columns(3)
        c1.image(gray_img(SX[i, 0]), caption="Radar image (VV band). Water looks dark.")
        c2.image(paint(y == 1, y < 0), caption="Human labels: dark blue = water, light blue = not labelled")
        c3.image(paint(pred), caption="Model prediction: dark blue = water")
        m1, m2, m3 = st.columns(3)
        m1.metric("Overlap with human labels (IoU)", f"{tp / max(tp + fp + fn, 1):.2f}")
        m2.metric("Water in human labels", f"{100 * (y[v] == 1).mean():.0f}% of labelled pixels")
        m3.metric("Water in prediction", f"{100 * pred[v].mean():.0f}% of labelled pixels")
        st.caption("Trained on Sen1Floods11 (446 hand-labelled radar images from 11 flood events). On 90 unseen test images: IoU 0.66, F1 0.79; "
                   "on the 14 India images: IoU 0.72. The labels cover all water (floods plus permanent rivers and lakes). "
                   "Black areas in a radar image mean the satellite had no data there; the model can mistake them for water.")

        # ---------------- TAB 5: NLP severity ----------------
import re as _re, joblib

LEAK = _re.compile(r"\b(died|dead|death|deaths|killed|kill|drown\w*|fatalit\w*|perish\w*|lives|life lost|"
                   r"loss of life|bodies|body|missing|washed away|swept away|persons?|people)\b")


def clean_report(t):
    t = str(t).lower()
    parts = _re.split(r"[.;,\n]|\(?\b[ivx]+\)", t)
    parts = [p for p in parts if not LEAK.search(p)]
    t = " ".join(parts)
    t = _re.sub(r"\d+", lambda m: f" num{len(m.group())}d ", t)
    return _re.sub(r"\s+", " ", t).strip()


@st.cache_resource
def load_nlp():
    return joblib.load(ART / "nlp_severity.joblib"), json.load(open(ART / "nlp_meta.json"))


with tab5:
    st.write("A third module: a text model (TF-IDF + Logistic Regression) that reads a flood **damage report** "
             "and predicts how severe the flood was, measured by deaths. Trained on IMD damage reports from the India Flood Inventory (1985-2007).")
    try:
        nlp, nmeta = load_nlp()
    except Exception as e:
        st.error(f"Could not load the NLP model ({e}). Run python src\\train_nlp.py first.")
    else:
        examples = {
            "Example: small local damage": "Damage to crops reported. A few houses damaged. Several trees uprooted.",
            "Example: large-scale damage": "(i) 4500 houses damaged. (ii) Rail and road traffic disrupted. (iii) Worst affected districts, loss estimated at 200 crores.",
            "Write my own": "",
        }
        choice = st.selectbox("Pick an example or write your own", list(examples))
        txt = st.text_area("Damage report text", value=examples[choice], height=120)
        if txt.strip():
            ct = clean_report(txt)
            if not ct:
                st.warning("Nothing was left after removing death-related phrases. Describe the damage (houses, crops, roads) instead.")
            else:
                pr = nlp.predict_proba([ct])[0]
                k = int(pr.argmax())
                st.subheader(f"Predicted severity: {nmeta['names'][k]}")
                c1, c2 = st.columns(2)
                with c1:
                    st.write("Probability of each class")
                    st.bar_chart(pd.Series(pr, index=nmeta["names"]))
                with c2:
                    st.write("Words in your text that pushed towards this class")
                    vec, clf = nlp.named_steps["tfidfvectorizer"], nlp.named_steps["logisticregression"]
                    x = vec.transform([ct])
                    idx = x.nonzero()[1]
                    if len(idx):
                        contrib = pd.Series(x[0, idx].toarray()[0] * clf.coef_[k, idx],
                                            index=vec.get_feature_names_out()[idx]).sort_values(ascending=False).head(8)
                        st.bar_chart(contrib)
                    else:
                        st.write("None of these words were in the training vocabulary.")
                st.caption("Text the model actually read (death-related phrases removed, numbers replaced by their size): " + ct)
        st.caption("On unseen test years 2015-2021: macro-F1 0.37 (baseline 0.14). Good at separating low from high severity, "
                   "weak at the middle class. The example texts above are made up for the demo.")