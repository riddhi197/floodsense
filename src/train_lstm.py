import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score)

torch.manual_seed(42); np.random.seed(42)
SEQ = 30
fe = pd.read_parquet("data/processed/features.parquet")
ms = pd.read_parquet("data/processed/master2.parquet")

# daily rain table: dates x blocks
dates = np.sort(fe["date"].unique())
R = np.zeros((len(dates), fe["block_id"].max() + 1), np.float32)
R[np.searchsorted(dates, fe["date"].values), fe["block_id"].values] = fe["rain_1d"].values
R = np.log1p(np.clip(R, 0, None))

d_idx = np.searchsorted(dates, ms["date"].values)
ok = d_idx >= SEQ - 1
ms, d_idx = ms[ok].reset_index(drop=True), d_idx[ok]
win = d_idx[:, None] + np.arange(-(SEQ - 1), 1)[None, :]
X_seq = R[win, ms["block_id"].values[:, None]]            # (rows, 30 days)

yr = ms["date"].dt.year.values
tr, va, te = yr <= 2007, (yr >= 2008) & (yr <= 2014), yr >= 2015
y = ms["label"].values.astype(np.float32)
all_feats = [c for c in ms.columns if c not in ("date", "block_id", "label")]
print("rows:", len(ms), "| test flood rate:", round(float(y[te].mean()), 4))

class Net(nn.Module):
    def __init__(s, n_static):
        super().__init__()
        s.lstm = nn.LSTM(1, 32, batch_first=True)
        s.head = nn.Sequential(nn.Linear(32 + n_static, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x, st):
        _, (h, _) = s.lstm(x.unsqueeze(-1))
        return s.head(torch.cat([h[-1], st], 1)).squeeze(1)

def run(name, cols):
    S = ms[cols].values.astype(np.float32)
    S = (S - S[tr].mean(0)) / (S[tr].std(0) + 1e-6)       # scale using TRAIN rows only
    X, St, Y = torch.tensor(X_seq), torch.tensor(S), torch.tensor(y)
    net = Net(S.shape[1])
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0))
    tri = np.where(tr)[0]

    def predict(mask):
        net.eval(); idx = np.where(mask)[0]; out = []
        with torch.no_grad():
            for i in range(0, len(idx), 8192):
                b = torch.from_numpy(idx[i:i + 8192])
                out.append(torch.sigmoid(net(X[b], St[b])).numpy())
        return np.concatenate(out)

    best, state = -1, None
    for ep in range(15):
        net.train(); np.random.shuffle(tri)
        for i in range(0, len(tri), 2048):
            b = torch.from_numpy(tri[i:i + 2048])
            opt.zero_grad(); lossf(net(X[b], St[b]), Y[b]).backward(); opt.step()
        ap = average_precision_score(y[va], predict(va))
        print(f"{name} | epoch {ep + 1} | val PR-AUC {ap:.4f}", flush=True)
        if ap > best:
            best, state = ap, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    pv, pt = predict(va), predict(te)
    pr, rc, th = precision_recall_curve(y[va], pv)
    thr = th[np.argmax((2 * pr * rc / (pr + rc + 1e-9))[:-1])]   # threshold from VALIDATION
    pred = pt >= thr
    print(f"\n{name} RESULT on test years:")
    print(f"  PR-AUC {average_precision_score(y[te], pt):.4f} | ROC-AUC {roc_auc_score(y[te], pt):.3f}")
    print(f"  precision {precision_score(y[te], pred):.3f} | recall {recall_score(y[te], pred):.3f} | F1 {f1_score(y[te], pred):.3f}\n")
    np.save(f"models/pred_{name}_val.npy", pv); np.save(f"models/pred_{name}_test.npy", pt)
    
    torch.save(net.state_dict(), f"models/lstm_{name}.pt")

ms[["date", "block_id", "label"]].to_parquet("models/lstm_rows.parquet")
run("B_hybrid", all_feats)