import re, json
import numpy as np, pandas as pd, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

NAMES = ["Low (1-3 deaths)", "Moderate (4-11 deaths)", "High (12+ deaths)"]

# words that give away the death count -> any phrase containing them is removed
LEAK = re.compile(r"\b(died|dead|death|deaths|killed|kill|drown\w*|fatalit\w*|perish\w*|lives|life lost|"
                  r"loss of life|bodies|body|missing|washed away|swept away|persons?|people)\b")

def clean(t):
    t = str(t).lower()
    parts = re.split(r"[.;,\n]|\(?\b[ivx]+\)", t)              # split into short phrases
    parts = [p for p in parts if not LEAK.search(p)]           # drop any phrase that mentions deaths
    t = " ".join(parts)
    t = re.sub(r"\d+", lambda m: f" num{len(m.group())}d ", t)  # keep size of a number, not the number
    return re.sub(r"\s+", " ", t).strip()

# ---------- load data ----------
df = pd.read_csv("data/raw/ifi/India_Flood_Inventory_v3.csv", encoding="utf-8-sig")
df.columns = df.columns.str.strip()
df["start"] = pd.to_datetime(df["Start Date"], dayfirst=True, errors="coerce")
d = df[(df["start"] >= "1985-01-05") & (df["start"] <= "2021-12-31")].copy()
d["deaths"] = pd.to_numeric(d["Human fatality"], errors="coerce")
d = d[d["deaths"].notna() & d["Extent of damage"].notna()].copy()
d["text"] = d["Extent of damage"].map(clean)
d = d[d["text"].str.len() > 3]
d["y"] = pd.cut(d["deaths"], [0, 3, 11, 1e9], labels=[0, 1, 2]).astype(int)

# ---------- time-based split (same years as the forecaster) ----------
yr = d["start"].dt.year
tr, va, te = d[yr <= 2007], d[(yr >= 2008) & (yr <= 2014)], d[yr >= 2015]
print(f"usable events: {len(d)} | train {len(tr)} | validation {len(va)} | test {len(te)}")
print("class share (train):", (tr["y"].value_counts(normalize=True).sort_index() * 100).round(0).tolist(), "% for", NAMES)
print("class share (test): ", (te["y"].value_counts(normalize=True).sort_index() * 100).round(0).tolist(), "%")
print("\nexample cleaned texts:")
for t in te["text"].sample(min(5, len(te)), random_state=0):
    print("  -", t[:150])

def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)

def evaluate(name, model):
    p = model.predict(te["text"])
    print(f"{name:40s} accuracy {accuracy_score(te['y'], p):.3f} | macro-F1 {f1_score(te['y'], p, average='macro'):.3f}")
    return p

# ---------- models ----------
print("\n===== TEST RESULTS (2015-2021) =====")
evaluate("Always guess the most common class", DummyClassifier(strategy="most_frequent").fit(tr["text"], tr["y"]))
evaluate("TF-IDF + Complement Naive Bayes", make_pipeline(tfidf(), ComplementNB()).fit(tr["text"], tr["y"]))

best_c, best_f = None, -1
for C in (0.3, 1, 3, 10):                                       # choose C on VALIDATION years only
    m = make_pipeline(tfidf(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000)).fit(tr["text"], tr["y"])
    f = f1_score(va["y"], m.predict(va["text"]), average="macro")
    print(f"  C={C:<4} validation macro-F1 {f:.3f}")
    if f > best_f:
        best_c, best_f = C, f

lr = make_pipeline(tfidf(), LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000)).fit(tr["text"], tr["y"])
p = evaluate(f"TF-IDF + Logistic Regression (C={best_c})", lr)
print("\n", classification_report(te["y"], p, target_names=NAMES, digits=3, zero_division=0))
print("confusion matrix (rows = true, columns = predicted):\n", confusion_matrix(te["y"], p))

# ---------- explainability: which words push towards each class ----------
vec, clf = lr.named_steps["tfidfvectorizer"], lr.named_steps["logisticregression"]
vocab = np.array(vec.get_feature_names_out())
top = {}
print("\nwords that push a report towards each class:")
for k in range(3):
    w = vocab[np.argsort(clf.coef_[k])[::-1][:12]].tolist()
    top[NAMES[k]] = w
    print(f"  {NAMES[k]:24s}", ", ".join(w))

# ---------- save for the app ----------
joblib.dump(lr, "app/artifacts/nlp_severity.joblib")
json.dump({"names": NAMES, "top_words": top}, open("app/artifacts/nlp_meta.json", "w"), indent=1)
print("\nsaved app/artifacts/nlp_severity.joblib and nlp_meta.json")