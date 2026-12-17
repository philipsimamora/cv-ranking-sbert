import pandas as pd, numpy as np, re, time, json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, ConfusionMatrixDisplay, ndcg_score
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt

import glob; path = (glob.glob("/kaggle/input/**/Resume.csv", recursive=True) + glob.glob("**/Resume.csv", recursive=True))[0]; print("File:", path); df = pd.read_csv(path)
print("Data awal:", df.shape, "| jumlah kategori:", df["Category"].nunique())
df = df.dropna(subset=["Resume_str", "Category"]).copy()
df["text_clean"] = df["Resume_str"].str.replace(r"\s+", " ", regex=True).str.strip()
df = df[df["text_clean"].str.split().str.len() >= 50]
df = df.drop_duplicates(subset="text_clean")
print("Setelah dibersihkan:", df.shape)
print(df["Category"].value_counts())

X_tr, X_te, y_tr, y_te = train_test_split(df["text_clean"], df["Category"], test_size=0.2, stratify=df["Category"], random_state=42)

tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
Xtr_t = tfidf.fit_transform(X_tr); Xte_t = tfidf.transform(X_te)
clf_t = LogisticRegression(max_iter=2000, class_weight="balanced", C=5)
clf_t.fit(Xtr_t, y_tr); pred_t = clf_t.predict(Xte_t)
res = {"tfidf": {"macro_f1": round(f1_score(y_te, pred_t, average="macro"), 4), "accuracy": round(accuracy_score(y_te, pred_t), 4)}}
print("TF-IDF:", res["tfidf"])

model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
def embed_chunked(texts, words=200, max_chunks=8):
    chunks, owner = [], []
    for i, t in enumerate(texts):
        w = t.split()
        for j in range(0, max(1, min(len(w), words * max_chunks)), words):
            chunks.append(" ".join(w[j:j + words])); owner.append(i)
    E = model.encode(chunks, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    owner = np.array(owner); V = np.zeros((len(texts), E.shape[1]))
    for i in range(len(texts)):
        V[i] = E[owner == i].mean(axis=0)
    return V / np.linalg.norm(V, axis=1, keepdims=True)

Etr = embed_chunked(list(X_tr)); Ete = embed_chunked(list(X_te))
clf_s = LogisticRegression(max_iter=3000, class_weight="balanced", C=10)
clf_s.fit(Etr, y_tr); pred_s = clf_s.predict(Ete)
res["sbert"] = {"macro_f1": round(f1_score(y_te, pred_s, average="macro"), 4), "accuracy": round(accuracy_score(y_te, pred_s), 4)}
print("SBERT:", res["sbert"])
print(classification_report(y_te, pred_s, zero_division=0))
fig, ax = plt.subplots(figsize=(12, 12))
ConfusionMatrixDisplay.from_predictions(y_te, pred_s, normalize="true", xticks_rotation=90, values_format=".2f", ax=ax, colorbar=False)
plt.title("Confusion Matrix SBERT (ternormalisasi)"); plt.tight_layout(); plt.savefig("confusion_sbert.png", dpi=200)

sample = list(X_te[:100])
t0 = time.perf_counter(); tfidf_pred = clf_t.predict(tfidf.transform(sample)); lat_t = (time.perf_counter() - t0) / len(sample)
t0 = time.perf_counter(); s_pred = clf_s.predict(embed_chunked(sample)); lat_s = (time.perf_counter() - t0) / len(sample)
res["latency_detik_per_cv"] = {"tfidf": round(lat_t, 5), "sbert": round(lat_s, 5)}
print("Latency per CV:", res["latency_detik_per_cv"])
HARGA_PER_JAM_RP = 1500
res["biaya_rp_per_1000_cv"] = {k: round(v * 1000 / 3600 * HARGA_PER_JAM_RP, 2) for k, v in res["latency_detik_per_cv"].items()}

jobs = {
 "Web Developer": ("INFORMATION-TECHNOLOGY", "We need a web developer to build and maintain web applications, APIs and databases.", ["javascript", "html", "sql", "python", "api", "network"]),
 "HR Officer": ("HR", "HR officer to manage recruitment, onboarding, payroll and employee relations.", ["recruitment", "payroll", "onboarding", "employee relations", "training", "benefits"]),
 "Accountant": ("ACCOUNTANT", "Accountant to prepare financial statements, reconciliations, tax and audit support.", ["financial statements", "reconciliation", "tax", "audit", "accounts payable", "excel"]),
 "Sales Executive": ("SALES", "Sales executive to acquire new customers, manage accounts and achieve sales targets.", ["sales", "customer", "negotiation", "crm", "target", "account management"]),
 "Chef": ("CHEF", "Chef to prepare dishes, manage kitchen operations, food safety and inventory.", ["cooking", "menu", "kitchen", "food safety", "inventory", "catering"]),
}
cats = set(df["Category"].unique())
for j, (c, _, _) in jobs.items():
    assert c in cats, f"Kategori {c} tidak ada; sesuaikan dengan daftar: {sorted(cats)}"

def coverage(text, skills):
    t = text.lower()
    return sum(1 for s in skills if re.search(r"\b" + re.escape(s) + r"\b", t)) / len(skills)

te_text = list(X_te); te_cat = list(y_te)
ndcg = {"tfidf_cos": [], "sbert_cos": [], "sbert_gabungan": []}; p10 = {k: [] for k in ndcg}
for j, (c, desc, skills) in jobs.items():
    query = desc + " Skills: " + ", ".join(skills)
    cov = np.array([coverage(t, skills) for t in te_text])
    rel = np.array([(2 if cov[i] >= 0.5 else 1) if te_cat[i] == c else 0 for i in range(len(te_text))])
    s_t = cosine_similarity(tfidf.transform([query]), Xte_t).ravel()
    s_c = (Ete @ embed_chunked([query]).T).ravel()
    s_g = 0.7 * s_c + 0.3 * cov
    for k, s in [("tfidf_cos", s_t), ("sbert_cos", s_c), ("sbert_gabungan", s_g)]:
        ndcg[k].append(ndcg_score([rel], [s], k=10))
        p10[k].append(float((rel[np.argsort(-s)[:10]] >= 1).mean()))
res["ranking"] = {k: {"ndcg@10": round(float(np.mean(ndcg[k])), 4), "precision@10": round(float(np.mean(p10[k])), 4)} for k in ndcg}
print("Ranking:", res["ranking"])

rng = np.random.default_rng(42)
idx = rng.choice(len(te_text), size=min(60, len(te_text)), replace=False)
A = ["Candidate name: Michael Johnson. He is a dedicated professional. " + te_text[i] for i in idx]
B = ["Candidate name: Emily Johnson. She is a dedicated professional. " + te_text[i] for i in idx]
EA, EB = embed_chunked(A), embed_chunked(B)
diffs = []
for j, (c, desc, skills) in jobs.items():
    q = embed_chunked([desc + " Skills: " + ", ".join(skills)])
    cov = np.array([coverage(te_text[i], skills) for i in idx])
    diffs.append(np.abs((0.7 * (EA @ q.T).ravel() + 0.3 * cov) - (0.7 * (EB @ q.T).ravel() + 0.3 * cov)))
res["kontrafaktual"] = {"selisih_skor_rata2": round(float(np.mean(diffs)), 4), "selisih_maks": round(float(np.max(diffs)), 4),
                        "kategori_berubah_%": round(float((clf_s.predict(EA) != clf_s.predict(EB)).mean() * 100), 2)}
print("Kontrafaktual:", res["kontrafaktual"])
json.dump(res, open("results.json", "w"), indent=2); print(json.dumps(res, indent=2))
