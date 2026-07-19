import re
import numpy as np
import pandas as pd
import torch
import pymorphy3
from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from catboost import CatBoostClassifier, Pool
from rapidfuzz import fuzz

TOP_K = 200
TOP_OUTPUT = 10

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)

morph = pymorphy3.MorphAnalyzer()
lemma_cache = {}

def clean_html(text):
    if not isinstance(text, str):
        return ""
    soup = BeautifulSoup(text, "html.parser")
    text = soup.get_text(separator=" ")
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()

def tokenize(text):
    words = re.findall(r"(?u)\b\w+\b", text.lower())
    out = []
    for w in words:
        if w not in lemma_cache:
            lemma_cache[w] = morph.parse(w)[0].normal_form
        out.append(lemma_cache[w])
    return out

articles = pd.read_feather("candidate_data/articles.f")
calibration = pd.read_feather("candidate_data/calibration.f")
test = pd.read_feather("candidate_data/test.f")

articles["title"] = articles["title"].fillna("").str.lower()
articles["body"] = articles["body"].apply(clean_html)
articles["full_text"] = (
    articles["title"] + " " + articles["body"]
)

article_ids = articles.article_id.values
titles = articles.title.tolist()
bodies = articles.body.tolist()
full = articles.full_text.tolist()

title_tokens = [tokenize(x) for x in titles]
body_tokens = [tokenize(x) for x in bodies]
full_tokens = [tokenize(x) for x in full]

title_sets = [set(x) for x in title_tokens]
body_sets = [set(x) for x in body_tokens]
full_sets = [set(x) for x in full_tokens]

print("Building BM25...")
bm25_title = BM25Okapi(title_tokens)
bm25_body = BM25Okapi(body_tokens)
bm25_full = BM25Okapi(full_tokens)

print("Building TF-IDF...")
tfidf = TfidfVectorizer(
    tokenizer=tokenize,
    ngram_range=(1,2),
    min_df=2,
    max_df=0.95
)
tfidf_matrix = tfidf.fit_transform(full)

print("Loading E5...")
model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    device=DEVICE
)
corpus_embeddings = model.encode(
    ["passage: " + x[:1000] for x in full],
    normalize_embeddings=True,
    convert_to_tensor=True,
    batch_size=64,
    show_progress_bar=True
)

def rrf_score(ranks, k=60):
    score = np.zeros(len(ranks[0]), dtype=np.float32)
    for r in ranks:
        score += 1.0 / (k + r)
    return score

def jaccard(a, b):
    inter = len(a & b)
    union = len(a | b)
    if union == 0:
        return 0.0
    return inter / union

def dice(a, b):
    inter = len(a & b)
    d = len(a) + len(b)
    if d == 0:
        return 0.0
    return 2 * inter / d

def overlap_query(a, b):
    if len(a) == 0:
        return 0
    return len(a & b) / len(a)

def overlap_doc(a, b):
    if len(b) == 0:
        return 0
    return len(a & b) / len(b)

def retrieve_candidates(query):
    q_tokens = tokenize(query)
    q_set = set(q_tokens)
    
    bm25_title_score = np.array(bm25_title.get_scores(q_tokens))
    bm25_body_score = np.array(bm25_body.get_scores(q_tokens))
    bm25_full_score = np.array(bm25_full.get_scores(q_tokens))
    
    q_tfidf = tfidf.transform([query])
    tfidf_score = linear_kernel(q_tfidf, tfidf_matrix)[0]
    
    q_emb = model.encode(
        "query: " + query,
        normalize_embeddings=True,
        convert_to_tensor=True
    )
    e5_score = util.dot_score(q_emb, corpus_embeddings).cpu().numpy()[0]
    
    rank_title = np.argsort(np.argsort(-bm25_title_score))
    rank_body = np.argsort(np.argsort(-bm25_body_score))
    rank_full = np.argsort(np.argsort(-bm25_full_score))
    rank_tfidf = np.argsort(np.argsort(-tfidf_score))
    rank_e5 = np.argsort(np.argsort(-e5_score))
    
    rrf = rrf_score([rank_title, rank_body, rank_full, rank_tfidf, rank_e5])
    
    candidates = np.argsort(rrf)[::-1][:TOP_K]
    return (
        candidates,
        q_tokens,
        q_set,
        bm25_title_score,
        bm25_body_score,
        bm25_full_score,
        tfidf_score,
        e5_score,
        rank_title,
        rank_body,
        rank_full,
        rank_tfidf,
        rank_e5,
        rrf
    )

def build_features(
    idx, query, q_tokens, q_set, bm25_title_score, bm25_body_score, 
    bm25_full_score, tfidf_score, e5_score, rank_title, rank_body, 
    rank_full, rank_tfidf, rank_e5, rrf
):
    title = titles[idx]
    body = bodies[idx]
    title_set = title_sets[idx]
    body_set = body_sets[idx]
    full_set = full_sets[idx]
    
    inter_title = len(q_set & title_set)
    inter_body = len(q_set & body_set)
    inter_full = len(q_set & full_set)
    
    fuzz_partial_title = fuzz.partial_ratio(query, title)
    fuzz_set_title = fuzz.token_set_ratio(query, title)
    fuzz_partial_body = fuzz.partial_ratio(query, body[:500])
    fuzz_set_body = fuzz.token_set_ratio(query, body[:500])
    
    query_len = len(q_tokens)
    title_len = len(title_set)
    body_len = len(body_set)
    full_len = len(full_set)
    
    features = [
        bm25_title_score[idx],
        bm25_body_score[idx],
        bm25_full_score[idx],
        tfidf_score[idx],
        e5_score[idx],
        rank_title[idx],
        rank_body[idx],
        rank_full[idx],
        rank_tfidf[idx],
        rank_e5[idx],
        rrf[idx],
        inter_title,
        inter_body,
        inter_full,
        overlap_query(q_set, title_set),
        overlap_query(q_set, body_set),
        overlap_query(q_set, full_set),
        overlap_doc(q_set, title_set),
        overlap_doc(q_set, body_set),
        overlap_doc(q_set, full_set),
        jaccard(q_set, title_set),
        jaccard(q_set, body_set),
        jaccard(q_set, full_set),
        dice(q_set, title_set),
        dice(q_set, body_set),
        dice(q_set, full_set),
        fuzz_partial_title,
        fuzz_set_title,
        fuzz_partial_body,
        fuzz_set_body,
        query_len,
        title_len,
        body_len,
        full_len,
    ]
    return features

print("Preparing training set...")
X = []
y = []
for _, row in calibration.iterrows():
    query = row["query_text"]
    gt = set(map(int, row["ground_truth"].split()))
    
    (
        candidates, q_tokens, q_set, bm25_title_score, bm25_body_score,
        bm25_full_score, tfidf_score, e5_score, rank_title, rank_body,
        rank_full, rank_tfidf, rank_e5, rrf
    ) = retrieve_candidates(query)
    
    for idx in candidates:
        X.append(
            build_features(
                idx, query, q_tokens, q_set, bm25_title_score, bm25_body_score,
                bm25_full_score, tfidf_score, e5_score, rank_title, rank_body,
                rank_full, rank_tfidf, rank_e5, rrf
            )
        )
        if article_ids[idx] in gt:
            y.append(1)
        else:
            y.append(0)

print("Training CatBoost...")
train_pool = Pool(X, y)
model_cat = CatBoostClassifier(
    iterations=1200,
    learning_rate=0.03,
    depth=10,
    loss_function="Logloss",
    eval_metric="AUC",
    l2_leaf_reg=7,
    random_strength=1,
    verbose=100
)
model_cat.fit(train_pool)

def final_solution(query):
    (
        candidates, q_tokens, q_set, bm25_title_score, bm25_body_score,
        bm25_full_score, tfidf_score, e5_score, rank_title, rank_body,
        rank_full, rank_tfidf, rank_e5, rrf
    ) = retrieve_candidates(query)
    
    features = []
    for idx in candidates:
        features.append(
            build_features(
                idx, query, q_tokens, q_set, bm25_title_score, bm25_body_score,
                bm25_full_score, tfidf_score, e5_score, rank_title, rank_body,
                rank_full, rank_tfidf, rank_e5, rrf
            )
        )
        
    probs = model_cat.predict_proba(features)[:, 1]
    order = np.argsort(probs)[::-1]
    
    result = []
    used = set()
    for pos in order:
        aid = int(article_ids[candidates[pos]])
        if aid in used:
            continue
        used.add(aid)
        result.append(aid)
        if len(result) == TOP_OUTPUT:
            break
    return " ".join(map(str, result))

print("Generating predictions...")
answers = []
for _, row in test.iterrows():
    answers.append(final_solution(row["query_text"]))

submission = pd.DataFrame({
    "query_id": test["query_id"],
    "answer": answers
})
submission.to_csv("answer.csv", index=False)
print("Done.")