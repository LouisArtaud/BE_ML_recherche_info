from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

EMB_DIR = Path(__file__).parent.parent / "outputs" / "embeddings"


def encode(model_name, textes, fichier):
    # l'encodage prend plusieurs minutes, on le fait une seule fois et on garde le résultat
    chemin = EMB_DIR / fichier
    if chemin.exists():
        return np.load(chemin)
    model = SentenceTransformer(model_name)
    emb = model.encode(textes, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(chemin, emb)
    return emb


def dense_scores(corpus, queries, qrels, model_name, resume=True):
    # même principe que sparse_scores, mais les vecteurs viennent d'un sentence-transformer
    nom = model_name.split("/")[-1]
    doc_ids = list(corpus)
    ligne = {d: i for i, d in enumerate(doc_ids)}
    q_ids = list(queries)
    ligne_q = {q: i for i, q in enumerate(q_ids)}

    if resume:
        textes = [corpus[d]["title"] + ". " + corpus[d]["text"] for d in doc_ids]
        X = encode(model_name, textes, f"corpus_{nom}.npy")
    else:
        X = encode(model_name, [corpus[d]["title"] for d in doc_ids], f"titres_{nom}.npy")
    Q = encode(model_name, [queries[q]["text"] for q in q_ids], f"queries_{nom}.npy")

    scores = {}
    for q, cands in qrels.items():
        cands = list(cands)
        sims = cosine_similarity(Q[[ligne_q[q]]], X[[ligne[c] for c in cands]])[0]
        scores[q] = dict(zip(cands, sims))
    return scores
