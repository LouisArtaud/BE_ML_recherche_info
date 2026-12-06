from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

stemmer = PorterStemmer()
decoupe = CountVectorizer(stop_words="english").build_analyzer()


def stem_text(text):
    # minuscules, découpage en mots, sans les mots-outils, puis chaque mot réduit à sa racine
    return " ".join(stemmer.stem(w) for w in decoupe(text))


def sparse_scores(corpus, queries, qrels, vectorizer, resume=False, stem=False):
    # qrels sert juste à savoir quels candidats noter pour chaque requête
    doc_ids = list(corpus)
    ligne = {d: i for i, d in enumerate(doc_ids)}

    if resume:
        textes = [corpus[d]["title"] + " " + corpus[d]["text"] for d in doc_ids]
    else:
        textes = [corpus[d]["title"] for d in doc_ids]
    if stem:
        textes = [stem_text(t) for t in textes]

    # vocabulaire appris sur le corpus seulement, les requêtes passent juste par transform
    X = vectorizer.fit_transform(textes)

    scores = {}
    for q, cands in qrels.items():
        texte_q = queries[q]["text"]
        if stem:
            texte_q = stem_text(texte_q)
        q_vec = vectorizer.transform([texte_q])

        cands = list(cands)
        sims = cosine_similarity(q_vec, X[[ligne[c] for c in cands]])[0]
        scores[q] = dict(zip(cands, sims))
    return scores
