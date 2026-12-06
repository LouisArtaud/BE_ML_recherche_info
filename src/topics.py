from sklearn.metrics.pairwise import cosine_similarity


def mots_themes(lda, features, n=10):
    # les n mots les plus probables de chaque thème (une ligne de components_ = un thème)
    return [" ".join(features[i] for i in ligne.argsort()[::-1][:n]) for ligne in lda.components_]


def lda_scores(corpus, queries, qrels, vectorizer, lda, theta):
    # theta = proportions de thèmes des articles, dans l'ordre de list(corpus)
    # la requête (son titre) passe par le même vectorizer puis lda.transform
    ligne = {d: i for i, d in enumerate(corpus)}
    q_ids = list(qrels)
    theta_q = lda.transform(vectorizer.transform([queries[q]["text"] for q in q_ids]))

    scores = {}
    for q, tq in zip(q_ids, theta_q):
        cands = list(qrels[q])
        sims = cosine_similarity([tq], theta[[ligne[c] for c in cands]])[0]
        scores[q] = dict(zip(cands, sims))
    return scores
