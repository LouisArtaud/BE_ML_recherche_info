import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def build_graph(corpus, queries, paires):
    # un nœud par article (corpus + requêtes), un arc a -> b si a cite b
    # les citations sont dans deux champs : references (ce que j'ai cité) et cited_by (qui m'a cité)
    G = nx.DiGraph()
    G.add_nodes_from(corpus)
    G.add_nodes_from(queries)
    for a, doc in list(corpus.items()) + list(queries.items()):
        for b in doc["metadata"]["references"]:
            if b in G:  # on ignore les articles qu'on n'a pas dans les données
                G.add_edge(a, b)
        for b in doc["metadata"]["cited_by"]:
            if b in G:
                G.add_edge(b, a)

    # fuite : on enlève les liens entre une requête et ses propres candidats, dans les deux sens
    # (paires = qrels, ou les paires du test : on ne regarde que les candidats, pas les labels)
    for q, cands in paires.items():
        for c in cands:
            if G.has_edge(q, c):
                G.remove_edge(q, c)
            if G.has_edge(c, q):
                G.remove_edge(c, q)
    return G


def moyenne_voisins(G, ids, Z, sens, lam):
    # z'_u = lam * z_u + (1 - lam) * moyenne des vecteurs des voisins de u (§15.3)
    # Z : une ligne par article, dans l'ordre de ids
    A = nx.to_scipy_sparse_array(G, nodelist=ids)  # A[i, j] = 1 si i cite j
    if sens == "entrants":
        A = A.T  # les articles qui citent u
    elif sens == "les deux":
        A = ((A + A.T) > 0).astype(float)
    deg = A.sum(axis=1)
    moy = (A @ Z) / np.maximum(deg, 1)[:, None]
    Z2 = lam * Z + (1 - lam) * moy
    Z2[deg == 0] = Z[deg == 0]  # sans voisin, on garde le vecteur de départ
    return Z2


def graph_scores(qrels, ids, Zq, Zc):
    # cosinus entre la requête (vecteur pris dans Zq) et ses candidats (pris dans Zc)
    ligne = {x: i for i, x in enumerate(ids)}
    scores = {}
    for q, cands in qrels.items():
        cands = list(cands)
        sims = cosine_similarity(Zq[[ligne[q]]], Zc[[ligne[c] for c in cands]])[0]
        scores[q] = dict(zip(cands, sims))
    return scores
