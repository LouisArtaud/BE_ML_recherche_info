import csv

import numpy as np

from src.dense import encode
from src.graph import graph_scores, moyenne_voisins
from src.hybrid import normalise, somme_ponderee


def moteur_final(corpus, queries, paires, G):
    # dense + voisins + 0,3 x log du degré entrant, G sans les liens requête-candidat
    ids = list(corpus) + list(queries)
    Z = np.vstack([
        encode("all-mpnet-base-v2", [corpus[d]["title"] for d in corpus], "titres_all-mpnet-base-v2.npy"),
        encode("all-mpnet-base-v2", [queries[q]["text"] for q in queries], "queries_all-mpnet-base-v2.npy"),
    ])
    Zq = moyenne_voisins(G, ids, Z, "sortants", 0.5)
    Zc = moyenne_voisins(G, ids, Z, "entrants", 0.25)
    voisins = graph_scores(paires, ids, Zq, Zc)
    log_degre = {q: {c: np.log1p(G.in_degree(c)) for c in paires[q]} for q in paires}
    return somme_ponderee([(normalise(voisins), 1), (normalise(log_degre), 0.3)], paires)


def ecrire_soumission(scores, chemin, lignes, zero_un=True):
    # format Kaggle, zero_un : 1 pour les 5 meilleurs candidats de chaque requête
    top5 = {q: sorted(scores[q], key=scores[q].get, reverse=True)[:5] for q in scores}
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["RowId", "query-id", "corpus-id", "score"])
        for i, (q, c) in enumerate(lignes, start=1):
            if zero_un:
                w.writerow([i, q, c, int(c in top5[q])])
            else:
                w.writerow([i, q, c, repr(float(scores[q][c]))])
