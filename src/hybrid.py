import numpy as np
from sklearn.linear_model import LogisticRegression


def normalise(scores):
    # centrer-réduire les scores de chaque requête (§2.8) : moyenne 0 et écart-type 1 sur ses candidats
    # on ne regarde que les scores, pas les labels, donc ça marche aussi sur le test
    out = {}
    for q, cands in scores.items():
        v = np.array(list(cands.values()), dtype=float)
        m, e = v.mean(), v.std()
        out[q] = {c: (x - m) / e if e > 0 else 0.0 for c, x in cands.items()}
    return out


def somme_ponderee(liste, qrels):
    # liste de (scores, poids) : S(q, c) = somme des poids * scores
    return {q: {c: sum(w * s[q][c] for s, w in liste) for c in qrels[q]} for q in qrels}


def plis(qrels, k=5):
    # on coupe les requêtes (et pas les paires) en k paquets tirés au hasard
    np.random.seed(42)
    return np.array_split(np.random.permutation(list(qrels)), k)


def tableau(liste, qrels, qs):
    # une ligne par paire (requête, candidat), une colonne par méthode
    X = [[s[q][c] for s in liste] for q in qs for c in qrels[q]]
    y = [qrels[q][c] for q in qs for c in qrels[q]]
    return np.array(X), np.array(y)


def logreg_cv(liste, qrels, k=5, C=1.0):
    # régression logistique (§7.3) sur les scores normalisés, validation croisée par requête (§4.2) :
    # chaque requête est notée par un modèle appris sans elle
    paquets = plis(qrels, k)
    scores, coefs = {}, []
    for i in range(k):
        train = [q for j in range(k) if j != i for q in paquets[j]]
        X, y = tableau(liste, qrels, train)
        m = LogisticRegression(C=C).fit(X, y)
        coefs.append(m.coef_[0])
        for q in paquets[i]:
            Xq, _ = tableau(liste, qrels, [q])
            scores[q] = dict(zip(qrels[q], m.decision_function(Xq)))
    return scores, np.array(coefs)
