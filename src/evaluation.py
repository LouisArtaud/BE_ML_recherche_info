import numpy as np
from sklearn.metrics import roc_auc_score


def evaluate(scores, qrels):
    # scores[requete][candidat] = score donné par le moteur
    # qrels[requete][candidat] = 1 si cité, 0 sinon
    precisions, rappels, f1s, aucs = [], [], [], []

    for q, cands in qrels.items():
        ids = list(cands)
        labels = [cands[c] for c in ids]
        s = [scores[q][c] for c in ids]

        # on trie les candidats par score décroissant et on garde les 5 premiers
        ordre = np.argsort(s)[::-1]
        top = [ids[i] for i in ordre[:5]]
        vp = sum(cands[c] for c in top)
        nb_pos = sum(labels)

        p = vp / 5
        r = vp / nb_pos  # pour les 39 requêtes avec moins de 5 positifs, r peut valoir 1 mais pas p
        f1 = 2 * p * r / (p + r) if vp > 0 else 0

        precisions.append(p)
        rappels.append(r)
        f1s.append(f1)
        aucs.append(roc_auc_score(labels, s))

    return {
        "P@5": np.mean(precisions),
        "R@5": np.mean(rappels),
        "F1@5": np.mean(f1s),
        "AUC": np.mean(aucs),
    }
