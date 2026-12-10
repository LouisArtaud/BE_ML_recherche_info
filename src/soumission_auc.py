# version de la soumission avec les scores continus (Kaggle note avec l'AUC)
# même moteur que best_comb.csv, on écrit juste le score au lieu du 0/1
# à lancer depuis la racine : python -m src.soumission_auc
import csv

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data_loading import DATA_DIR, load_corpus, load_queries, load_qrels, load_paires
from src.dense import encode
from src.graph import build_graph, graph_scores, moyenne_voisins
from src.hybrid import normalise, somme_ponderee
from src.predict import moteur_final

SUB = DATA_DIR.parent / "outputs" / "submissions"

corpus = load_corpus()
queries = load_queries()
qrels = load_qrels()
paires_test = load_paires()

# même graphe que pour best_comb.csv : sans les liens requête - candidat de la validation et du test
G = build_graph(corpus, queries, {**qrels, **paires_test})


def deux_scores(paires):
    # les deux morceaux du moteur final, avant la normalisation (mêmes lignes que moteur_final)
    ids = list(corpus) + list(queries)
    Z = np.vstack([
        encode("all-mpnet-base-v2", [corpus[d]["title"] for d in corpus], "titres_all-mpnet-base-v2.npy"),
        encode("all-mpnet-base-v2", [queries[q]["text"] for q in queries], "queries_all-mpnet-base-v2.npy"),
    ])
    Zq = moyenne_voisins(G, ids, Z, "sortants", 0.5)
    Zc = moyenne_voisins(G, ids, Z, "entrants", 0.25)
    voisins = graph_scores(paires, ids, Zq, Zc)
    log_degre = {q: {c: np.log1p(G.in_degree(c)) for c in paires[q]} for q in paires}
    return voisins, log_degre


def aucs(scores, qrels):
    # AUC sur toutes les lignes d'un coup (comme Kaggle a priori) et moyenne des AUC par requête
    y = [qrels[q][c] for q in qrels for c in qrels[q]]
    s = [scores[q][c] for q in qrels for c in qrels[q]]
    par_req = np.mean([roc_auc_score(list(qrels[q].values()), [scores[q][c] for c in qrels[q]]) for q in qrels])
    return roc_auc_score(y, s), par_req


def zero_un(scores):
    # la règle de best_comb.csv : 1 pour les 5 meilleurs candidats de chaque requête
    top5 = {q: sorted(scores[q], key=scores[q].get, reverse=True)[:5] for q in scores}
    return {q: {c: int(c in top5[q]) for c in scores[q]} for q in scores}


# validation : avec et sans le centrer-réduire par requête
v, d = deux_scores(qrels)
avec = somme_ponderee([(normalise(v), 1), (normalise(d), 0.3)], qrels)
sans = somme_ponderee([(v, 1), (d, 0.3)], qrels)
ref = moteur_final(corpus, queries, qrels, G)
print("validation, même score que moteur_final :", max(abs(avec[q][c] - ref[q][c]) for q in qrels for c in qrels[q]) < 1e-9)

print("\nAUC sur la validation       toutes lignes   moyenne par requête")
for nom, s in [("0/1 (top 5)", zero_un(avec)), ("continu, centré-réduit", avec), ("continu, brut", sans)]:
    g, m = aucs(s, qrels)
    print(f"{nom:28s} {g:.4f}          {m:.4f}")

# test : on garde la version centrée-réduite (voir la comparaison au-dessus)
v, d = deux_scores(paires_test)
scores = somme_ponderee([(normalise(v), 1), (normalise(d), 0.3)], paires_test)
ref = moteur_final(corpus, queries, paires_test, G)
print("\ntest, même score que moteur_final :", max(abs(scores[q][c] - ref[q][c]) for q in paires_test for c in paires_test[q]) < 1e-9)

ancien = pd.read_csv(SUB / "best_comb.csv")
with open(SUB / "best_comb_auc.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["RowId", "query-id", "corpus-id", "score"])
    for i, q, c in zip(ancien["RowId"], ancien["query-id"], ancien["corpus-id"]):
        w.writerow([i, q, c, repr(float(scores[q][c]))])

# vérifications
sub = pd.read_csv(SUB / "best_comb_auc.csv")
print("\nen-tête :", list(sub.columns))
print("lignes :", len(sub))
print("mêmes RowId / query-id / corpus-id dans le même ordre :", sub[["RowId", "query-id", "corpus-id"]].equals(ancien[["RowId", "query-id", "corpus-id"]]))
print("valeurs manquantes :", sub["score"].isna().sum(), "/ infinies :", np.isinf(sub["score"]).sum())
print("valeurs distinctes :", sub["score"].nunique())
s = {}
for q, c, x in zip(sub["query-id"], sub["corpus-id"], sub["score"]):
    s.setdefault(q, {})[c] = x
z = zero_un(s)
print("règle top 5 sur les nouveaux scores = 0/1 de best_comb.csv :",
      all(z[q][c] == x for q, c, x in zip(ancien["query-id"], ancien["corpus-id"], ancien["score"])))
print(sub.head())
