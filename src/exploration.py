"""Exploration des données : statistiques simples sur corpus, requêtes et qrels."""
from collections import Counter

from data_loading import DATA_DIR, load_corpus, load_qrels, load_queries


def stats_generales(corpus, queries, qrels):
    """Affiche tailles, nombre de paires et proportion de positifs."""
    n_paires = sum(len(cands) for cands in qrels.values())
    n_pos = sum(sum(cands.values()) for cands in qrels.values())

    print(f"Corpus            : {len(corpus)} articles")
    print(f"Requêtes          : {len(queries)} (dont {len(qrels)} évaluées dans valid.tsv)")
    print(f"Paires req./cand. : {n_paires}")
    print(f"Positifs          : {n_pos} ({n_pos / n_paires:.1%}) | Négatifs : {n_paires - n_pos}")


def stats_par_requete(qrels):
    """Distribution du nombre de candidats et de positifs par requête."""
    nb_cands = Counter(len(cands) for cands in qrels.values())
    nb_pos = Counter(sum(cands.values()) for cands in qrels.values())

    print("\nCandidats par requête :", dict(sorted(nb_cands.items())))
    print("Positifs par requête  :", dict(sorted(nb_pos.items())))


if __name__ == "__main__":
    corpus = load_corpus(DATA_DIR / "corpus.jsonl")
    queries = load_queries(DATA_DIR / "queries.jsonl")
    qrels = load_qrels(DATA_DIR / "valid.tsv")

    stats_generales(corpus, queries, qrels)
    stats_par_requete(qrels)
