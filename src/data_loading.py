"""Chargement des données du BE : corpus, requêtes et paires de validation."""
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_jsonl(path):
    """Lit un fichier .jsonl (un objet JSON par ligne) -> dict {_id: article}."""
    docs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            docs[doc["_id"]] = doc
    return docs


def load_corpus(path=DATA_DIR / "corpus.jsonl"):
    """Corpus : {_id: {"_id", "title", "text" (résumé), "metadata"}}."""
    return load_jsonl(path)


def load_queries(path=DATA_DIR / "queries.jsonl"):
    """Requêtes : {_id: {"_id", "text" (titre seul), "metadata"}}."""
    return load_jsonl(path)


def load_qrels(path=DATA_DIR / "valid.tsv"):
    """Paires de validation : {query_id: {corpus_id: 0/1}} (1 = cité par la requête)."""
    qrels = {}
    with open(path, encoding="utf-8") as f:
        next(f)  # saute l'en-tête : query-id, corpus-id, score
        for line in f:
            query_id, doc_id, score = line.strip().split("\t")
            qrels.setdefault(query_id, {})[doc_id] = int(score)
    return qrels
