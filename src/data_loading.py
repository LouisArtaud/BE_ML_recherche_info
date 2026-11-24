"""Chargement des données du BE : corpus, requêtes et paires de validation."""
import csv
import json
from collections import defaultdict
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
    """Paires annotées -> {query_id: {corpus_id: 0/1}} (1 = candidat cité par la requête)."""
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):  # en-tête : query-id, corpus-id, score
            qrels[row["query-id"]][row["corpus-id"]] = int(row["score"])
    return dict(qrels)
